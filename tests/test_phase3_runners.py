import math
import os
import socket
import subprocess
import sys
from decimal import Decimal
from runpy import run_path

import numpy as np
import pytest
import torch

from test_formal_runners import ROOT, configs, read_json, run_script


@pytest.mark.parametrize(("budget", "final_step"), [(100_000_000, 3052), (500_000_000, 15259)])
def test_make_config_derives_recipe_and_keeps_only_final_checkpoint(tmp_path, budget, final_step):
    base = ROOT / "configs/e1_serial_a100.json"
    output = tmp_path / "derived.json"
    run_script(
        "make_config.py", "--base", base, "--out", output, "--lr", "1.2e-3", "--warmup", 300,
        "--seed", 123, "--d-model", 768, "--n-heads", 12, "--d-ff", 2112,
        "--serial-layers", 0, 1, 7, "--init-scheme", "residual_scaled",
        "--target-tokens", budget, "--final-only-checkpoint", "--run-name", "derived",
    )
    expected = read_json(base)
    expected.update(seed=123, run_name="derived")
    expected["model"].update(d_model=768, n_heads=12, d_ff=2112, serial_layers=[0, 1, 7],
                             init_scheme="residual_scaled")
    expected["train"].update(lr=0.0012, min_lr=float(Decimal("1.2e-3") / 10), warmup_steps=300,
                             target_tokens=budget, checkpoint_steps=[final_step])
    assert read_json(output) == expected


def test_make_shared_init_matches_run_e1_and_refuses_overwrite(tmp_path, configs):
    serial, parallel = configs
    tokens = np.arange(25, dtype=np.uint16)
    for split in ("train", "val"):
        tokens.tofile(tmp_path / f"{split}.bin")
    paired = tmp_path / "paired"
    run_script("run_e1.py", "--serial-cfg", serial, "--parallel-cfg", parallel, "--data-dir", tmp_path,
               "--out-dir", paired, "--max-steps", 1, "--mode", "serial", "--device", "cpu")
    output = tmp_path / "explicit/shared_init.pt"
    seed = read_json(serial)["seed"]
    args = ("make_shared_init.py", "--cfg", serial, "--out", output, "--seed")
    run_script(*args, seed)
    expected = torch.load(paired / "shared_init.pt", weights_only=True)
    actual = torch.load(output, weights_only=True)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    before = output.read_bytes(), output.stat().st_mtime_ns
    assert "Using existing" in run_script(*args, seed).stdout
    result = run_script(*args, seed + 1, check=False)
    assert result.returncode == 2 and "Refusing to overwrite" in result.stderr
    assert (output.read_bytes(), output.stat().st_mtime_ns) == before


def test_select_cell_uses_prefix_and_complete_seed_means(tmp_path):
    grid = ("6e-4", "1.2e-3", "2.4e-3")
    paths = {42: [], 123: []}
    for seed, scores in [(42, (1, 2, 3)), (123, (9, 2, 1.5))]:
        for lr, score in zip(grid, scores, strict=True):
            path = tmp_path / f"{seed}-{lr}/run_manifest.json"
            path.parent.mkdir()
            path.write_text(f'{{"seed": {seed}, "final_val_nll": {score}, "tail_nll": {10 - score}, '
                            f'"config": {{"train": {{"lr": {lr}}}}}}}', encoding="utf-8")
            paths[seed].append(path)
    args = ("select_cell.py", "--lrs", *grid, "--seeds")
    expect = [(42, "6e-4\tlow\t3e-4"), (123, "2.4e-3\thigh\t4.8e-3")]
    for seed, output in expect:
        assert run_script(*args, seed, "--manifests", *paths[seed]).stdout.strip() == output
    result = run_script(*args, 42, 123, "--manifests", *paths[42], *paths[123])
    assert result.stdout.strip() == "1.2e-3\tnone\t-"
    result = run_script(*args, 42, 123, "--manifests", *paths[42], *paths[123][:-1], check=False)
    assert result.returncode == 2 and "Missing manifest cells" in result.stderr


@pytest.mark.parametrize("real_gloo", [False, True], ids=["mocked-collectives", "two-rank-gloo"])
def test_comm_benchmark(tmp_path, monkeypatch, real_gloo):
    output = tmp_path / "comm.json"
    fusion = tmp_path / "fusion.json"
    fusion.write_text('''{"summary": [{"variant": "serial", "use_sdpa": false,
        "forward_latency": [{"seq_len": 128, "median_ms": 1}, {"seq_len": 512, "median_ms": 2}]}]}''',
                      encoding="utf-8")
    script = ROOT / "scripts/comm_bench.py"
    args = [str(script), "--backend", "gloo", "--device", "cpu", "--d-model", "4",
            "--warmup", "1", "--iterations", "3", "--out-json", str(output), "--fusion-json", str(fusion)]
    if real_gloo:
        if not torch.distributed.is_gloo_available():
            pytest.skip("torch was built without Gloo")
        try:
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
        except PermissionError:
            pytest.skip("Local TCP sockets are blocked by the test environment")
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2", *args]
        result = subprocess.run(command, env={**os.environ, "OMP_NUM_THREADS": "1"},
                                capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stderr
    else:
        events = []

        def all_reduce(payload, op):
            if op == torch.distributed.ReduceOp.MAX:
                assert payload.shape == (3,) and payload.dtype == torch.float64
                events.append("rank-max")
            else:
                assert op == torch.distributed.ReduceOp.SUM and payload.dtype == torch.bfloat16
                assert torch.all(payload == 1)
                payload.mul_(2)
                events.append("sum")

        monkeypatch.setenv("WORLD_SIZE", "2")
        monkeypatch.setattr(sys, "argv", args)
        monkeypatch.setattr(torch.distributed, "init_process_group", lambda backend: events.append(backend))
        monkeypatch.setattr(torch.distributed, "barrier", lambda: events.append("barrier"))
        monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
        monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
        monkeypatch.setattr(torch.distributed, "destroy_process_group", lambda: events.append("destroy"))
        run_path(str(script), run_name="__main__")
        workload = ["sum", "barrier", "sum", "barrier", "sum", "barrier", "sum", "rank-max"]
        assert events == ["gloo", *workload * 3, "destroy"]
    doc = read_json(output)
    assert doc["backend"] == "gloo" and doc["world_size"] == 2 and doc["dtype"] == "bfloat16"
    assert doc["timed_iterations"] == 3 and doc["warmup_iterations"] == 1
    assert doc["torch_version"] == torch.__version__ and doc["nccl_version"] is None
    assert "nvidia_smi_topo_m" in doc
    shapes = [[1, 1, 4], [1, 512, 4], [16, 512, 4]]
    assert [row["shape"] for row in doc["measurements"]] == shapes
    for row in doc["measurements"]:
        assert row["bytes"] == math.prod(row["shape"]) * 2
        assert 0 < row["p10_us"] <= row["median_us"] <= row["p90_us"]
        assert row["algorithmic_bandwidth_gb_s"] == pytest.approx(row["bytes"] / (1000 * row["median_us"]))
        assert row["estimated_parallel_savings_us"] == 8 * row["median_us"]
    assert len(doc["prefill_comparisons"]) == 1
    comparison = doc["prefill_comparisons"][0]
    assert comparison["seq_len"] == 512 and comparison["single_gpu_forward_us"] == 2000
    assert comparison["saved_all_reduce_fraction_of_forward"] == pytest.approx(
        doc["measurements"][1]["estimated_parallel_savings_us"] / 2000
    )
