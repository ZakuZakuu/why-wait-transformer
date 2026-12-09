import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from runpy import run_path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]


def run_script(script, *args, check=True):
    env = {
        **os.environ,
        "MPLBACKEND": "Agg",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONPATH": str(ROOT / "src"),
    }
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script), *map(str, args)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=check,
        timeout=60,
    )


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def configs(tmp_path):
    config = {
        "seed": 7,
        "model": {
            "vocab_size": 257, "context_length": 4, "d_model": 8,
            "n_layers": 1, "n_heads": 2, "d_ff": 16, "parallel": False,
        },
        "train": {
            "micro_batch_size": 2, "grad_accum_steps": 1, "max_steps": 3,
            "checkpoint_steps": [0, 1, 3], "lr": 0.001, "precision": "fp32",
        },
    }
    serial = tmp_path / "serial.json"
    parallel = tmp_path / "parallel.json"
    serial.write_text(json.dumps(config), encoding="utf-8")
    config["model"]["parallel"] = True
    parallel.write_text(json.dumps(config), encoding="utf-8")
    return serial, parallel


def test_tiny_formal_pipeline(tmp_path, configs):
    serial, parallel = configs
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        "\n".join(f"Document {i} has enough bytes for validation." for i in range(6)),
        encoding="utf-8",
    )
    data = tmp_path / "prepared"
    run_script("prepare_data.py", "--input-txt", corpus, "--vocab-size", 257, "--out-dir", data)

    e1 = tmp_path / "e1"
    run_script(
        "run_e1.py", "--serial-cfg", serial, "--parallel-cfg", parallel,
        "--data-dir", data, "--out-dir", e1, "--init-weights", "--max-steps", 2, "--device", "cpu",
    )
    summary = read_json(e1 / "e1_summary.json")
    data_manifest = read_json(data / "data_manifest.json")
    assert summary["data_hashes"] == {
        key: data_manifest[key] for key in ("train_sha256", "val_sha256")
    }
    shared_init = e1 / "shared_init.pt"
    assert Path(summary["shared_init_path"]) == shared_init
    init_state = torch.load(shared_init, weights_only=True)
    for mode in ("serial", "parallel"):
        manifest = read_json(e1 / mode / "run_manifest.json")
        assert summary["runs"][mode] == manifest
        assert manifest["parallel"] == (mode == "parallel")
        assert manifest["tokens_seen"] == 16
        assert [checkpoint["step"] for checkpoint in manifest["checkpoints"]] == [0, 1, 2]
        step_zero = torch.load(manifest["checkpoints"][0]["path"], weights_only=False)
        assert step_zero["model_state"].keys() == init_state.keys()
        for name, weight in step_zero["model_state"].items():
            assert torch.equal(weight, init_state[name])

    single = tmp_path / "single"
    run_script(
        "run_single.py", "--cfg", parallel, "--data-dir", data, "--out-dir", single,
        "--init-weights", shared_init, "--max-steps", 2, "--device", "cpu",
    )
    for step in (0, 1, 2):
        checkpoint = f"checkpoints/step_{step:06d}.pt"
        paired_state = torch.load(e1 / "parallel" / checkpoint, weights_only=False)
        single_state = torch.load(single / checkpoint, weights_only=False)
        assert single_state["stream_state"] == paired_state["stream_state"]
        for name, weight in paired_state["model_state"].items():
            assert torch.equal(single_state["model_state"][name], weight)

    serial_checkpoints = summary["runs"]["serial"]["checkpoints"]
    resumed = tmp_path / "resumed"
    run_script(
        "run_e1.py", "--serial-cfg", serial, "--parallel-cfg", parallel,
        "--data-dir", data, "--out-dir", resumed, "--mode", "serial",
        "--init-weights", shared_init, "--resume-serial", serial_checkpoints[1]["path"],
        "--max-steps", 2, "--device", "cpu",
    )
    resumed_manifest = read_json(resumed / "serial" / "run_manifest.json")
    assert [checkpoint["step"] for checkpoint in resumed_manifest["checkpoints"]] == [1, 2]
    assert resumed_manifest["final_val_nll"] == summary["runs"]["serial"]["final_val_nll"]
    assert resumed_manifest["tokens_per_second"] > 0

    e2 = tmp_path / "e2"
    run_script(
        "run_e2.py", "--serial-run-dir", e1 / "serial", "--data-dir", data, "--out-dir", e2,
        "--batch-size", 2, "--max-batches", 1, "--alphas", 0.0, 1.0, "--device", "cpu",
    )
    with (e2 / "e2_intervention.csv").open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert [(int(row["step"]), float(row["alpha"])) for row in rows] == [
        (step, alpha) for step in (0, 1, 2) for alpha in (0.0, 1.0)
    ]
    assert all(float(row["delta_nll"]) == 0.0 for row in rows if row["alpha"] == "1.0")
    for alpha in (0.0, 1.0):
        assert (e2 / f"e2_heatmap_alpha_{alpha}.png").read_bytes().startswith(b"\x89PNG")

    e3_config = tmp_path / "benchmark.json"
    e3_config.write_text(json.dumps({
        "warmup_steps": 5, "measure_steps": 30,
        "variants": [
            {"name": "mb1_ga2", "micro_batch_size": 1, "grad_accum_steps": 2},
            {"name": "mb2_ga1", "micro_batch_size": 2, "grad_accum_steps": 1},
        ],
    }), encoding="utf-8")
    e3 = tmp_path / "e3"
    result = run_script(
        "run_e3.py", "--model-cfg", serial, "--e3-cfg", e3_config, "--data-dir", data,
        "--out-dir", e3, "--init-weights", shared_init, "--precision", "fp32",
        "--warmup-steps", 0, "--measure-steps", 1, "--device", "cpu",
    )
    rows = read_json(e3 / "e3_system_bench.json")
    assert [row["variant"] for row in rows] == ["mb1_ga2", "mb2_ga1"]
    assert rows[0]["val_nll"] == pytest.approx(rows[1]["val_nll"], abs=1e-6)
    for row in rows:
        assert row["effective_batch_seqs"] == 2
        assert row["tokens_per_second"] > 0
        assert Path(row["profile_summary_path"]).stat().st_size > 0
        assert row["variant"] in result.stdout


@pytest.mark.parametrize("control", ["d_ff", "lr", "seed", "parallel", "effective_batch_size"])
def test_e1_rejects_mismatched_controls(tmp_path, configs, control, capsys):
    serial, parallel = configs
    config = read_json(parallel)
    if control == "d_ff":
        config["model"]["d_ff"] += 8
    elif control == "lr":
        config["train"]["lr"] *= 2
    elif control == "seed":
        config["seed"] += 1
    elif control == "parallel":
        config["model"]["parallel"] = False
    else:
        config["train"]["grad_accum_steps"] += 1
    parallel.write_text(json.dumps(config), encoding="utf-8")

    out_dir = tmp_path / "e1"
    main = run_path(str(ROOT / "scripts" / "run_e1.py"))["main"]
    with pytest.raises(SystemExit) as exc_info:
        main([
            "--serial-cfg", str(serial), "--parallel-cfg", str(parallel),
            "--data-dir", str(tmp_path / "unused"), "--out-dir", str(out_dir),
        ])
    assert exc_info.value.code == 2
    assert control in capsys.readouterr().err
    assert not out_dir.exists()
