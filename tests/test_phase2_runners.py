import csv
import json
from pathlib import Path
from statistics import median

import numpy as np
import pytest
import torch

from test_formal_runners import read_json, run_script
from why_wait.model import GPTModel, ModelConfig
from why_wait.profile_bench import FUSION_VARIANTS, run_e3_system_benchmark


def test_fusion_benchmark_reports_training_and_forward_latency(tmp_path):
    cfg = ModelConfig(vocab_size=16, context_length=4, d_model=8,
                      n_layers=1, n_heads=2, d_ff=16, use_sdpa=True)
    state = GPTModel(cfg).state_dict()
    tokens = np.arange(129, dtype=np.uint16) % cfg.vocab_size
    variants = [(name, 16, 2) for name in FUSION_VARIANTS]
    rows = run_e3_system_benchmark(
        cfg, state, tokens, tokens, variants, tmp_path, warmup_steps=1, measure_steps=2,
        precision="fp32", device=torch.device("cpu"), forward_lengths=(2, 4),
    )

    output = read_json(tmp_path / "e3_fusion_bench.json")
    assert output["rows"] == rows
    assert [(row["repeat"], row["variant"]) for row in rows] == [
        (0, "serial"), (0, "parallel"), (0, "parallel_fused_in"), (0, "parallel_fused_inout"),
        (1, "parallel"), (1, "parallel_fused_in"), (1, "parallel_fused_inout"), (1, "serial"),
        (2, "parallel_fused_in"), (2, "parallel_fused_inout"), (2, "serial"), (2, "parallel"),
    ]
    assert len({row["profile_summary_path"] for row in rows}) == len(rows)
    for row in rows:
        assert row["effective_batch_seqs"] == 32
        assert row["tokens_per_second"] > 0
        assert row["peak_memory_allocated_mb"] == 0
        assert row["use_sdpa"] is True
        assert Path(row["profile_summary_path"]).stat().st_size > 0
        assert [measurement["seq_len"] for measurement in row["forward_latency"]] == [2, 4]
        for measurement in row["forward_latency"]:
            assert measurement["batch_size"] == 1
            assert measurement["warmup_runs"] == 20
            assert measurement["measured_runs"] == 200
            assert 0 < measurement["p10_ms"] <= measurement["median_ms"] <= measurement["p90_ms"]

    assert [row["variant"] for row in output["summary"]] == list(FUSION_VARIANTS)
    for summary in output["summary"]:
        variant_rows = [row for row in rows if row["variant"] == summary["variant"]]
        assert summary["use_sdpa"] is True
        assert summary["median_tokens_per_second"] == median(row["tokens_per_second"] for row in variant_rows)
        assert [measurement["seq_len"] for measurement in summary["forward_latency"]] == [2, 4]
        for index, measurement in enumerate(summary["forward_latency"]):
            assert measurement["median_ms"] == median(
                row["forward_latency"][index]["median_ms"] for row in variant_rows
            )


@pytest.mark.parametrize("requested", [(), ("hybrid017_fused", "serial_fused", "parallel_grouped", "hybrid017")])
def test_fusion_cli_overrides_latency_and_repeat_counts(tmp_path, requested):
    context_length = 512
    model_cfg = tmp_path / "model.json"
    model_cfg.write_text(json.dumps({
        "vocab_size": 16, "context_length": context_length, "d_model": 4,
        "n_layers": 3 if requested else 1, "n_heads": 1, "d_ff": 8,
    }), encoding="utf-8")
    tokens = np.arange(32 * context_length + 1, dtype=np.uint16) % 16
    tokens.tofile(tmp_path / "train.bin")
    tokens.tofile(tmp_path / "val.bin")
    out_dir = tmp_path / "fusion"

    fusion_variants = ("--fusion-variants", *requested) if requested else ()
    run_script(
        "run_e3.py", "--model-cfg", model_cfg, "--data-dir", tmp_path, "--out-dir", out_dir,
        "--device", "cpu", "--precision", "fp32", "--use-sdpa", "--fusion-benchmark",
        "--warmup-steps", 0, "--measure-steps", 1, "--latency-warmup", 2, "--latency-runs", 1,
        "--fusion-repeats", 1, *fusion_variants,
    )

    rows = read_json(out_dir / "e3_fusion_bench.json")["rows"]
    assert [row["variant"] for row in rows] == list(requested or FUSION_VARIANTS)
    for row in rows:
        assert row["repeat"] == 0
        assert [measurement["seq_len"] for measurement in row["forward_latency"]] == [128, 512]
        for measurement in row["forward_latency"]:
            assert measurement["warmup_runs"] == 2
            assert measurement["measured_runs"] == 1
            assert measurement["p10_ms"] == measurement["median_ms"] == measurement["p90_ms"]


def grid_checkpoint(label, prefix_nll, tail_nll):
    return {
        "label": label, "path": f"{label}.pt",
        "slices": {
            "prefix": {"nll": prefix_nll, "ppl": 3, "tokens_evaluated": 262144},
            "disjoint_tail": {"nll": tail_nll, "ppl": 4, "tokens_evaluated": 2441216},
        },
    }


def test_grid_summary_selects_by_prefix_and_reports_both_slices(tmp_path):
    entries = []
    winners = {"serial": "lr6e-4_w300", "parallel": "lr1.2e-3_w150"}
    for arm, winner in winners.items():
        for lr in ("3e-4", "6e-4", "1.2e-3"):
            for warmup in (150, 300):
                cell = f"lr{lr}_w{warmup}"
                label = f"{cell}_{arm}"
                entries.append(grid_checkpoint(label, 1, 2) if cell == winner else grid_checkpoint(label, 2, 1))
    entries.append({**entries[0], "label": "w300_seed123_serial"})
    audit = tmp_path / "audit.json"
    out = tmp_path / "grid.csv"
    audit.write_text(json.dumps({"checkpoints": entries}), encoding="utf-8")
    result = run_script("summarize_tuning_grid.py", "--audit-json", audit, "--out-csv", out)

    with out.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 12
    assert {row["seed"] for row in rows} == {"42"}
    best = [row for row in rows if row["best_by_prefix"] == "True"]
    assert [row["checkpoint"] for row in best] == [f"{cell}_{arm}.pt" for arm, cell in winners.items()]
    assert [row["disjoint_tail_nll"] for row in best] == ["2", "2"]
    assert [row["best_at_lr_edge"] for row in best] == ["False", "True"]
    assert "Extend the grid" in result.stdout


def test_extended_grid_summary_selects_on_paired_prefix_and_flags_followups(tmp_path):
    entries = [
        grid_checkpoint("lr6e-4_w150_serial", 1.75, 1.6),
        grid_checkpoint("w150_seed123_serial", 3, 1.7),
        grid_checkpoint("lr2.4e-3_w300_seed42_serial", 2, 3.8),
        grid_checkpoint("lr2.4e-3_w300_seed123_serial", 2.4, 4.2),
        grid_checkpoint("lr4.8e-3_w150_seed42_serial", 1.8, 1.5),
        grid_checkpoint("lr4.8e-3_w300_seed42_serial", 2.1, 1.5),
        grid_checkpoint("lr6e-4_w300_parallel", 3, 3.4),
        grid_checkpoint("w300_seed123_parallel", 3.25, 3.6),
        grid_checkpoint("lr2.4e-3_w300_seed123_parallel", 1, 1),
        grid_checkpoint("lr4.8e-3_w300_seed42_parallel", 3, 2),
        grid_checkpoint("w300_seed123_serial_dense", 0.5, 0.5),
    ]
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"checkpoints": entries}), encoding="utf-8")
    out = tmp_path / "grid.csv"
    aggregated = tmp_path / "aggregated.csv"
    result = run_script(
        "summarize_tuning_grid.py", "--audit-json", audit, "--out-csv", out,
        "--out-aggregated-csv", aggregated,
    )

    with out.open(newline="", encoding="utf-8") as file:
        runs = list(csv.DictReader(file))
    assert len(runs) == 10
    assert {(run["checkpoint"], run["seed"]) for run in runs if run["best_by_prefix"] == "True"} == {
        ("lr2.4e-3_w300_seed42_serial.pt", "42"),
        ("lr2.4e-3_w300_seed123_serial.pt", "123"),
        ("lr6e-4_w300_parallel.pt", "42"),
        ("w300_seed123_parallel.pt", "123"),
    }

    with aggregated.open(newline="", encoding="utf-8") as file:
        cells = {(row["arm"], row["lr"], row["warmup_steps"]): row for row in csv.DictReader(file)}
    assert len(cells) == 7
    best = {cell for cell, row in cells.items() if row["best_by_mean_prefix"] == "True"}
    assert best == {("serial", "2.4e-3", "300"), ("parallel", "6e-4", "300")}
    assert {cell for cell, row in cells.items() if row["best_at_lr_edge"] == "True"} == {
        ("parallel", "6e-4", "300"),
    }
    assert {cell for cell, row in cells.items() if row["needs_seed123"] == "True"} == {
        ("serial", "4.8e-3", "150"),
    }
    serial = cells["serial", "2.4e-3", "300"]
    assert serial["n_seeds"] == "2"
    assert [float(serial[f"prefix_nll_{stat}"]) for stat in ("seed42", "seed123", "mean", "min", "max")] == [
        2, 2.4, 2.2, 2, 2.4,
    ]
    assert [float(serial[f"disjoint_tail_nll_{stat}"]) for stat in ("seed42", "seed123", "mean", "min", "max")] == [
        3.8, 4.2, 4, 3.8, 4.2,
    ]
    serial_unpaired = cells["serial", "4.8e-3", "150"]
    assert serial_unpaired["n_seeds"] == "1"
    assert serial_unpaired["prefix_nll_seed123"] == serial_unpaired["disjoint_tail_nll_seed123"] == ""
    assert serial_unpaired["prefix_nll_mean"] == serial_unpaired["prefix_nll_min"] == serial_unpaired["prefix_nll_max"]
    assert "Disjoint tail NLL (n=2): mean=4.000000, seed 42=3.800000, seed 123=4.200000" in result.stdout
    assert "parallel lr=6e-4, warmup=300 is at the LR grid edge" in result.stdout
    assert "serial lr=4.8e-3, warmup=150 beats the selected cell on seed 42" in result.stdout


def test_extended_grid_summary_rejects_duplicate_cell_seed_labels(tmp_path):
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"checkpoints": [
        grid_checkpoint("w300_seed123_serial", 2, 2),
        grid_checkpoint("lr6e-4_w300_seed123_serial", 2, 2),
    ]}), encoding="utf-8")

    result = run_script(
        "summarize_tuning_grid.py", "--audit-json", audit, "--out-csv", tmp_path / "grid.csv",
        "--out-aggregated-csv", tmp_path / "aggregated.csv", check=False,
    )
    assert result.returncode == 2
    assert "Duplicate checkpoint for serial lr=6e-4 warmup=300 seed=123" in result.stderr
