import csv
import json
from pathlib import Path
from statistics import median

import numpy as np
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


def test_fusion_cli_overrides_latency_and_repeat_counts(tmp_path):
    context_length = 512
    model_cfg = tmp_path / "model.json"
    model_cfg.write_text(json.dumps({
        "vocab_size": 16, "context_length": context_length, "d_model": 4,
        "n_layers": 1, "n_heads": 1, "d_ff": 8,
    }), encoding="utf-8")
    tokens = np.arange(32 * context_length + 1, dtype=np.uint16) % 16
    tokens.tofile(tmp_path / "train.bin")
    tokens.tofile(tmp_path / "val.bin")
    out_dir = tmp_path / "fusion"

    run_script(
        "run_e3.py", "--model-cfg", model_cfg, "--data-dir", tmp_path, "--out-dir", out_dir,
        "--device", "cpu", "--precision", "fp32", "--use-sdpa", "--fusion-benchmark",
        "--warmup-steps", 0, "--measure-steps", 1, "--latency-warmup", 2, "--latency-runs", 1,
        "--fusion-repeats", 1,
    )

    rows = read_json(out_dir / "e3_fusion_bench.json")["rows"]
    assert [row["variant"] for row in rows] == list(FUSION_VARIANTS)
    for row in rows:
        assert row["repeat"] == 0
        assert [measurement["seq_len"] for measurement in row["forward_latency"]] == [128, 512]
        for measurement in row["forward_latency"]:
            assert measurement["warmup_runs"] == 2
            assert measurement["measured_runs"] == 1
            assert measurement["p10_ms"] == measurement["median_ms"] == measurement["p90_ms"]


def test_grid_summary_selects_by_prefix_and_reports_both_slices(tmp_path):
    entries = []
    winners = {"serial": "lr6e-4_w300", "parallel": "lr1.2e-3_w150"}
    for arm, winner in winners.items():
        for lr in ("3e-4", "6e-4", "1.2e-3"):
            for warmup in (150, 300):
                cell = f"lr{lr}_w{warmup}"
                label = f"{cell}_{arm}"
                best_prefix = cell == winner
                entries.append({
                    "label": label, "path": f"{label}.pt",
                    "slices": {
                        "prefix": {"nll": 1 if best_prefix else 2, "ppl": 3, "tokens_evaluated": 262144},
                        "disjoint_tail": {"nll": 2 if best_prefix else 1, "ppl": 4, "tokens_evaluated": 2441216},
                    },
                })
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
