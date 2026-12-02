import json
import math
from dataclasses import asdict
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest
import torch

from why_wait.data import save_token_bin
from why_wait.model import GPTModel, ModelConfig
from why_wait.train import evaluate_nll


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eval_full_val.py"
CPU = torch.device("cpu")


@pytest.fixture
def tiny_audit(tmp_path):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        tokens = np.arange(29, dtype=np.int64)
        val_bin = tmp_path / "val.bin"
        save_token_bin(tokens, val_bin)
        cfg = ModelConfig(
            vocab_size=32, context_length=2, d_model=8, n_layers=1, n_heads=2, d_ff=16,
        )
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(17)
            model = GPTModel(cfg)
            # Amplify the tiny random weights so alpha changes are measurable.
            for parameter in model.parameters():
                if parameter.ndim == 2:
                    parameter.mul_(10)
        ckpt = tmp_path / "serial.pt"
        torch.save({"model_config": asdict(cfg), "model_state": model.state_dict()}, ckpt)
        yield model, tokens, val_bin, ckpt
    finally:
        torch.set_num_threads(threads)


def test_evaluates_prefix_disjoint_tail_and_full_val(tiny_audit, tmp_path, capsys):
    model, tokens, val_bin, ckpt = tiny_audit
    main = run_path(str(SCRIPT))["main"]
    out = tmp_path / "audit" / "summary.json"
    main([
        "--data-dir", str(val_bin.parent), "--checkpoints", f"first={ckpt}", f"second={ckpt}",
        "--out-json", str(out), "--batch-size", "2", "--prefix-tokens", "11",
        "--precision", "fp32", "--device", "cpu",
    ])

    report = json.loads(out.read_text(encoding="utf-8"))
    assert [checkpoint["label"] for checkpoint in report["checkpoints"]] == ["first", "second"]
    assert report["alpha_check"] is None

    # The four-target batch stride drops three prefix targets and one tail
    # target. The scored target positions are 1–8 and 12–27, respectively.
    expected_slices = {
        "prefix": tokens[:9],
        "disjoint_tail": tokens[11:28],
        "full_val": tokens,
    }
    assert set(expected_slices["prefix"][1:]).isdisjoint(expected_slices["disjoint_tail"][1:])
    expected_nlls = {
        name: evaluate_nll(model, scored, 2, CPU, precision="fp32")
        for name, scored in expected_slices.items()
    }
    assert len(set(expected_nlls.values())) == 3
    for checkpoint in report["checkpoints"]:
        assert checkpoint["slices"].keys() == expected_slices.keys()
        for name, metrics in checkpoint["slices"].items():
            assert metrics["tokens_evaluated"] == len(expected_slices[name]) - 1
            assert metrics["nll"] == pytest.approx(expected_nlls[name])
            assert metrics["ppl"] == pytest.approx(math.exp(expected_nlls[name]))

    output = capsys.readouterr().out
    for name in expected_slices:
        assert name in output


def test_alpha_check_evaluates_block_zero_on_both_slices(tiny_audit, tmp_path, capsys):
    model, tokens, val_bin, ckpt = tiny_audit
    main = run_path(str(SCRIPT))["main"]
    out = tmp_path / "summary.json"
    main([
        "--val-bin", str(val_bin), "--checkpoints", f"serial={ckpt}", "--out-json", str(out),
        "--batch-size", "2", "--prefix-tokens", "12", "--precision", "fp32",
        "--device", "cpu", "--alpha-check-ckpt", str(ckpt),
    ])

    report = json.loads(out.read_text(encoding="utf-8"))
    sweep = report["alpha_check"]
    assert sweep["layer"] == 0
    expected_slices = {"prefix": tokens[:13], "disjoint_tail": tokens[12:]}
    assert sweep["slices"].keys() == expected_slices.keys()
    for name, sliced_tokens in expected_slices.items():
        metrics = sweep["slices"][name]
        assert metrics["tokens_evaluated"] == len(sliced_tokens) - 1
        rows = metrics["alphas"]
        assert [row["alpha"] for row in rows] == [0.0, 0.1, 0.5, 1.0]
        baseline = evaluate_nll(model, sliced_tokens, 2, CPU, precision="fp32")
        for row in rows:
            intervened = evaluate_nll(
                model, sliced_tokens, 2, CPU, precision="fp32", layer_alphas={0: row["alpha"]},
            )
            assert row["baseline_nll"] == pytest.approx(baseline)
            assert row["intervened_nll"] == pytest.approx(intervened)
            assert row["delta_nll"] == pytest.approx(intervened - baseline)
        assert rows[0]["delta_nll"] != pytest.approx(0.0)
        assert rows[-1]["delta_nll"] == pytest.approx(0.0)

    assert "Block 0 alpha check" in capsys.readouterr().out
