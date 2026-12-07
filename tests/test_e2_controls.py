import csv
import io
from dataclasses import asdict

import numpy as np
import pytest
import torch

from why_wait.eval_intervene import resample_permutation, run_e2_intervention
from why_wait.model import GPTModel, ModelConfig
from why_wait.train import evaluate_nll


CPU = torch.device("cpu")


def small_model(**kwargs):
    torch.manual_seed(42)
    return GPTModel(ModelConfig(
        vocab_size=32, context_length=4, d_model=16, n_layers=2, n_heads=2, d_ff=24, **kwargs,
    ))


def write_checkpoint(path, model):
    torch.save({"model_config": asdict(model.cfg), "model_state": model.state_dict(),
                "step": 3, "tokens_seen": 48}, path)


def test_default_serial_intervention_csv_bytes(tmp_path):
    model = small_model()
    checkpoint = tmp_path / "serial.pt"
    out = tmp_path / "e2_intervention.csv"
    write_checkpoint(checkpoint, model)
    val = np.arange(33, dtype=np.uint16) % 32
    baseline = evaluate_nll(model, val, 4, CPU, precision="fp32")
    expected = io.StringIO(newline="")
    writer = csv.writer(expected)
    writer.writerow(("step", "tokens_seen", "layer", "alpha", "baseline_nll", "intervened_nll", "delta_nll"))
    for layer in range(model.cfg.n_layers):
        intervened = evaluate_nll(model, val, 4, CPU, precision="fp32", layer_alphas={layer: 0.0})
        writer.writerow((3, 48, layer, 0.0, baseline, intervened, intervened - baseline))

    run_e2_intervention([checkpoint], val, out, batch_size=4, precision="fp32", device=CPU)
    assert out.read_bytes() == expected.getvalue().encode("utf-8")


def test_serial_resample_identity_matches_baseline_and_derangement_swaps_attention(tmp_path):
    model = small_model().eval()
    tokens = torch.tensor([[1, 5, 9, 2], [3, 7, 2, 6], [2, 1, 0, 3], [0, 8, 5, 10]])
    permutation = resample_permutation(len(tokens))
    torch.testing.assert_close(permutation, resample_permutation(len(tokens)))
    torch.testing.assert_close(permutation.sort().values, torch.arange(len(tokens)))
    assert torch.all(permutation != torch.arange(len(tokens)))
    with torch.inference_mode():
        baseline, _ = model(tokens)
        identity, _ = model(tokens, layer_attn_permutations={0: torch.arange(len(tokens))})
        torch.testing.assert_close(identity, baseline, atol=0, rtol=0)

        block = model.blocks[0]
        x = model.tok_emb(tokens)
        cos, sin = model.rope_cos, model.rope_sin
        a = block.attention(block.norm1(x), cos, sin)
        expected = x + a + block.mlp(block.norm2(x + a[permutation]))
        actual = block(x, cos, sin, intervene_attn_permutation=permutation)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    checkpoint = tmp_path / "serial.pt"
    write_checkpoint(checkpoint, model)
    val = np.arange(33, dtype=np.uint16) % 32
    rows = run_e2_intervention([checkpoint], val, tmp_path / "resample.csv", batch_size=4,
                               precision="fp32", device=CPU, mode="resample")
    assert [row["layer"] for row in rows] == [0, 1]
    expected_nll = evaluate_nll(model, val, 4, CPU, precision="fp32", layer_attn_permutations={0: permutation})
    assert rows[0]["intervened_nll"] == expected_nll


@pytest.mark.parametrize("serial_layers", [None, [0]], ids=["parallel", "hybrid"])
def test_reverse_injection_uses_block_specific_noop(tmp_path, serial_layers):
    model = small_model(parallel=True, serial_layers=serial_layers)
    checkpoint = tmp_path / "model.pt"
    write_checkpoint(checkpoint, model)
    val = np.arange(33, dtype=np.uint16) % 32
    rows = run_e2_intervention([checkpoint], val, tmp_path / "reverse.csv", batch_size=4,
                               precision="fp32", device=CPU, mode="reverse_injection", alphas=(0.0, 1.0))
    target_layers = [0, 1] if serial_layers is None else [1]
    assert [(row["layer"], row["alpha"]) for row in rows] == [
        (layer, alpha) for layer in target_layers for alpha in (0.0, 1.0)
    ]
    assert all(row["delta_nll"] == 0.0 for row in rows[::2])
    assert all(row["delta_nll"] != 0.0 for row in rows[1::2])
