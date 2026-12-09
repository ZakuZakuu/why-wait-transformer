import copy
import math
from dataclasses import asdict, replace

import pytest
import torch

from why_wait.model import GPTModel, ModelConfig, RMSNorm, TransformerBlock
from why_wait.train import load_checkpoint


def _small_cfg(parallel: bool) -> ModelConfig:
    return ModelConfig(
        vocab_size=128,
        context_length=16,
        d_model=32,
        n_layers=3,
        n_heads=4,
        d_ff=88,
        parallel=parallel,
        use_sdpa=False,
    )


@pytest.mark.parametrize("tie_embeddings", [False, True])
def test_normal_init_matches_legacy_rng_sequence(tie_embeddings):
    cfg = replace(_small_cfg(parallel=False), tie_embeddings=tie_embeddings)
    torch.manual_seed(42)
    expected = torch.nn.Module()
    expected.tok_emb = torch.nn.Embedding(cfg.vocab_size, cfg.d_model)
    expected.blocks = torch.nn.ModuleList(TransformerBlock(cfg) for _ in range(cfg.n_layers))
    expected.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_eps)
    expected.lm_head = torch.nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
    if cfg.tie_embeddings:
        expected.lm_head.weight = expected.tok_emb.weight
    for module in expected.modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    torch.manual_seed(42)
    actual = GPTModel(cfg)
    assert cfg.init_scheme == "normal"
    torch.testing.assert_close(actual.state_dict(), expected.state_dict(), rtol=0, atol=0)


def test_residual_scaled_init_changes_only_residual_projections():
    cfg = _small_cfg(parallel=False)
    torch.manual_seed(123)
    normal_state = GPTModel(cfg).state_dict()
    torch.manual_seed(123)
    scaled_state = GPTModel(replace(cfg, init_scheme="residual_scaled")).state_dict()
    for name, weight in normal_state.items():
        if name.endswith(("attention.wo.weight", "mlp.w2.weight")):
            torch.testing.assert_close(scaled_state[name], weight / math.sqrt(2 * cfg.n_layers))
        else:
            torch.testing.assert_close(scaled_state[name], weight, rtol=0, atol=0)


def test_unknown_init_scheme_fails():
    with pytest.raises(ValueError, match="init_scheme"):
        ModelConfig(init_scheme="unknown")


def test_serial_and_parallel_parameter_count_and_equivalence():
    torch.manual_seed(0)
    m_serial = GPTModel(_small_cfg(parallel=False))
    m_parallel = GPTModel(_small_cfg(parallel=True))

    # Identical parameter count and shared initialization
    assert m_serial.num_parameters() == m_parallel.num_parameters()
    m_parallel.load_state_dict(copy.deepcopy(m_serial.state_dict()))

    x = torch.randint(0, 128, (2, 12))
    m_serial.eval()
    m_parallel.eval()

    with torch.no_grad():
        logits_s, _ = m_serial(x)
        logits_s_noop, _ = m_serial(x, layer_alphas={0: 1.0, 1: 1.0, 2: 1.0})
        logits_s_all0, _ = m_serial(x, layer_alphas={0: 0.0, 1: 0.0, 2: 0.0})
        logits_p, _ = m_parallel(x)

    assert torch.allclose(logits_s, logits_s_noop, atol=1e-6)
    assert torch.allclose(logits_s_all0, logits_p, atol=1e-6)
    assert not torch.allclose(logits_s, logits_p, atol=1e-5)


def test_hybrid_l0_serial_routing_and_parameter_count():
    torch.manual_seed(42)
    serial_cfg = _small_cfg(parallel=False)
    serial = GPTModel(serial_cfg)
    parallel = GPTModel(replace(serial_cfg, parallel=True))
    hybrid = GPTModel(replace(serial_cfg, parallel=True, serial_layers=[0]))
    hybrid.load_state_dict(serial.state_dict(), strict=True)
    parallel.load_state_dict(serial.state_dict(), strict=True)

    assert hybrid.num_parameters() == serial.num_parameters() == parallel.num_parameters()
    assert [block.parallel for block in hybrid.blocks] == [False, True, True]
    x = torch.randint(0, serial_cfg.vocab_size, (2, 8))
    with torch.no_grad():
        actual, _ = hybrid(x)
        expected, _ = serial(x, layer_alphas={1: 0.0, 2: 0.0})
        expected_from_parallel, _ = parallel(x, layer_alphas={0: 1.0})
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected_from_parallel, rtol=0, atol=0)


@pytest.mark.parametrize("layer", [-1, 3, 0.5])
def test_hybrid_rejects_invalid_serial_layer(layer):
    with pytest.raises(ValueError, match="serial_layers"):
        GPTModel(replace(_small_cfg(parallel=True), serial_layers=[layer]))


@pytest.mark.parametrize(("seed", "parallel"), [(42, False), (123, True)])
def test_legacy_checkpoint_without_serial_layers(tmp_path, seed, parallel):
    torch.manual_seed(seed)
    cfg = _small_cfg(parallel)
    original = GPTModel(cfg)
    legacy_config = asdict(cfg)
    del legacy_config["serial_layers"]
    del legacy_config["init_scheme"]
    path = tmp_path / "legacy.pt"
    torch.save({
        "model_config": legacy_config, "model_state": original.state_dict(),
        "step": 7, "tokens_seen": 112,
    }, path)

    restored = GPTModel(ModelConfig(**legacy_config))
    assert restored.cfg.serial_layers is None
    assert all(block.parallel is parallel for block in restored.blocks)
    assert load_checkpoint(path, restored, restore_rng=False) == (7, 112)
    x = torch.randint(0, cfg.vocab_size, (1, 4))
    with torch.no_grad():
        torch.testing.assert_close(restored(x)[0], original(x)[0], rtol=0, atol=0)


def test_causal_mask_prevents_future_leakage():
    torch.manual_seed(1)
    for parallel in (False, True):
        model = GPTModel(_small_cfg(parallel=parallel))
        model.eval()
        x1 = torch.randint(0, 128, (1, 10))
        x2 = x1.clone()
        x2[0, 6:] = (x2[0, 6:] + 1) % 128

        with torch.no_grad():
            out1, _ = model(x1)
            out2, _ = model(x2)

        assert torch.allclose(out1[:, :6, :], out2[:, :6, :], atol=1e-6)


def test_backward_and_tiny_overfit():
    torch.manual_seed(2)
    model = GPTModel(_small_cfg(parallel=False))
    x = torch.randint(0, 128, (2, 12))
    y = torch.randint(0, 128, (2, 12))
    _, loss0 = model(x, targets=y)
    assert loss0 is not None and torch.isfinite(loss0)
    loss0.backward()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
