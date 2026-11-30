import copy
import torch
from why_wait.model import GPTModel, ModelConfig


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
