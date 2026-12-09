from copy import deepcopy

import pytest
import torch

from why_wait.fused_parallel import FusedParallelBlock, GroupedFusedBlock, fuse_model, fuse_parallel_model
from why_wait.model import GPTModel, ModelConfig


def small_model(**kwargs):
    return GPTModel(ModelConfig(
        vocab_size=37, context_length=8, d_model=16, n_layers=2, n_heads=2, d_ff=24,
        rms_eps=1e-5, **kwargs,
    ))


@pytest.mark.parametrize("use_sdpa", [False, True], ids=["eager", "sdpa"])
@pytest.mark.parametrize("fuse_output", [False, True], ids=["input-only", "input-output"])
def test_fused_parallel_matches_logits_and_all_gradients(use_sdpa, fuse_output):
    torch.manual_seed(7)
    reference = small_model(parallel=True, use_sdpa=use_sdpa)
    with torch.no_grad():
        for block in reference.blocks:
            block.norm1.weight.uniform_(0.5, 1.5)
            block.norm2.weight.uniform_(0.5, 1.5)

    candidate = deepcopy(reference)
    original_params = dict(candidate.named_parameters())
    fused = fuse_parallel_model(candidate, fuse_output=fuse_output)
    fused_params = dict(fused.named_parameters())
    assert fused_params.keys() == original_params.keys()
    assert all(fused_params[name] is param for name, param in original_params.items())

    tokens = torch.randint(0, 37, (3, 7))
    targets = torch.randint(0, 37, tokens.shape)
    expected_logits, expected_loss = reference(tokens, targets)
    actual_logits, actual_loss = fused(tokens, targets)
    torch.testing.assert_close(actual_logits, expected_logits, atol=1e-5, rtol=1e-5)
    expected_loss.backward()
    actual_loss.backward()
    for name, param in reference.named_parameters():
        grad = fused_params[name].grad
        assert param.grad is not None and grad is not None, name
        torch.testing.assert_close(grad, param.grad, atol=1e-6, rtol=1e-5, msg=name)


@pytest.mark.parametrize("fuse_output", [False, True], ids=["input-only", "input-output"])
def test_folded_inference_matches_live_weights_and_training_discards_fold(fuse_output):
    torch.manual_seed(7)
    model = fuse_parallel_model(small_model(parallel=True), fuse_output=fuse_output).eval()
    tokens = torch.randint(0, 37, (1, 8))
    with torch.inference_mode():
        expected, _ = model(tokens)
        for block in model.blocks:
            block.fold()
        torch.testing.assert_close(model(tokens)[0], expected, atol=0, rtol=0)
    assert not any("folded" in name for name in model.state_dict())

    model.train()
    with torch.no_grad():
        model.blocks[0].attention.wq.weight.zero_()
        updated, _ = model(tokens)
    assert not torch.equal(updated, expected)
    with torch.inference_mode():
        torch.testing.assert_close(model.eval()(tokens)[0], updated, atol=0, rtol=0)


@pytest.mark.parametrize("parallel,serial_layers", [(False, None), (True, [0])], ids=["serial", "hybrid"])
def test_fusion_rejects_non_parallel_model(parallel, serial_layers):
    model = small_model(parallel=parallel, serial_layers=serial_layers)
    with pytest.raises(ValueError, match="pure Parallel"):
        fuse_parallel_model(model)


@pytest.mark.parametrize(
    ("parallel", "serial_layers", "mode"),
    [(False, None, "grouped"), (True, None, "grouped"), (True, [0, 1, 7], "full_inout")],
    ids=["serial-grouped", "parallel-grouped", "hybrid-full-inout"],
)
def test_new_fusion_modes_match_forward_gradients_and_fold(parallel, serial_layers, mode):
    torch.manual_seed(7)
    reference = GPTModel(ModelConfig(vocab_size=37, context_length=8, d_model=16, n_layers=8,
                                     n_heads=2, d_ff=24, parallel=parallel, serial_layers=serial_layers))
    with torch.no_grad():
        for block in reference.blocks:
            block.norm1.weight.uniform_(0.5, 1.5)
            block.norm2.weight.uniform_(0.5, 1.5)
    candidate = deepcopy(reference)
    original_parameters = dict(candidate.named_parameters())
    fuse_model(candidate, mode)
    assert all(parameter is original_parameters[name] for name, parameter in candidate.named_parameters())
    for idx, block in enumerate(candidate.blocks):
        if serial_layers is not None and idx not in serial_layers:
            assert isinstance(block, FusedParallelBlock) and block.fuse_output
        else:
            assert isinstance(block, GroupedFusedBlock)

    tokens = torch.randint(0, 37, (2, 7))
    targets = torch.randint(0, 37, tokens.shape)
    expected, expected_loss = reference(tokens, targets)
    actual, actual_loss = candidate(tokens, targets)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
    expected_loss.backward()
    actual_loss.backward()
    for name, parameter in reference.named_parameters():
        gradient = original_parameters[name].grad
        assert gradient is not None, name
        torch.testing.assert_close(gradient, parameter.grad, atol=1e-6, rtol=1e-5, msg=name)

    with pytest.raises(ValueError, match="eval"):
        candidate.blocks[0].fold()
    candidate.eval()
    with torch.inference_mode():
        live, _ = candidate(tokens)
        for block in candidate.blocks:
            block.fold()
        torch.testing.assert_close(candidate(tokens)[0], live, atol=0, rtol=0)
    assert not any("folded" in name for name in candidate.state_dict())
    candidate.train()
    with torch.no_grad():
        candidate.blocks[0].attention.wq.weight.zero_()
        assert not torch.equal(candidate(tokens)[0], live)
