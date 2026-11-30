import copy
import torch
from why_wait.optimizer import AdamW, cosine_lr_schedule


def test_custom_adamw_matches_pytorch_reference():
    torch.manual_seed(7)
    ref_layer = torch.nn.Linear(16, 8)
    our_layer = copy.deepcopy(ref_layer)

    ref_opt = torch.optim.AdamW(ref_layer.parameters(), lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    our_opt = AdamW(our_layer.parameters(), lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)

    for _ in range(5):
        x = torch.randn(4, 16)
        ref_opt.zero_grad()
        our_opt.zero_grad()
        ref_layer(x).pow(2).mean().backward()
        our_layer(x).pow(2).mean().backward()
        ref_opt.step()
        our_opt.step()

    for p_ref, p_our in zip(ref_layer.parameters(), our_layer.parameters()):
        assert torch.allclose(p_ref, p_our, atol=1e-6, rtol=1e-5)


def test_cosine_lr_schedule_bounds():
    assert abs(cosine_lr_schedule(0, 1e-3, 1e-4, 4, 20) - 2.5e-4) < 1e-9
    assert abs(cosine_lr_schedule(3, 1e-3, 1e-4, 4, 20) - 1e-3) < 1e-9
    assert abs(cosine_lr_schedule(20, 1e-3, 1e-4, 4, 20) - 1e-4) < 1e-9
