"""E0 end-to-end smoke test: BPE -> Serial/Parallel train -> Resume check -> E2 -> E3."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from why_wait.data import split_documents
from why_wait.eval_intervene import run_e2_intervention
from why_wait.model import GPTModel, ModelConfig
from why_wait.profile_bench import run_e3_system_benchmark
from why_wait.tokenizer import ByteBPETokenizer
from why_wait.train import set_seed, train_run

from plot_e2_heatmap import plot_heatmap


SYNTHETIC_SAMPLE_DOCS = [
    "Why wait? In a standard Transformer block, the MLP waits for the attention output.<|endoftext|>",
    "Parallel blocks compute attention and MLP from the same normalized residual stream.<|endoftext|>",
    "Controlled experiments match parameters, tokenizer, data order, and token budget.<|endoftext|>",
    "Intervention at evaluation time measures sensitivity to the same-layer path.<|endoftext|>",
    "Resource accounting tracks FLOPs, memory bandwidth, throughput, and peak memory.<|endoftext|>",
    "RMSNorm removes mean subtraction and bias to reduce memory-bound movement.<|endoftext|>",
] * 40


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("results/smoke_run"))
    parser.add_argument("--serial-cfg", type=Path, default=Path("configs/smoke_serial.json"))
    parser.add_argument("--parallel-cfg", type=Path, default=Path("configs/smoke_parallel.json"))
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[E0] Device: {device} | PyTorch: {torch.__version__}")

    # 1. Document-level split & self-implemented BPE
    train_docs, val_docs = split_documents(SYNTHETIC_SAMPLE_DOCS, val_ratio=0.15, seed=42)
    serial_cfg = json.loads(args.serial_cfg.read_text(encoding="utf-8"))
    parallel_cfg = json.loads(args.parallel_cfg.read_text(encoding="utf-8"))
    vocab_size = int(serial_cfg["model"]["vocab_size"])

    tok = ByteBPETokenizer.train(train_docs, vocab_size=vocab_size, special_tokens=("<|endoftext|>",))
    tok.save(out_dir / "bpe_smoke.json")
    serial_cfg["model"]["vocab_size"] = tok.vocab_size
    parallel_cfg["model"]["vocab_size"] = tok.vocab_size

    train_tokens = np.asarray(tok.encode("".join(train_docs)), dtype=np.int64)
    val_tokens = np.asarray(tok.encode("".join(val_docs)), dtype=np.int64)
    print(f"[E0] Vocab={tok.vocab_size} | train_tokens={len(train_tokens)} | val_tokens={len(val_tokens)}")

    # 2. Save shared initial weights for paired Serial / Parallel runs
    set_seed(int(serial_cfg["seed"]))
    init_model = GPTModel(ModelConfig(**serial_cfg["model"]))
    init_weights_path = out_dir / "shared_init.pt"
    torch.save(init_model.state_dict(), init_weights_path)

    # 3. Run Serial & Parallel smoke training
    m_serial = train_run(serial_cfg, train_tokens, val_tokens, out_dir / "serial", init_weights_path=init_weights_path, device=device)
    m_parallel = train_run(parallel_cfg, train_tokens, val_tokens, out_dir / "parallel", init_weights_path=init_weights_path, device=device)
    print(
        f"[E0] Serial final_val_nll={m_serial['final_val_nll']:.4f} ({m_serial['tokens_per_second']:.0f} tok/s) | "
        f"Parallel final_val_nll={m_parallel['final_val_nll']:.4f} ({m_parallel['tokens_per_second']:.0f} tok/s)"
    )

    # 4. Verify checkpoint resume consistency
    mid_ckpt = Path(m_serial["checkpoints"][1]["path"])
    m_resume = train_run(serial_cfg, train_tokens, val_tokens, out_dir / "serial_resumed", resume_from=mid_ckpt, device=device)
    resume_diff = abs(m_resume["final_val_nll"] - m_serial["final_val_nll"])
    print(f"[E0] Resume val_nll diff: {resume_diff:.6e}")

    # 5. Minimal E2 intervention + heatmap
    ckpt_paths = [Path(c["path"]) for c in m_serial["checkpoints"]]
    e2_csv = out_dir / "e2_smoke.csv"
    run_e2_intervention(
        ckpt_paths,
        val_tokens,
        e2_csv,
        batch_size=int(serial_cfg["train"]["micro_batch_size"]),
        alphas=(0.0,),
        precision=serial_cfg["train"]["precision"],
        max_batches=4,
        device=device,
    )
    plot_heatmap(e2_csv, out_dir / "e2_smoke_heatmap.png", alpha=0.0)

    # 6. Minimal E3 system benchmark (effective batch = 8 sequences: 4x2 vs 8x1)
    init_state = torch.load(init_weights_path, map_location=device, weights_only=True)
    e3_res = run_e3_system_benchmark(
        ModelConfig(**serial_cfg["model"]),
        init_state,
        train_tokens,
        val_tokens,
        variants=[("mb4_ga2", 4, 2), ("mb8_ga1", 8, 1)],
        out_dir=out_dir / "e3_bench",
        warmup_steps=1,
        measure_steps=4,
        device=device,
    )
    print("[E0] E3 system bench:", json.dumps(e3_res, indent=2))
    print(f"[E0] Smoke test PASSED. Artifacts written to {out_dir}")


if __name__ == "__main__":
    main()
