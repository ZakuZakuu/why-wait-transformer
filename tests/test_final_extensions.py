import csv
import hashlib
import json
from runpy import run_path

import pytest
import torch

from test_formal_runners import ROOT, read_json, run_script
from why_wait.data import load_token_bin, save_token_bin, split_documents
from why_wait.model import GPTModel, ModelConfig
from why_wait.profile_bench import run_e3_system_benchmark
from why_wait.tokenizer import ByteBPETokenizer


@pytest.fixture
def tiny_run(tmp_path):
    config = {
        "seed": 42,
        "model": {
            "vocab_size": 257, "context_length": 4, "d_model": 8,
            "n_layers": 2, "n_heads": 2, "d_ff": 16,
        },
        "train": {
            "micro_batch_size": 1, "grad_accum_steps": 1, "max_steps": 3,
            "checkpoint_steps": [0, 3], "lr": 0.001, "precision": "fp32",
        },
    }
    data = tmp_path / "data"
    manifest = {
        f"{split}_sha256": save_token_bin(list(range(17)), data / f"{split}.bin")
        for split in ("train", "val")
    }
    (data / "data_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return config, data


def test_run_single_hybrid_init_resume_and_validation(tmp_path, tiny_run):
    config, data = tiny_run
    init = tmp_path / "init.pt"
    state = GPTModel(ModelConfig(**config["model"])).state_dict()
    torch.save(state, init)
    config["model"].update(parallel=True, serial_layers=[0])
    config_path = tmp_path / "hybrid.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    out = tmp_path / "run"
    flags = ("--cfg", config_path, "--data-dir", data, "--out-dir", out, "--device", "cpu")
    run_script("run_single.py", *flags, "--init-weights", init, "--max-steps", 1)
    manifest = read_json(out / "run_manifest.json")
    assert manifest["tokens_seen"] == 4
    assert [row["step"] for row in manifest["checkpoints"]] == [0, 1]
    step_zero, step_one = [row["path"] for row in manifest["checkpoints"]]
    initial = torch.load(step_zero, weights_only=False)
    assert initial["model_config"]["serial_layers"] == [0]
    for name, weight in initial["model_state"].items():
        torch.testing.assert_close(weight, state[name], rtol=0, atol=0)

    run_script("run_single.py", *flags, "--resume-from", step_one, "--max-steps", 2)
    assert read_json(out / "run_manifest.json")["tokens_seen"] == 8

    save_token_bin([1, 2, 3], data / "val.bin")
    failed = run_script("run_single.py", *flags, check=False)
    assert failed.returncode == 2
    assert "val_sha256" in failed.stderr
    save_token_bin([257], data / "val.bin")
    failed = run_script("run_single.py", *flags, check=False)
    assert failed.returncode == 2
    assert "vocab_size=257" in failed.stderr


def test_run_e2_single_checkpoint_sweep(tmp_path, tiny_run):
    config, data = tiny_run
    checkpoint = tmp_path / "step_003052.pt"
    torch.save({
        "step": 3052, "tokens_seen": 100_007_936, "model_config": config["model"],
        "model_state": GPTModel(ModelConfig(**config["model"])).state_dict(),
    }, checkpoint)
    out = tmp_path / "interventions"
    run_script(
        "run_e2.py", "--checkpoints", checkpoint, "--skip-heatmaps",
        "--val-bin", data / "val.bin", "--out-dir", out, "--batch-size", 1,
        "--max-batches", 1, "--device", "cpu", "--alphas", 0.0, 0.25, 0.75, 1.0,
    )
    with (out / "e2_intervention.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert {(int(row["step"]), int(row["layer"]), float(row["alpha"])) for row in rows} == {
        (3052, layer, alpha) for layer in (0, 1) for alpha in (0.0, 0.25, 0.75, 1.0)
    }
    assert all(float(row["delta_nll"]) == 0.0 for row in rows if row["alpha"] == "1.0")
    assert not list(out.glob("*.png"))


def test_extend_train_data_preserves_prefix_and_excludes_held_out_rows(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    prepare = run_path(str(ROOT / "scripts" / "prepare_data.py"))["main"]
    extend = run_path(str(ROOT / "scripts" / "extend_train_data.py"))["main"]
    base_docs = ["alpha", "beta", "gamma"]
    _, held_out = split_documents(base_docs, val_ratio=0.02, seed=42)
    source = tmp_path / "source.jsonl"

    def write_rows(documents):
        source.write_text(
            "\n".join(json.dumps({"body": doc}) for doc in documents) + "\ninvalid trailing JSON",
            encoding="utf-8",
        )

    new_docs = ["new training row", "another training row"]
    write_rows(["  ", *base_docs, *held_out, *new_docs, "unused row"])
    base = tmp_path / "base"
    prepare([
        "--input-jsonl", str(source), "--text-field", "body", "--max-docs", "3",
        "--vocab-size", "260", "--out-dir", str(base),
    ])
    manifest = read_json(base / "data_manifest.json")
    tokenizer = ByteBPETokenizer.load(base / "bpe.json")
    delimiter = tokenizer.special_tokens["<|endoftext|>"]
    new_ids = [token for doc in new_docs for token in [*tokenizer.encode(doc), delimiter]]
    target = manifest["train_tokens"] + len(new_ids) - 1
    out = tmp_path / "extended"
    flags = [
        "--base-dir", str(base), "--out-dir", str(out), "--input-jsonl", str(source),
        "--target-train-tokens", str(target),
    ]
    extend(flags)
    result = read_json(out / "data_manifest.json")
    original_train = (base / "train.bin").read_bytes()
    assert (out / "train.bin").read_bytes().startswith(original_train)
    assert load_token_bin(out / "train.bin")[manifest["train_tokens"]:].tolist() == new_ids
    for name in ("bpe.json", "val.bin"):
        assert (out / name).read_bytes() == (base / name).read_bytes()
    assert result["val_sha256"] == manifest["val_sha256"]
    assert result["train_tokens"] == target + 1
    assert result["train_sha256"] == hashlib.sha256((out / "train.bin").read_bytes()).hexdigest()
    assert result["train_docs"] == manifest["train_docs"] + len(new_docs)
    assert result["extension"]["skipped_val_duplicates"] == 1

    failed_out = tmp_path / "failed"
    flags[3] = str(failed_out)
    write_rows([doc for doc in base_docs if doc not in held_out] + [*new_docs, *held_out])
    with pytest.raises(SystemExit, match="2"):
        extend(flags)
    assert "source prefix" in capsys.readouterr().err
    assert not failed_out.exists()
    (base / "train.bin").write_bytes(original_train + b"\x00\x00")
    with pytest.raises(SystemExit, match="2"):
        extend(flags)
    assert "train_sha256" in capsys.readouterr().err
    assert not failed_out.exists()


def test_run_e3_sdpa_and_variant_filter(tmp_path, tiny_run, monkeypatch, capsys):
    config, data = tiny_run
    model_path = tmp_path / "model.json"
    model_path.write_text(json.dumps(config), encoding="utf-8")
    e3 = tmp_path / "e3.json"
    e3.write_text(json.dumps({
        "warmup_steps": 0, "measure_steps": 1,
        "variants": [
            {"name": "mb8_ga4", "micro_batch_size": 8, "grad_accum_steps": 4},
            {"name": "mb16_ga2", "micro_batch_size": 16, "grad_accum_steps": 2},
        ],
    }), encoding="utf-8")
    main = run_path(str(ROOT / "scripts" / "run_e3.py"))["main"]
    for split in ("train", "val"):
        save_token_bin(list(range(145)), data / f"{split}.bin")

    def benchmark(model_cfg, state, train, val, variants, **kwargs):
        assert model_cfg.use_sdpa is True
        assert GPTModel(model_cfg).blocks[0].attention.use_sdpa is True
        assert variants == [("mb16_ga2", 16, 2)]
        assert kwargs["device"] == torch.device("cpu")
        assert kwargs["eval_batch_size"] == 8
        return run_e3_system_benchmark(model_cfg, state, train, val, variants, **kwargs)

    monkeypatch.setitem(main.__globals__, "run_e3_system_benchmark", benchmark)
    out = tmp_path / "bench"
    flags = [
        "--model-cfg", str(model_path), "--e3-cfg", str(e3), "--data-dir", str(data),
        "--out-dir", str(out), "--device", "cpu", "--use-sdpa",
    ]
    main([*flags, "--variants", "mb16_ga2"])
    assert [row["variant"] for row in read_json(out / "e3_system_bench.json")] == ["mb16_ga2"]
    with pytest.raises(SystemExit, match="2"):
        main([*flags, "--variants", "unknown"])
    assert "Unknown E3 variants: unknown" in capsys.readouterr().err
