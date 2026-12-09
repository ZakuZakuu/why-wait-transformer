import os
import shlex
import subprocess
import sys
from decimal import Decimal

import pytest

from test_formal_runners import ROOT, read_json


@pytest.mark.parametrize(("arm", "lr"), [("serial", "1.2e-3"), ("parallel", "2.4e-3")])
@pytest.mark.parametrize(("seed", "suffix"), [(42, ""), (123, "_seed123")])
def test_tuned_500m_config_matches_baseline(arm, lr, seed, suffix):
    configs = ROOT / "configs"
    baseline = read_json(configs / f"e1_{arm}_500m_a100{suffix}.json")
    tuned = read_json(configs / f"e1_{arm}_500m_lr{lr}_w300_a100{suffix}.json")

    assert tuned["seed"] == seed
    assert tuned["train"]["checkpoint_steps"][-1] == 15259
    baseline["train"].update(lr=float(lr), min_lr=float(Decimal(lr) / 10), warmup_steps=300)
    assert tuned == baseline


@pytest.mark.parametrize(
    ("skip_long", "serial_lr", "parallel_lr"),
    [(True, None, None), (False, "0.001200", "0.002400")],
    ids=["defaults-skip-long", "env-override-with-long"],
)
def test_e2_fusion_resolves_selected_grid_cells(tmp_path, skip_long, serial_lr, parallel_lr):
    (tmp_path / "configs").symlink_to(ROOT / "configs", target_is_directory=True)
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    git = venv / "bin" / "git"
    git.write_text("#!/bin/sh\nprintf 'git %s\\n' \"$*\"\n", encoding="utf-8")
    git.chmod(0o755)
    (venv / "bin" / "activate").write_text(
        """nvidia-smi() { :; }
python() {
    if [[ "$1" == - ]]; then
        "${TEST_PYTHON}" "$@"
    else
        printf 'python '
        printf '%q ' "$@"
        printf '\\n'
    fi
}
""",
        encoding="utf-8",
    )
    data = tmp_path / "data" / "prepared_fineweb_100m"
    grid = tmp_path / "results" / "phase2_tuning_grid"
    e2 = tmp_path / "results" / "phase2_e2_fusion"
    short_finals = [
        grid / f"lr2.4e-3_w300_seed{seed}/parallel/checkpoints/step_003052.pt" for seed in (42, 123)
    ]
    for path in short_finals:
        path.parent.mkdir(parents=True)
        path.touch()
    env = {
        **os.environ, "HOME": str(tmp_path), "PROJECT_DIR": str(tmp_path), "VENV_DIR": str(venv),
        "PATH": f"{venv / 'bin'}{os.pathsep}{os.environ['PATH']}",
        "TEST_PYTHON": sys.executable, "DATA_DIR": str(data), "GRID_OUT": str(grid), "E2_OUT": str(e2),
        "LONG_OUT_42": str(tmp_path / "results/e1_500m_a100_seed42"),
        "LONG_OUT_123": str(tmp_path / "results/e1_500m_a100_seed123"),
        "RUN_HYBRID": "0",
    }
    for key in ("SKIP_LONG", "LR", "WARMUP", "PARALLEL_LR", "PARALLEL_WARMUP"):
        env.pop(key, None)
    if not skip_long:  # web submission passes no env vars; here we exercise explicit overrides
        env.update(SKIP_LONG="0", LR=serial_lr, WARMUP="300", PARALLEL_LR=parallel_lr, PARALLEL_WARMUP="300")
    result = subprocess.run(
        ["bash", str(ROOT / "slurm/11_e2_fusion_a100.sbatch")],
        env=env, check=True, capture_output=True, text=True, timeout=30,
    )
    print(result.stdout)
    calls = [shlex.split(line)[1:] for line in result.stdout.splitlines() if line.startswith("python ")]
    train_calls = [call for call in calls if call[0] == "scripts/run_single.py"]
    assert len(train_calls) == 2
    for seed, train, short_final in zip((42, 123), train_calls, short_finals, strict=True):
        dense_run = e2 / f"lr1.2e-3_w300_serial_dense_seed{seed}"
        cfg = e2 / "configs" / f"e1_serial_lr1.2e-3_w300_dense_seed{seed}.json"
        assert train == [
            "scripts/run_single.py", "--cfg", str(cfg), "--data-dir", str(data),
            "--out-dir", str(dense_run), "--init-weights", f"results/e1_a100_seed{seed}/shared_init.pt",
        ]
        config = read_json(cfg)
        assert config["seed"] == seed
        assert config["train"]["lr"] == 1.2e-3
        assert config["train"]["warmup_steps"] == 300
        e2_calls = [call for call in calls if str(e2 / f"100m_seed{seed}") in call]
        assert [call[-6:] for call in e2_calls if "--alphas" in call] == [
            ["--alphas", "0", "0.05", "0.1", "0.5", "1"],
        ]
        assert [call[-3:] for call in e2_calls if "--resample" in call] == [
            ["--serial-run-dir", str(dense_run), "--resample"],
        ]
        assert [call[-3:] for call in e2_calls if "--reverse-injection" in call] == [
            ["--checkpoints", str(short_final), "--reverse-injection"],
        ]
        long_calls = [call for call in calls if str(e2 / f"500m_seed{seed}") in call]
        assert len(long_calls) == (0 if skip_long else 3)
    assert [call[call.index("--out-dir") + 1] for call in calls if call[0] == "scripts/run_e3.py"] == [
        str(e2 / "fusion_eager"), str(e2 / "fusion_sdpa"),
    ]
