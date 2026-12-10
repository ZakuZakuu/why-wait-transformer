import json
import os
import subprocess
import sys
import tarfile

from test_formal_runners import ROOT, read_json


MOCK = r"""
import json
import os
import sys
from pathlib import Path

repo, command, *args = sys.argv[1:]
with open('calls.jsonl', 'a', encoding='utf-8') as log:
    log.write(json.dumps([command, os.environ.get('CUDA_VISIBLE_DEVICES'), args]) + '\n')

def option(name):
    return args[args.index(name) + 1]

if command != 'python':
    sys.exit(0)
script = args[0]
if script == '-c':
    os.execv(sys.executable, [sys.executable, *args])
elif script == 'scripts/make_config.py':
    Path(option('--out')).write_text(json.dumps(args))
elif script == 'scripts/make_shared_init.py':
    output = Path(option('--out'))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.touch()
elif script == 'scripts/run_single.py':
    output = Path(option('--out-dir'))
    if Path('fail_runs.json').exists() and str(output) in json.loads(Path('fail_runs.json').read_text()):
        sys.exit(1)
    assert Path(option('--init-weights')).is_file()
    cfg = json.loads(Path(option('--cfg')).read_text())
    lr = cfg[cfg.index('--lr') + 1]
    seed = int(cfg[cfg.index('--seed') + 1])
    tokens = int(cfg[cfg.index('--target-tokens') + 1])
    step = (tokens + 32767) // 32768
    (output / 'checkpoints').mkdir(parents=True, exist_ok=True)
    (output / 'checkpoints' / f'step_{step:06d}.pt').touch()
    scores = json.loads(Path('scores.json').read_text())
    (output / 'run_manifest.json').write_text(json.dumps({
        'config': {'train': {'lr': lr}}, 'seed': seed,
        'final_val_nll': scores.get(str(output), 3.0),
    }))
elif script == 'scripts/select_cell.py':
    os.execv(sys.executable, [sys.executable, str(Path(repo) / script), *args[1:]])
elif script == 'scripts/eval_full_val.py':
    Path(option('--out-json')).write_text(json.dumps(args[args.index('--checkpoints') + 1:]))
else:
    sys.exit(f'Unexpected command: {args}')
"""

OUT = "results/phase4"
ARMS = ("serial", "parallel")
# Width, token budget in millions, warmup, final step, and each arm's (grid, winner).
PLAN = [
    (256, 25, 76, 763, (("4.8e-3", "9.6e-3", "1.92e-2"), "1.92e-2"),
     (("4.8e-3", "9.6e-3"), "4.8e-3")),
    (256, 50, 153, 1526, (("4.8e-3", "9.6e-3"), "4.8e-3"),
     (("4.8e-3", "9.6e-3", "1.92e-2"), "9.6e-3")),
    (256, 200, 300, 6104, (("4.8e-3", "2.4e-3"), "4.8e-3"),
     (("4.8e-3", "2.4e-3", "1.2e-3"), "1.2e-3")),
    (256, 500, 300, 15259, (("4.8e-3", "2.4e-3"), "4.8e-3"),
     (("4.8e-3", "2.4e-3"), "4.8e-3")),
    (512, 50, 153, 1526, (("1.2e-3", "2.4e-3"), "1.2e-3"),
     (("2.4e-3", "4.8e-3"), "2.4e-3")),
    (512, 200, 300, 6104, (("1.2e-3", "6e-4"), "1.2e-3"),
     (("2.4e-3", "1.2e-3"), "2.4e-3")),
    (768, 300, 300, 9156, (("1.2e-3", "6e-4", "3e-4"), "3e-4"),
     (("1.2e-3", "6e-4"), "1.2e-3")),
]


def value(args, flag):
    return args[args.index(flag) + 1]


def run_path(cell, arm, lr, seed=42):
    return f"{OUT}/{cell}/lr{lr}_seed{seed}/{arm}"


def test_dn_sweep_defaults_plan_and_resume(tmp_path):
    project = tmp_path / "why-wait-transformer"
    venv = project / ".venv/bin"
    venv.mkdir(parents=True)
    mock_path = project / "mock.py"
    mock_path.write_text(MOCK, encoding="utf-8")
    mock = f'"{sys.executable}" "{mock_path}" "{ROOT}"'
    git = venv / "git"
    git.write_text(f'#!/bin/sh\n{mock} git "$@"\n', encoding="utf-8")
    git.chmod(0o755)
    (venv / "activate").write_text(
        f'''mock() {{ {mock} "$@"; }}
python() {{ mock python "$@"; }}
nvidia-smi() {{ mock nvidia-smi "$@"; }}
tar() {{ mock tar "$@"; command tar "$@"; }}
''', encoding="utf-8",
    )
    scores = {
        run_path("d256_25m", "serial", "9.6e-3"): 2.0,
        run_path("d256_25m", "serial", "1.92e-2"): 1.0,
        run_path("d256_50m", "parallel", "9.6e-3"): 1.0,
        run_path("d256_50m", "parallel", "1.92e-2"): 2.0,
        run_path("d256_200m", "parallel", "2.4e-3"): 2.0,
        run_path("d256_200m", "parallel", "1.2e-3"): 1.0,
        run_path("d768_300m", "serial", "6e-4"): 2.0,
        run_path("d768_300m", "serial", "3e-4"): 1.0,
    }
    for width, budget, _, _, serial, parallel in PLAN:
        for arm, (grid, _) in zip(ARMS, (serial, parallel), strict=True):
            scores[run_path(f"d{width}_{budget}m", arm, grid[0])] = 2.5
    (project / "scores.json").write_text(json.dumps(scores), encoding="utf-8")
    inits = {}
    for width in (256, 512, 768):
        for seed in (42, 123):
            if width == 512:
                init = f"results/e1_a100_seed{seed}/shared_init.pt"
                (project / init).parent.mkdir(parents=True)
                (project / init).touch()
            else:
                init = f"results/phase3/inits/width_d{width}_seed{seed}/shared_init.pt"
            inits[width, seed] = init

    script = ROOT / "slurm/16_dn_sweep_a100.sbatch"
    assert {
        "#SBATCH --job-name=ww-dn-sweep", "#SBATCH --partition=gpu", "#SBATCH --gres=gpu:a100:1",
        "#SBATCH --cpus-per-task=4", "#SBATCH --time=23:00:00",
    } <= set(script.read_text(encoding="utf-8").splitlines())
    env = {"HOME": str(tmp_path), "PATH": f"{venv}{os.pathsep}/usr/bin:/bin"}
    result = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    calls_path = project / "calls.jsonl"
    calls = [json.loads(line) for line in calls_path.read_text().splitlines()]
    assert calls[:3] == [
        ["git", None, ["fetch", "origin", "main"]],
        ["git", None, ["checkout", "-f", "-B", "main", "origin/main"]],
        ["nvidia-smi", None, ["--query-gpu=name,memory.total", "--format=csv"]],
    ]
    assert {gpu for command, gpu, _ in calls if command == "python"} == {"0"}
    boundaries = [f"=== d{width} / {budget}M tokens ===" for width, budget, *_ in PLAN]
    assert [line for line in result.stdout.splitlines() if line.startswith("=== d")] == boundaries
    estimates = [line for line in result.stdout.splitlines() if line.startswith("Estimated remaining")]
    assert len(estimates) == len(PLAN)
    assert "772-1029 min" in estimates[0] and "317-423 min" in estimates[-1]

    data = {tier: str(project / f"data/prepared_fineweb_{tokens}m")
            for tier, tokens in (("short", 100), ("long", 500))}
    training = [args for command, _, args in calls if command == "python" and args[0] == "scripts/run_single.py"]
    by_run = {value(args, "--out-dir"): args for args in training}
    audits_expected = {}
    selections_expected = ["cell\tarm\tlr"]
    selector_calls_expected = []
    run_order = []
    audit_entries = {}
    for width, budget, warmup, step, serial, parallel in PLAN:
        cell = f"d{width}_{budget}m"
        tier = "short" if budget <= 100 else "long"
        group = f"d{width}_{tier}" if width != 768 else "d768"
        audit_json = f"{OUT}/full_val_{group}.json"
        audit_data, checkpoints = audits_expected.setdefault(audit_json, (data[tier], set()))
        assert audit_data == data[tier]
        for arm, (grid, winner) in zip(ARMS, (serial, parallel), strict=True):
            selections_expected.append(f"{cell}\t{arm}\t{winner}")
            for candidates in (grid[:2], grid) if len(grid) == 3 else (grid,):
                manifests = [f"{run_path(cell, arm, lr)}/run_manifest.json" for lr in candidates]
                selector_calls_expected.append(["scripts/select_cell.py", "--lrs", *candidates,
                                                "--seeds", "42", "--manifests", *manifests])
            runs = [(lr, 42) for lr in grid] + [(winner, 123)]
            for lr, seed in runs:
                run = run_path(cell, arm, lr, seed)
                run_order.append(run)
                args = by_run[run]
                assert value(args, "--data-dir") == data[tier]
                assert value(args, "--init-weights") == inits[width, seed]
                cfg = read_json(project / value(args, "--cfg"))
                assert value(cfg, "--base") == f"configs/e1_{arm}_a100.json"
                assert value(cfg, "--d-model") == str(width)
                assert value(cfg, "--n-heads") == str(width // 64)
                assert value(cfg, "--d-ff") == str(width * 11 // 4)
                assert value(cfg, "--lr") == lr
                assert value(cfg, "--seed") == str(seed)
                assert value(cfg, "--warmup") == str(warmup)
                assert value(cfg, "--target-tokens") == str(budget * 1_000_000)
                assert "--final-only-checkpoint" in cfg
                label = run.removeprefix(f"{OUT}/").replace("/", "_")
                checkpoint = f"{label}={run}/checkpoints/step_{step:06d}.pt"
                checkpoints.add(checkpoint)
                audit_entries[run] = (audit_json, checkpoint)
    assert [value(args, "--out-dir") for args in training] == run_order
    selector_calls = [args for command, _, args in calls if command == "python" and args[0] == "scripts/select_cell.py"]
    assert selector_calls == selector_calls_expected
    init_calls = [args for command, _, args in calls if command == "python" and args[0] == "scripts/make_shared_init.py"]
    assert [(value(args, "--out"), value(args, "--seed")) for args in init_calls] == [
        (inits[width, seed], str(seed)) for width in (256, 768) for seed in (42, 123)
    ]
    for args, (width, seed) in zip(init_calls, [(256, 42), (256, 123), (768, 42), (768, 123)], strict=True):
        cfg = read_json(project / value(args, "--cfg"))
        assert value(cfg, "--base") == "configs/e1_serial_a100.json"
        assert value(cfg, "--seed") == str(seed)
        assert value(cfg, "--d-model") == str(width)
        assert value(cfg, "--n-heads") == str(width // 64)
        assert value(cfg, "--d-ff") == str(width * 11 // 4)

    archive = tmp_path / "phase4_dn_results.tar.gz"
    status_path = project / OUT / "run_status.txt"
    selections_path = project / OUT / "selections.tsv"

    def assert_audit_and_archive(all_calls):
        audits = {value(args, "--out-json"): args for command, _, args in all_calls
                  if command == "python" and args[0] == "scripts/eval_full_val.py"}
        assert set(audits) == set(audits_expected)
        for audit_json, (data_dir, checkpoints) in audits_expected.items():
            args = audits[audit_json]
            assert value(args, "--data-dir") == data_dir
            assert value(args, "--batch-size") == "32"
            assert value(args, "--prefix-tokens") == "262144"
            assert sorted(args[args.index("--checkpoints") + 1:]) == sorted(checkpoints)
        assert all_calls[-1] == ["tar", None, ["--exclude=*.pt", "-czf", str(archive), OUT]]
        with tarfile.open(archive) as bundle:
            assert all(not name.endswith(".pt") for name in bundle.getnames())
            assert set(audits_expected) | {f"{OUT}/run_status.txt", f"{OUT}/selections.tsv"} <= set(bundle.getnames())
            for path in (status_path, selections_path):
                member = bundle.extractfile(str(path.relative_to(project)))
                assert member is not None and member.read() == path.read_bytes()

    assert_audit_and_archive(calls)
    assert status_path.read_text().splitlines() == [f"ok\t{run.removeprefix(f'{OUT}/')}" for run in run_order]
    assert selections_path.read_text().splitlines() == selections_expected

    # Fail an initial candidate and an extension, and recover a later independent run.
    failed = run_path("d256_25m", "parallel", "9.6e-3")
    failed_extension = run_path("d256_50m", "parallel", "1.92e-2")
    independent = run_path("d768_300m", "parallel", "1.2e-3", 123)
    for run in (failed, failed_extension, independent):
        (project / run / "run_manifest.json").unlink()
        (project / run / "metrics.jsonl").write_text("partial metrics\n", encoding="utf-8")
    (project / "fail_runs.json").write_text(json.dumps([failed, failed_extension]), encoding="utf-8")
    calls_path.unlink()
    result = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "d256_50m parallel extension selection failed. Keeping 9.6e-3." in result.stderr
    rerun_calls = [json.loads(line) for line in calls_path.read_text().splitlines()]
    reruns = [value(args, "--out-dir") for command, _, args in rerun_calls
              if command == "python" and args[0] == "scripts/run_single.py"]
    assert reruns == [failed, failed_extension, independent]
    status = status_path.read_text().splitlines()
    assert "skipped\td256_25m/parallel_seed123 (selection failed)" in status
    assert "skipped\td256_50m/lr9.6e-3_seed123/parallel" in status
    for run in (failed, failed_extension):
        assert f"failed\t{run.removeprefix(f'{OUT}/')}" in status
        audit_json, checkpoint = audit_entries[run]
        audits_expected[audit_json][1].remove(checkpoint)
    assert f"ok\t{independent.removeprefix(f'{OUT}/')}" in status
    assert len(list((project / OUT / "logs").glob("*.incomplete.*.jsonl"))) == 3
    assert selections_path.read_text().splitlines() == [
        row for row in selections_expected if row != "d256_25m\tparallel\t4.8e-3"
    ]
    assert_audit_and_archive(rerun_calls)
