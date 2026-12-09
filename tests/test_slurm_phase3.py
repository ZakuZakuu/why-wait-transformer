import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

from test_formal_runners import ROOT, read_json


MOCK = """
import json
import os
import sys
from pathlib import Path

command, *args = sys.argv[1:]
line = json.dumps([command, os.environ.get('CUDA_VISIBLE_DEVICES'), args]) + '\\n'
with open('calls.jsonl', 'a', encoding='utf-8') as log:
    log.write(line)

def option(name):
    return args[args.index(name) + 1]

if command != 'python':
    sys.exit(0)
script = Path(args[0]).name
if script == 'make_config.py':
    output = Path(option('--out'))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(args))
elif script == 'make_shared_init.py':
    output = Path(option('--out'))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.touch()
elif script == 'run_single.py':
    output = Path(option('--out-dir'))
    if Path('fail_run').exists() and output.as_posix() == Path('fail_run').read_text():
        sys.exit(1)
    config = json.loads(Path(option('--cfg')).read_text())
    budget = config[config.index('--target-tokens') + 1]
    final = 'step_003052.pt' if budget == '100000000' else 'step_015259.pt'
    (output / 'checkpoints').mkdir(parents=True, exist_ok=True)
    (output / 'checkpoints' / final).touch()
    (output / 'run_manifest.json').write_text('{}')
elif script == 'select_cell.py':
    manifests = [Path(x) for x in args[args.index('--manifests') + 1:]]
    if not all(path.is_file() for path in manifests):
        sys.exit(1)
    first = manifests[0].as_posix()
    if '/hybrid017/' in first:
        print('2.4e-3\\tnone\\t-')
    elif '/width_d256/' in first and '/serial/' in first:
        print('4.8e-3\\thigh\\t9.6e-3' if len(manifests) == 3 else '9.6e-3\\thigh\\t1.92e-2')
    elif '/width_d768/' in first and '/parallel/' in first:
        print('6e-4\\tlow\\t3e-4' if len(manifests) == 3 else '3e-4\\tlow\\t1.5e-4')
    else:
        print('2.4e-3\\tnone\\t-' if '/width_d256/' in first else '1.2e-3\\tnone\\t-')
elif script == 'eval_full_val.py':
    Path(option('--out-json')).write_text('{}')
"""


def value(args, flag):
    return args[args.index(flag) + 1]


def test_final_batch_web_defaults_plan_and_resume(tmp_path):
    project = tmp_path / "why-wait-transformer"
    venv = project / ".venv/bin"
    venv.mkdir(parents=True)
    mock_path = project / "mock.py"
    mock_path.write_text(MOCK, encoding="utf-8")
    git = venv / "git"
    git.write_text(f'#!/bin/sh\n"{sys.executable}" "{mock_path}" git "$@"\n', encoding="utf-8")
    git.chmod(0o755)
    (venv / "activate").write_text(
        f'''mock() {{ "{sys.executable}" "{mock_path}" "$@"; }}
python() {{ mock python "$@"; }}
torchrun() {{ mock torchrun "$@"; }}
nvidia-smi() {{ mock nvidia-smi "$@"; }}
tar() {{ mock tar "$@"; command tar "$@"; }}
''', encoding="utf-8",
    )
    script = ROOT / "slurm/14_final_batch_a100.sbatch"
    assert {"#SBATCH --gres=gpu:a100:2", "#SBATCH --cpus-per-task=8", "#SBATCH --time=20:00:00"} <= set(
        script.read_text(encoding="utf-8").splitlines()
    )
    env = {"HOME": str(tmp_path), "PATH": f"{venv}{os.pathsep}/usr/bin:/bin"}
    result = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    out = "results/phase3"
    status = project / out / "run_status.txt"
    calls_path = project / "calls.jsonl"
    calls = [json.loads(line) for line in calls_path.read_text().splitlines()]
    assert calls[:3] == [
        ["git", None, ["fetch", "origin", "main"]],
        ["git", None, ["checkout", "-f", "-B", "main", "origin/main"]],
        ["nvidia-smi", None, ["--query-gpu=name,memory.total", "--format=csv"]],
    ]
    variants = ["serial", "parallel", "parallel_fused_in", "parallel_fused_inout", "serial_fused",
                "parallel_grouped", "hybrid017", "hybrid017_fused"]
    data_short = str(project / "data/prepared_fineweb_100m")
    data_long = str(project / "data/prepared_fineweb_500m")
    for call, attention in zip(calls[3:5], ("eager", "sdpa"), strict=True):
        command, gpu, args = call
        assert (command, gpu, args[0]) == ("python", "0", "scripts/run_e3.py")
        assert value(args, "--model-cfg") == "configs/e1_serial_a100.json"
        assert value(args, "--data-dir") == data_short
        assert value(args, "--init-weights") == "results/e1_a100_seed42/shared_init.pt"
        assert value(args, "--out-dir") == f"{out}/fusion_v2_{attention}"
        index = args.index("--fusion-variants") + 1
        assert args[index:index + 8] == variants
        assert ("--use-sdpa" in args) == (attention == "sdpa")
    assert calls[5] == ["torchrun", "0,1", [
        "--standalone", "--nproc_per_node", "2", "scripts/comm_bench.py", "--out-json", f"{out}/comm_bench.json",
        "--fusion-json", f"{out}/fusion_v2_eager/e3_fusion_bench.json", f"{out}/fusion_v2_sdpa/e3_fusion_bench.json",
    ]]

    width_recipes = [
        (f"width_d{width}/lr{lr}_seed42/{arm}", width, lr, 42, arm)
        for width, grid in [(256, ("1.2e-3", "2.4e-3", "4.8e-3")), (768, ("6e-4", "1.2e-3", "2.4e-3"))]
        for lr in grid for arm in ("serial", "parallel")
    ]
    width_recipes += [
        (f"width_d{width}/lr{lr}_seed{seed}/{arm}", width, lr, seed, arm)
        for width, lr, seed, arm in [(256, "9.6e-3", 42, "serial"), (768, "3e-4", 42, "parallel"),
                                     (256, "9.6e-3", 123, "serial"), (256, "2.4e-3", 123, "parallel"),
                                     (768, "1.2e-3", 123, "serial"), (768, "3e-4", 123, "parallel")]
    ]
    main_recipes = [(f"e1_500m_parallel_lr1.2e-3_seed{seed}", "1.2e-3", seed, "parallel", True)
                    for seed in (42, 123)]
    main_recipes += [(f"hybrid017/lr{lr}_seed{seed}", lr, seed, "parallel", False)
                     for lr in ("1.2e-3", "2.4e-3") for seed in (42, 123)]
    main_recipes += [(f"hybrid017_500m_lr2.4e-3_seed{seed}", "2.4e-3", seed, "parallel", True)
                     for seed in (42, 123)]
    main_recipes += [(f"{prefix}/{arm}", lr, seed, arm, False)
                     for prefix, seed in [("resinit_seed42", 42), ("resinit_seed123", 123)]
                     for arm, lr in [("serial", "1.2e-3"), ("parallel", "2.4e-3")]]
    # Seed 7 runs at the end of stream 0 (GPU 0) to balance the two streams.
    seed7_recipes = [(f"seed7/{arm}", lr, 7, arm, False)
                     for arm, lr in [("serial", "1.2e-3"), ("parallel", "2.4e-3")]]

    training = [(gpu, args) for command, gpu, args in calls if command == "python" and args[0] == "scripts/run_single.py"]
    assert len(training) == 32
    assert [value(args, "--out-dir") for gpu, args in training if gpu == "1"] == [
        f"{out}/{run}" for run, *_ in main_recipes
    ]
    gpu0_runs = [value(args, "--out-dir") for gpu, args in training if gpu == "0"]
    assert set(gpu0_runs) == {f"{out}/{run}" for run, *_ in width_recipes + seed7_recipes}
    assert gpu0_runs[-2:] == [f"{out}/{run}" for run, *_ in seed7_recipes]
    by_run = {value(args, "--out-dir"): args for _, args in training}
    audits_expected = {group: set() for group in ("width", "500m", "hybrid", "seed7", "resinit")}
    for run, width, lr, seed, arm in width_recipes:
        args = by_run[f"{out}/{run}"]
        assert value(args, "--init-weights") == f"{out}/inits/width_d{width}_seed{seed}/shared_init.pt"
        cfg = read_json(project / value(args, "--cfg"))
        assert (value(cfg, "--d-model"), value(cfg, "--n-heads"), value(cfg, "--d-ff")) == (
            str(width), str(width // 64), str(width * 11 // 4),
        )
        assert value(cfg, "--base") == f"configs/e1_{arm}_a100.json"
        assert (value(cfg, "--lr"), value(cfg, "--seed")) == (lr, str(seed))
        assert value(args, "--data-dir") == data_short
        audits_expected["width"].add(f"{run.replace('/', '_')}={out}/{run}/checkpoints/step_003052.pt")
    for run, lr, seed, arm, long in main_recipes + seed7_recipes:
        args = by_run[f"{out}/{run}"]
        cfg = read_json(project / value(args, "--cfg"))
        assert (value(cfg, "--lr"), value(cfg, "--seed")) == (lr, str(seed))
        assert value(cfg, "--base") == f"configs/e1_{arm}{'_500m' if long else ''}_a100.json"
        assert value(args, "--data-dir") == (data_long if long else data_short)
        if run.startswith("seed7/"):
            group, init = "seed7", f"{out}/inits/seed7/shared_init.pt"
        elif run.startswith("resinit_"):
            group, init = "resinit", f"{out}/inits/resinit_seed{seed}/shared_init.pt"
            assert value(cfg, "--init-scheme") == "residual_scaled"
        else:
            group = "hybrid" if run.startswith("hybrid017") else "500m"
            init = f"results/e1_a100_seed{seed}/shared_init.pt"
            if group == "hybrid":
                start = cfg.index("--serial-layers") + 1
                assert cfg[start:start + 3] == ["0", "1", "7"]
        assert value(args, "--init-weights") == init
        step = "015259" if long else "003052"
        audits_expected[group].add(f"{run.replace('/', '_')}={out}/{run}/checkpoints/step_{step}.pt")
    for _, args in training:
        cfg = read_json(project / value(args, "--cfg"))
        assert "--final-only-checkpoint" in cfg and value(cfg, "--warmup") == "300"
        assert value(cfg, "--target-tokens") == ("500000000" if value(args, "--data-dir") == data_long else "100000000")

    selections = [args for command, _, args in calls if command == "python" and args[0] == "scripts/select_cell.py"]
    assert sorted(len(args[args.index("--manifests") + 1:]) for args in selections) == [3] * 4 + [4] * 3
    paired = next(args for args in selections if "123" in args)
    assert paired[paired.index("--seeds") + 1:paired.index("--manifests")] == ["42", "123"]
    inits = [(gpu, args) for command, gpu, args in calls
             if command == "python" and args[0] == "scripts/make_shared_init.py"]
    assert {(gpu, value(args, "--out"), value(args, "--seed")) for gpu, args in inits} == {
        *(('0', f'{out}/inits/width_d{width}_seed{seed}/shared_init.pt', str(seed))
          for width in (256, 768) for seed in (42, 123)),
        ("0", f"{out}/inits/seed7/shared_init.pt", "7"),
        *(("1", f"{out}/inits/resinit_seed{seed}/shared_init.pt", str(seed)) for seed in (42, 123)),
    }
    for _, args in inits:
        cfg = read_json(project / value(args, "--cfg"))
        assert value(cfg, "--base") == "configs/e1_serial_a100.json"

    audits = {value(args, "--out-json"): (gpu, args) for command, gpu, args in calls
              if command == "python" and args[0] == "scripts/eval_full_val.py"}
    assert set(audits) == {f"{out}/full_val_{group}.json" for group in audits_expected}
    audit_gpu = {"width": "0", "seed7": "0", "500m": "1", "hybrid": "1", "resinit": "1"}
    for group, checkpoints in audits_expected.items():
        gpu, args = audits[f"{out}/full_val_{group}.json"]
        assert gpu == audit_gpu[group]
        assert set(args[args.index("--checkpoints") + 1:]) == checkpoints
        assert value(args, "--batch-size") == "32" and value(args, "--prefix-tokens") == "262144"
        assert value(args, "--data-dir") == (data_long if group == "500m" else data_short)
    archive = tmp_path / "phase3_final_results.tar.gz"
    assert calls[-1] == ["tar", None, ["--exclude=*.pt", "-czf", str(archive), out]]
    with tarfile.open(archive) as bundle:
        assert f"{out}/run_status.txt" in bundle.getnames()
        assert all(not name.endswith(".pt") for name in bundle.getnames())
    assert status.read_text().startswith("stream0 exit=0\nstream1 exit=0\n")
    assert status.read_text().count("\nok\t") == 32

    # Rerun with one cell failing and one independent incomplete run to finish.
    failed = f"{out}/width_d256/lr1.2e-3_seed42/serial"
    independent = f"{out}/seed7/serial"
    for run in (failed, independent):
        (project / run / "run_manifest.json").unlink()
        (project / run / "metrics.jsonl").write_text("partial metrics\n", encoding="utf-8")
    (project / "fail_run").write_text(failed, encoding="utf-8")
    calls_path.unlink()
    result = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 1
    assert "Phase 2: full validation and archive" in result.stdout
    summary = status.read_text()
    assert summary.startswith("stream0 exit=1\nstream1 exit=0\n")
    assert "failed\twidth_d256/lr1.2e-3_seed42/serial" in summary
    assert "skipped\twidth_d256/serial_seed123 (selection failed)" in summary
    assert "ok\tseed7/serial" in summary and "skipped\tseed7/parallel" in summary
    assert len(list((project / out / "logs").glob("*.incomplete.*.jsonl"))) == 2
    second_calls = [json.loads(line) for line in calls_path.read_text().splitlines()]
    assert {value(args, "--out-dir") for cmd, _, args in second_calls
            if cmd == "python" and args[0] == "scripts/run_single.py"} == {failed, independent}
    assert second_calls[-1][0] == "tar"
