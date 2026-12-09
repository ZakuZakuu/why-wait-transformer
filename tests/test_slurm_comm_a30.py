import json
import os
import subprocess
import sys

from test_formal_runners import ROOT

MOCK = """
import json, os, sys
from pathlib import Path
command, *args = sys.argv[1:]
with open('calls.jsonl', 'a') as log:
    log.write(json.dumps([command, os.environ.get('CUDA_VISIBLE_DEVICES'), args]) + '\\n')
if command == 'python' and Path(args[0]).name == 'run_e3.py':
    out = Path(args[args.index('--out-dir') + 1]); out.mkdir(parents=True, exist_ok=True)
    (out / 'e3_fusion_bench.json').write_text('{}')
if command == 'torchrun':
    out = Path(args[args.index('--out-json') + 1]); out.write_text('{}')
"""


def test_comm_bench_a30_plan(tmp_path):
    project = tmp_path / "why-wait-transformer"
    venv = project / ".venv/bin"
    venv.mkdir(parents=True)
    mock = project / "mock.py"
    mock.write_text(MOCK, encoding="utf-8")
    (venv / "activate").write_text(
        f'''mock() {{ "{sys.executable}" "{mock}" "$@"; }}
python() {{ mock python "$@"; }}
torchrun() {{ mock torchrun "$@"; }}
nvidia-smi() {{ mock nvidia-smi "$@"; }}
git() {{ echo abc1234; }}
''', encoding="utf-8")
    script = ROOT / "slurm/15_comm_bench_a30.sbatch"
    text = script.read_text(encoding="utf-8")
    assert "#SBATCH --partition=gpu-a30" in text and "#SBATCH --gres=gpu:2" in text
    assert "checkout" not in text.split("set -euo pipefail", 1)[1]  # must not touch a running Slurm 14 tree
    env = {"HOME": str(tmp_path), "PATH": "/usr/bin:/bin", "CUDA_VISIBLE_DEVICES": "2,3"}
    result = subprocess.run(["bash", str(script)], env=env, cwd=project, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    calls = [json.loads(line) for line in (project / "calls.jsonl").read_text().splitlines()]
    e3 = [(gpu, args) for cmd, gpu, args in calls if cmd == "python"]
    assert [gpu for gpu, _ in e3] == ["2", "2"]
    assert all(args[args.index("--fusion-variants") + 1:][:2] == ["serial", "parallel"] for _, args in e3)
    assert ["--use-sdpa" in args for _, args in e3] == [False, True]
    comm = [(gpu, args) for cmd, gpu, args in calls if cmd == "torchrun"]
    assert len(comm) == 2 and all(gpu == "2,3" and "--nproc_per_node" in args for gpu, args in comm)
    assert (tmp_path / "phase3_a30_comm_results.tar.gz").is_file()
