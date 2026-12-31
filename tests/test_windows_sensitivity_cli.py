"""Check the small evaluation batches required by the Windows manual."""
import subprocess
import sys

from scripts.run_sensitivity import commands


def test_evaluation_batch_forwarded_without_changing_training():
    rows = [{"run_dir": "runs/example", "config": "configs/example.yaml",
             "config_id": "n064_r40", "pretrain_seed": 42, "confirm_80k": True}]
    for stage in ("eval30", "eval80"):
        cmd = list(commands(rows, stage, "protocol", "eval", 16))[0][1]
        assert cmd[cmd.index("--batch-size") + 1] == "16"
    for stage in ("scan", "confirm"):
        assert list(commands(rows, stage, "protocol", "eval", 16)) == list(
            commands(rows, stage, "protocol", "eval", 256))


def test_invalid_evaluation_batches_rejected():
    for script, args in [
        ("scripts/run_sensitivity.py", ["--stage", "eval30", "--eval-batch-size", "0"]),
        ("scripts/eval_retrieval.py", ["--ckpt", "unused", "--data", "unused", "--batch-size", "0"]),
    ]:
        result = subprocess.run([sys.executable, script, *args], capture_output=True, text=True)
        assert result.returncode == 2
        assert "must be positive" in result.stderr
