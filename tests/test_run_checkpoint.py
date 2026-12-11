import os
from pathlib import Path
import subprocess
import sys

from mesh_jig import run_checkpoint


def test_checkpoint_and_lock_survive_an_unclean_process_exit(tmp_path):
    src = Path(run_checkpoint.__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(src)}
    command = """
import os
from pathlib import Path
import sys
from mesh_jig import run_checkpoint as runs

root = Path(sys.argv[1])
with runs.lock(root / runs.PRIVATE):
    saved = runs.Checkpoint(root / 'run', 'numeric', root, resume=False, settings={})
    saved.save(messages=[{'role': 'user', 'content': 'data:image/png;base64,AA=='}], turn=3)
    saved.begin(receipt={'cost': 0.01})
    os._exit(23)
"""
    result = subprocess.run([sys.executable, "-c", command, str(tmp_path)], env=env, capture_output=True)
    assert result.returncode == 23, result.stderr
    with run_checkpoint.lock(tmp_path / run_checkpoint.PRIVATE):
        saved = run_checkpoint.Checkpoint(tmp_path / "run", "numeric", tmp_path, resume=True, settings={})
    assert saved.state["turn"] == 3
    assert saved.state["messages"][0]["content"] == "data:image/png;base64,AA=="
    assert saved.interrupted and saved.receipt == {"cost": 0.01}
