import json
import uuid

import pytest

from mesh_jig import cli, native_agent, run_checkpoint


@pytest.mark.parametrize(("driver", "resume_flag"), [
    ("codex", "resume"), ("claude", "--resume"), ("agy", "--conversation"),
])
def test_native_resume_uses_original_session_task_and_directory(tmp_path, monkeypatch, driver, resume_flag):
    task = tmp_path / "TASK.md"
    task.write_text("Fix the tail and preserve a01.", encoding="utf-8")
    session = str(uuid.uuid4())
    invocations = []
    first_event = {
        "codex": {"type": "thread.started", "thread_id": session},
        "claude": {"type": "system", "subtype": "init", "session_id": session},
        "agy": {"event": "result", "result": {"conversation_id": session}},
    }[driver]

    class Worker:
        pid = 1
        returncode = None

        def __init__(self, args, **options):
            self.args, self.options = args, options

        def communicate(self, text):
            invocations.append((self.args, self.options["cwd"], text))
            stdout = self.options["stdout"]
            stdout.write((json.dumps(first_event) + "\n").encode("utf-8"))
            if len(invocations) > 1:
                stdout.write((json.dumps({"type": native_agent.ENDINGS[driver]}) + "\n").encode("utf-8"))
            self.returncode = 1 if len(invocations) == 1 else 0

        def poll(self):
            return self.returncode

    monkeypatch.setattr(native_agent.shutil, "which", lambda name: name)
    monkeypatch.setattr(native_agent.subprocess, "Popen", Worker)
    assert cli.main(["native-agent", str(tmp_path), "--task", str(task),
                     "--driver", driver, "--model", "first"]) == 1
    out = next((tmp_path / "agent").iterdir())
    task.write_text("unrelated changed file")
    assert cli.main(["resume", str(out), "--model", "second"]) == 0
    argv, cwd, text = invocations[-1]
    assert cwd == tmp_path
    if driver == "codex":
        assert argv[argv.index("exec") + 1] == "resume" and argv[-2] == session
    else:
        assert argv[argv.index(resume_flag) + 1] == session
    assert argv[argv.index("--model") + 1] == "second"
    assert "Fix the tail and preserve a01." in text and "unrelated changed file" not in text
    assert len(list((out / run_checkpoint.PRIVATE).glob("native-*.jsonl"))) == 2
