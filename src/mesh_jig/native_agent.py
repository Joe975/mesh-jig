"""Launch and continue a Mesh Jig task in a coding agent's native conversation."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import uuid

from . import agent, run_checkpoint


DRIVERS = ("codex", "claude", "agy")
ENDINGS = {"codex": "turn.completed", "claude": "result", "agy": "result"}


def session_id(driver: str, row: dict) -> str | None:
    if driver == "codex":
        value = row.get("thread_id") if row.get("type") == "thread.started" else None
    elif driver == "claude":
        value = row.get("session_id")
    else:
        result = row.get("result")
        value = row.get("conversation_id") or (result.get("conversation_id") if isinstance(result, dict) else None)
    try:
        return str(uuid.UUID(value)) if isinstance(value, str) else None
    except ValueError:
        return None


def command(executable: str, driver: str, model: str, effort: str | None, session: str | None) -> list[str]:
    if driver == "codex":
        args = [executable, "--sandbox", "workspace-write", "exec"]
        if session:
            args.append("resume")
        args += ["--skip-git-repo-check", "--model", model, "--json"]
        if effort:
            args += ["-c", f"model_reasoning_effort={json.dumps(effort)}"]
        return args + ([session] if session else []) + ["-"]
    if driver == "claude":
        args = [executable, "-p", "--model", model, "--permission-mode", "acceptEdits",
                "--output-format", "stream-json", "--verbose"]
        if effort:
            args += ["--effort", effort]
        return args + (["--resume", session] if session else [])
    args = [executable, "--sandbox", "--mode", "accept-edits", "--disable-slash-commands", "--model", model,
            "--input-format", "stream-json", "--output-format", "stream-json"]
    if effort:
        args += ["--effort", effort]
    return args + (["--conversation", session] if session else [])


def native_env(driver: str) -> dict:
    env = dict(os.environ)
    if driver == "claude":
        for key in tuple(env):
            if key.startswith("CLAUDE") or key == "ANTHROPIC_API_KEY":
                env.pop(key)
    elif driver == "codex":
        for key in ("OPENAI_API_KEY", "CODEX_THREAD_ID", "CODEX_INTERNAL_ORIGINATOR_OVERRIDE"):
            env.pop(key, None)
    else:
        for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            env.pop(key, None)
    return env


def events(path: Path):
    try:
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict):
                    yield row
    except FileNotFoundError:
        return


def worker_alive(pid: int) -> bool:
    if type(pid) is not int or pid < 1:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True
    import ctypes
    from ctypes import wintypes

    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    api.OpenProcess.restype = wintypes.HANDLE
    api.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    api.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = api.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
    if not handle:
        return ctypes.get_last_error() != 87  # ERROR_INVALID_PARAMETER: no such process
    try:
        return api.WaitForSingleObject(handle, 0) != 0  # WAIT_OBJECT_0: process has exited
    finally:
        api.CloseHandle(handle)


def drive(out: Path, config: dict, *, resume: bool) -> int:
    root = Path(config["project"])
    driver = config["driver"]
    directory = out / run_checkpoint.PRIVATE
    previous = sorted(directory.glob("native-*.jsonl"))
    session = None
    if resume:
        process_file = directory / "native-child.json"
        if process_file.is_file() and worker_alive(json.loads(process_file.read_text(encoding="utf-8"))["pid"]):
            raise ValueError("the previous native agent process is still running")
        for log in previous:
            for row in events(log):
                session = session_id(driver, row) or session
        if session is None:
            raise ValueError(f"the {driver} run stopped before it recorded a resumable session ID")
    executable = shutil.which(driver)
    if executable is None:
        raise ValueError(f"{driver} is not on PATH")
    prompt = (directory / "task.txt").read_text(encoding="utf-8")
    if resume:
        prompt = ("Continue the original Mesh Jig task below in the existing project. Read the saved work, "
                  "check the status of the last incomplete step and continue from there. Preserve completed attempts.\n\n"
                  + prompt)
    if driver == "agy":
        prompt = json.dumps({"event": "user", "message": {"content": prompt}}) + "\n"
    index = len(previous) + 1
    log = directory / f"native-{index:04d}.jsonl"
    args = command(executable, driver, config["model"], config["effort"], session)
    run_checkpoint.write_json(directory / "native.json", config)
    print(f"{driver} {config['model']} -> {out}", flush=True)
    with log.open("xb") as stdout, log.with_suffix(".stderr").open("xb") as stderr:
        proc = subprocess.Popen(args, cwd=root, env=native_env(driver), stdin=subprocess.PIPE, stdout=stdout,
                                stderr=stderr, text=True, encoding="utf-8")
        try:
            run_checkpoint.write_json(directory / "native-child.json", {"pid": proc.pid})
            proc.communicate(prompt)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            (directory / "native-child.json").unlink(missing_ok=True)
    ending = None
    for row in events(log):
        if row.get("type", row.get("event")) == ENDINGS[driver]:
            ending = row
    failed = ending is None or ending.get("is_error") is True
    if driver == "agy" and ending and isinstance(ending.get("result"), dict):
        failed = failed or bool(ending["result"].get("error"))
    outcome = {"driver": driver, "model": config["model"], "segment": index, "exit_code": proc.returncode,
               "turn_completed": proc.returncode == 0 and not failed}
    run_checkpoint.write_json(directory / "native-status.json", outcome)
    return proc.returncode or int(failed)


def start(root: Path, task: Path, driver: str, model: str, effort: str | None) -> int:
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f"project directory does not exist: {root}")
    with run_checkpoint.lock(root / run_checkpoint.PRIVATE):
        out = root / agent.RUNS_DIR / f"{driver}_{uuid.uuid4().hex[:12]}"
        run_checkpoint.write_bytes(out / run_checkpoint.PRIVATE / "task.txt", task.read_bytes())
        return drive(out, {"project": str(root), "driver": driver, "model": model, "effort": effort}, resume=False)


def continue_run(out: Path, model: str | None, effort: str | None) -> int:
    config = json.loads((out / run_checkpoint.PRIVATE / "native.json").read_text(encoding="utf-8"))
    root = Path(config["project"]).resolve()
    if out.parent != (root / agent.RUNS_DIR).resolve():
        raise ValueError("resume requires the original native run in its project's agent directory")
    with run_checkpoint.lock(root / run_checkpoint.PRIVATE):
        config.update(model=model or config["model"], effort=effort or config["effort"])
        return drive(out, config, resume=True)
