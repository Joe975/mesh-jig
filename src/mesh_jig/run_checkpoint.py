"""Private run state used to continue a stopped agent from a committed step."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time


PRIVATE = ".mesh-jig-resume"
PAUSED = "paused at the last completed step"
INTERRUPTED = (
    "The runner stopped during the previous step. The conversation below is the last committed one. "
    "Inspect the current attempt and its outputs before editing or building. The interrupted step may "
    "already have written files. Preserve completed attempts and continue the same task."
)


def filesystem_path(path: Path) -> Path:
    path = path.absolute()
    if os.name == "nt" and not str(path).startswith("\\\\?\\"):
        if str(path).startswith("\\\\"):
            return Path("\\\\?\\UNC\\" + str(path)[2:])
        return Path("\\\\?\\" + str(path))
    return path


def write_bytes(path: Path, data: bytes) -> None:
    path = filesystem_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        for attempt in range(6):
            try:
                temp.replace(path)
                return
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(.05 * (attempt + 1))
    finally:
        temp.unlink(missing_ok=True)


def write_json(path: Path, data: dict) -> None:
    write_bytes(path, json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def input_hashes(paths) -> dict:
    result = {}
    for index, path in enumerate(paths):
        path = filesystem_path(Path(path))
        if path.is_file():
            with path.open("rb") as stream:
                result[f"{index}:{path.name}"] = hashlib.file_digest(stream, "sha256").hexdigest()
        else:
            result[f"{index}:{path.name}"] = None
    return result


def modelling_inputs(project) -> dict:
    return input_hashes([project.root / "jig.json", project.root / (project.data.get("brief") or "brief.md"),
                         *project.references.values()])


def exists(out: Path) -> bool:
    return filesystem_path(out / PRIVATE / "state.json").is_file()


def pause_file(out: Path) -> Path:
    return filesystem_path(out / PRIVATE / "pause")


def completed_attempts(root: Path, report_name: str, complete) -> set[str]:
    names = set()
    for path in filesystem_path(root / "attempts").glob(f"*/{report_name}"):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(record, dict) and complete(path.parent, record):
            names.add(path.parent.name)
    return names


@contextmanager
def lock(directory: Path):
    """One writer per project, with a kernel lock released when the process exits."""
    directory = filesystem_path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "writer.lock").open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError(f"another agent owns the project lock at {directory}") from error
        yield


class Checkpoint:
    def __init__(self, out: Path | None, workflow: str, root: Path, *, resume: bool, settings: dict,
                 restart: bool = False):
        self.directory = filesystem_path(Path(out) / PRIVATE) if out is not None else None
        self.identity = {"version": 1, "workflow": workflow, "project": str(root.resolve()), "settings": settings}
        self.step = 0
        self.interrupted = False
        self.receipt = None
        self.state = None
        if self.directory is None:
            if resume:
                raise ValueError("resuming requires a run directory")
            return
        path = self.directory / "state.json"
        if resume:
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
                if saved["identity"] != self.identity:
                    raise ValueError("checkpoint belongs to a different project, workflow or set of run options")
                self.step = saved["step"]
                self.state = self._unpack(saved["state"])
                marker = self.directory / "inflight.json"
                if marker.exists():
                    active = json.loads(marker.read_text(encoding="utf-8"))
                    self.interrupted = active["step"] == self.step
                    if self.interrupted:
                        self.receipt = active.get("receipt")
            except (OSError, KeyError, TypeError) as error:
                raise ValueError(f"cannot read the resume checkpoint at {path}: {error}") from error
        elif path.exists():
            if not restart:
                raise ValueError(f"run already exists at {out}; use resume to continue it")
            # The lower-level loops historically permit a fresh run in the same audit directory.
            # Keep step numbers increasing so the old run's in-flight marker cannot match the new one.
            self.step = json.loads(path.read_text(encoding="utf-8"))["step"]
            (self.directory / "pause").unlink(missing_ok=True)

    def _pack(self, value):
        if isinstance(value, dict):
            return {key: self._pack(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._pack(item) for item in value]
        if isinstance(value, str) and value.startswith("data:image/"):
            data = value.encode("utf-8")
            key = hashlib.sha256(data).hexdigest()
            blob = self.directory / "images" / key
            if not blob.exists():
                write_bytes(blob, data)
            return {"$mesh_jig_image": key}
        return value

    def _unpack(self, value):
        if isinstance(value, dict):
            if value.keys() == {"$mesh_jig_image"}:
                key = value["$mesh_jig_image"]
                if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{64}", key):
                    raise ValueError("invalid image reference in checkpoint")
                return (self.directory / "images" / key).read_text(encoding="utf-8")
            return {key: self._unpack(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._unpack(item) for item in value]
        return value

    def begin(self, receipt=None) -> None:
        if self.directory is not None:
            write_json(self.directory / "inflight.json", {"step": self.step, "receipt": receipt})

    def pausing(self) -> bool:
        return self.directory is not None and (self.directory / "pause").is_file()

    def save(self, **state) -> None:
        if self.directory is not None:
            self.step += 1
            write_json(self.directory / "state.json", {"identity": self.identity, "step": self.step,
                                                       "state": self._pack(state)})


def restore_messages(messages: list[dict], *, switched: bool, interrupted: bool) -> list[dict]:
    if switched:
        messages = [{key: value for key, value in message.items() if key != "reasoning_details"}
                    for message in messages]
    if interrupted:
        messages = [*messages, {"role": "user", "content": INTERRUPTED}]
    return messages
