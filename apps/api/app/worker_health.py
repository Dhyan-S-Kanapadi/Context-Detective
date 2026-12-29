"""Private Linux worker queue/lease readiness, without a new HTTP route."""
import json
import logging
import os
from pathlib import Path
import stat
import sys
import tempfile
import threading
import time

STATUS_ENV = "CONTEXT_DETECTIVE_WORKER_STATUS_FILE"
MAX_STATUS_BYTES = 1024
HEALTHY_AGE = {"idle": 90, "working": 45}
STATES = frozenset({"starting", "idle", "working", "degraded", "draining", "stopped", "failed"})


def boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def process_identity(pid):
    """Return Linux process start ticks; reject exited/paused processes."""
    if type(pid) is not int or not 1 <= pid <= 2**31-1:
        raise ValueError("invalid worker PID")
    raw = Path(f"/proc/{pid}/stat").read_text()
    # comm can contain spaces or parentheses: fields after its final ')'
    # begin with state (field 3), starttime is field 22.
    fields = raw.rsplit(")", 1)[1].split()
    if fields[0] in {"Z", "X", "x", "T", "t"}:
        raise ValueError("worker is not runnable")
    return int(fields[19])


def configured_path(env):
    raw = env.get(STATUS_ENV)
    if raw is None:
        return None
    path = Path(raw)
    if not raw.strip() or not path.is_absolute() or path.name in {"", ".", ".."}:
        raise ValueError("worker status requires an absolute file path")
    return path


class WorkerStatus:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        parent = self.path.parent.lstat()
        if (not stat.S_ISDIR(parent.st_mode) or parent.st_uid != os.geteuid()
                or parent.st_mode & 0o022):
            raise ValueError("worker status directory must be private to its owner")
        self.identity = {"pid": os.getpid(), "start_ticks": process_identity(os.getpid()),
                         "boot_id": boot_id()}
        self.lock = threading.Lock()

    def publish(self, state):
        if state not in STATES:
            raise ValueError("unknown worker state")
        with self.lock:
            payload = {"version": 1, **self.identity, "state": state,
                       "monotonic_ns": time.monotonic_ns()}
            data = json.dumps(payload, separators=(",", ":")).encode()
            if len(data) > MAX_STATUS_BYTES:
                raise ValueError("worker status exceeds byte limit")
            tmp = None
            try:
                # Never truncate the current snapshot; readers see an old
                # complete file or a new complete file. Temp files are 0600.
                with tempfile.NamedTemporaryFile(dir=self.path.parent, prefix=".status-",
                                                 delete=False) as stream:
                    tmp = Path(stream.name)
                    stream.write(data)
                os.replace(tmp, self.path)
            finally:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)

    def record(self, state):
        """Observability failure must not abandon an in-flight job."""
        try:
            self.publish(state)
        except (OSError, ValueError):
            logging.warning("Worker status publication failed")
            # A previous snapshot might otherwise remain healthy until
            # its freshness budget expires. Best effort fail closed.
            try:
                self.path.unlink(missing_ok=True)
            except OSError:
                pass


def read_status(path):
    # Non-blocking open prevents a malformed FIFO from hanging the probe.
    # The configured location is trusted and must not be a shared volume.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_STATUS_BYTES:
            raise ValueError("invalid worker status file")
        data = stream.read(MAX_STATUS_BYTES + 1)
    if len(data) > MAX_STATUS_BYTES:
        raise ValueError("worker status exceeds byte limit")
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate worker status field")
            result[key] = value
        return result
    payload = json.loads(data, object_pairs_hook=unique_pairs)
    expected = {"version", "pid", "start_ticks", "boot_id", "state", "monotonic_ns"}
    if (not isinstance(payload, dict) or payload.keys() != expected
            or type(payload["version"]) is not int or payload["version"] != 1
            or type(payload["start_ticks"]) is not int or payload["start_ticks"] < 0
            or type(payload["monotonic_ns"]) is not int or payload["monotonic_ns"] < 0
            or not isinstance(payload["state"], str) or payload["state"] not in STATES
            or not isinstance(payload["boot_id"], str)):
        raise ValueError("invalid worker status schema")
    return payload


def is_ready(path):
    """Fail closed on malformed, stale, dead, paused or wrong-boot records."""
    try:
        status = read_status(path)
        budget = HEALTHY_AGE.get(status["state"])
        if budget is None:
            return False
        age = time.monotonic_ns() - status["monotonic_ns"]
        return (0 <= age <= budget * 10**9
                and status["boot_id"] == boot_id()
                and status["start_ticks"] == process_identity(status["pid"]))
    except (OSError, ValueError, IndexError, TypeError, OverflowError):
        return False


def main():
    # This probe does not contact the database, expose claims, or print
    # process or filesystem details. It checks recent successful queue/lease
    # work observed by the worker itself, rather than unrelated connectivity.
    try:
        path = configured_path(os.environ)
        ready = path is not None and sys.platform == "linux" and is_ready(path)
    except (OSError, ValueError):
        ready = False
    print("worker ready" if ready else "worker not ready")
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
