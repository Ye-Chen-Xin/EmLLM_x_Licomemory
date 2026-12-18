import fcntl
import hashlib
import json
import os
import platform
import resource
import sys
import time
import uuid
from contextlib import contextmanager
from datetime import timezone, datetime
from pathlib import Path


def encode(x):
    return json.dumps(
        x, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def sha(x):
    return hashlib.sha256(encode(x)).hexdigest()


def filehash(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(4194304), b""):
            h.update(b)
    return h.hexdigest()


def inventory(root, ext=None):
    return {
        str(p.relative_to(root)): filehash(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
        and not {".git", "__pycache__"} & set(p.parts)
        and (not ext or p.suffix in ext)
    }


def now():
    return datetime.now(timezone.utc).isoformat()


def write(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name("." + uuid.uuid4().hex)
    t.write_bytes(encode(x))
    t.replace(p)


def require(b, msg):
    if not b:
        raise ValueError(msg)


def load(p, kind=None):
    p = Path(p)
    if p.is_dir():
        p = p / "manifest.json"
    m = json.loads(p.read_bytes())
    key = m.pop("id")
    require(
        sha(m) == key and m["schema"] == 1 and (not kind or m["kind"] == kind),
        f"invalid {kind} manifest {p}",
    )
    require((p.parent / "_SUCCESS").read_text() == key, "incomplete " + str(p))
    return dict(m, id=key)


@contextmanager
def lock(p):
    p.mkdir(parents=True, exist_ok=True)
    with open(p / ".lock", "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def save(p, kind, data, parents, config, resume=False):
    p = Path(p)
    m = dict(schema=1, kind=kind, data=data, parents=parents, config=config)
    key = sha(m)
    with lock(p):
        if (p / "_SUCCESS").exists():
            require(resume and load(p)["id"] == key, "existing or stale output " + str(p))
        else:
            write(p / "manifest.json", dict(m, id=key))
            (p / "_SUCCESS").write_text(key)
    print(p / "manifest.json", key)
    return key


run = uuid.uuid4().hex
trace = None
stack = []


@contextmanager
def span(operation, **info):
    start = time.perf_counter_ns()
    cpu = time.process_time_ns()
    record = dict(
        run_id=run,
        operation=operation,
        span_id=uuid.uuid4().hex,
        parent_id=stack[-1] if stack else None,
        start_utc=now(),
        status="ok",
        pid=os.getpid(),
        machine=platform.machine(),
        cost=None,
        gpu_ms=None,
        unavailable_reason="unmetered unless supplied",
        **info,
    )
    stack.append(record["span_id"])
    try:
        yield record
    except BaseException as e:
        record.update(status="failed", error_type=type(e).__name__)
        raise
    finally:
        stack.pop()
        record.update(
            end_utc=now(),
            elapsed_ms=(time.perf_counter_ns() - start) / 1e6,
            cpu_ms=(time.process_time_ns() - cpu) / 1e6,
            peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_initialized() and not stack:
            record["process_gpu_peaks"] = [
                dict(
                    device=i,
                    allocated=torch.cuda.max_memory_allocated(i),
                    reserved=torch.cuda.max_memory_reserved(i),
                )
                for i in range(torch.cuda.device_count())
            ]
        if trace:
            with open(trace, "ab") as f:
                f.write(encode(record) + b"\n")
