"""Bounded single-writer CPU queue. All task times are synthetic seconds."""
import math
import os
import re
import select

from .contracts import SCHEMA_VERSION, guard_queue, safe_path, valid_id
from .state import BadCache, Entry, MAX_ATTEMPTS, digest, locked

_DEFAULT = dict(kind="calc", scene="s", input="x", code="v1", model="m",
                config={}, seed=1, deps=[])
_FAULTS = ("before", "during", "after", "fail")


def _label(value):
    if (not isinstance(value, str) or ".." in value
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value)):
        raise ValueError("expected a simple label")


def _plan(jobs, fault):
    """Validate everything before locking or writing. Prefer the first ready job."""
    if not isinstance(jobs, list) or not 1 <= len(jobs) <= 32:
        raise ValueError("expected 1 to 32 demo jobs")
    todo = {}
    for item in jobs:
        if not isinstance(item, dict) or set(item) - _DEFAULT.keys() - {"id"}:
            raise ValueError("invalid task fields")
        task = valid_id(item.get("id"))
        job = {**_DEFAULT, **item}
        if task in todo or job["kind"] != "calc":
            raise ValueError("duplicate ID or invalid kind")
        for field in ("scene", "input", "code", "model"):
            _label(job[field])
        seed, config, deps = job["seed"], job["config"], job["deps"]
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("invalid seed")
        if not isinstance(config, dict) or len(config) > 16:
            raise ValueError("invalid configuration")
        for name, value in config.items():
            valid_id(name)
            if isinstance(value, str):
                _label(value)
            elif type(value) not in (int, float, bool) or abs(value) > 1e12 or not math.isfinite(value):
                raise ValueError("invalid configuration value")
        if not isinstance(deps, list) or len(deps) > 31 or len({valid_id(d) for d in deps}) != len(deps):
            raise ValueError("invalid dependencies")
        todo[task] = job
    for job in todo.values():
        if not set(job["deps"]) <= todo.keys():
            raise ValueError("unknown dependency")
    if fault is not None and (not isinstance(fault, dict) or set(fault) != {"id", "when"}
                              or valid_id(fault["id"]) not in todo or fault["when"] not in _FAULTS):
        raise ValueError("invalid injected fault")
    plan = {}
    while todo:
        ready = next((tid for tid, job in todo.items() if set(job["deps"]) <= plan.keys()), None)
        if ready is None:
            raise ValueError("cyclic dependencies")
        plan[ready] = todo.pop(ready)
    return plan


def _identity(job, keys, results):
    # Dependency order does not affect the computation. Include the key as well
    # as the result so an upstream change invalidates even equal numeric outputs.
    deps = {d: {"key": keys[d], "value": results[d]} for d in job["deps"]}
    return digest({**job, "schema_version": SCHEMA_VERSION, "deps": deps,
                   "input": digest(job["input"])})


def run_demo(root, jobs, fault=None):
    """Use a fresh private folder, or the exact same folder to resume this demo."""
    root = guard_queue(root)
    plan = _plan(jobs, fault)
    status = dict.fromkeys(plan, "queued")
    attempts = dict.fromkeys(plan, 0)
    results, keys, paths = {}, {}, {}
    hits, issues, order, events = [], [], [], []
    report = dict(schema_version=SCHEMA_VERSION, mode="synthetic", status=status,
                  attempts=attempts, hits=hits, issues=issues, results=results, keys=keys,
                  paths=paths, order=order, events=events, virtual_s=0, max_attempts=MAX_ATTEMPTS)

    def record(task, state, **details):
        status[task] = state
        kind = {"running": "start_case", "success": "cache_hit" if details.get("cached") else "done",
                "interrupted": "unknown", "blocked": "skipped"}.get(state, state)
        events.append(dict(source="synthetic", stage="queue", group="mock", split="demo",
                           task_id=task, event=kind, status=state, attempt=attempts[task],
                           time_s=report["virtual_s"], **details))

    with locked(root) as inode:
        report["mock_lock_inode"] = inode
        for task, job in plan.items():
            if any(status[d] != "success" for d in job["deps"]):
                record(task, "blocked")
                continue
            key = keys[task] = _identity(job, keys, results)
            entry = Entry(root, key)
            try:
                cached = entry.restore(issues)
            except BadCache as exc:
                attempts[task] = entry.count
                issues.append(str(exc))
                record(task, "failed", reason="corrupt")
                continue
            attempts[task] = entry.count
            if cached is not None:
                hits.append(task)
                results[task] = cached
                paths[task] = str(entry.result_path)
                record(task, "success", cached=True)
                continue

            phase = fault["when"] if fault and fault["id"] == task else None
            while entry.count < MAX_ATTEMPTS:
                entry.begin()
                attempts[task] = entry.count
                record(task, "running")
                if phase == "before":
                    entry.stop("interrupted")
                else:
                    order.append(task)
                    report["virtual_s"] += 1 + int(key[:2], 16) % 5
                    if phase == "fail":
                        entry.stop("failed")
                        record(task, "failed", reason="injected")
                        continue
                    # Fixed toy arithmetic. No dispatch to user code or external backend.
                    value = pow(int(key[:16], 16) + job["seed"], 2, 2**61 - 1)
                    entry.save(value, partial=phase == "during")
                    if entry.result_path is not None:
                        paths[task] = str(entry.result_path)
                if phase is not None:
                    # "after" loses only the acknowledgment. The durable receipt wins on resume.
                    record(task, "interrupted", fault=phase)
                    report["interrupted_at"] = {"id": task, "when": phase}
                    return report
                results[task] = value
                record(task, "success", cached=False)
                break
            else:
                issues.append(f"{task}: attempts exhausted")
                if status[task] != "failed":
                    record(task, "failed", reason="attempts exhausted")
    return report


def _receive(fd):
    if not select.select([fd], [], [], 2)[0]:
        raise TimeoutError("mock lock handshake timed out")
    value = os.read(fd, 1)
    if not value:
        raise EOFError("mock lock peer exited")
    return value


def _competitor(root, commands, reports):
    # Fork precedes acquisition, so the child has no inherited copy of the lock.
    for expected in (b"T", b"R"):
        if _receive(commands) != expected:
            raise ValueError("out-of-order handshake")
        try:
            with locked(root):
                answer = b"A"
        except BlockingIOError:
            answer = b"B"
        os.write(reports, answer)


def lock_probe(root):
    """Real local flock contention with one child, then reacquisition by that child."""
    root = guard_queue(root)
    safe_path(root, "mock_gpu.lock")  # Reject links before creating even a test child.
    commands, send = os.pipe()
    receive, reports = os.pipe()
    try:
        pid = os.fork()
    except OSError:
        for fd in (commands, send, receive, reports):
            os.close(fd)
        raise
    if pid == 0:
        try:
            os.close(send)
            os.close(receive)
            _competitor(root, commands, reports)
        except BaseException:
            os._exit(1)
        os._exit(0)
    os.close(commands)
    os.close(reports)
    try:
        with locked(root) as inode:
            os.write(send, b"T")
            blocked = _receive(receive) == b"B"
        os.write(send, b"R")
        reacquired = _receive(receive) == b"A"
    finally:
        # Closing the command pipe releases the child's bounded wait on all errors.
        os.close(send)
        os.close(receive)
        _, code = os.waitpid(pid, 0)
    return dict(schema_version=SCHEMA_VERSION, mode="local mock_gpu.lock flock LOCK_EX|LOCK_NB",
                blocked=blocked, reacquired=reacquired, inode=inode, parent_pid=os.getpid(),
                child_pid=pid, child_exit=os.waitstatus_to_exitcode(code))
