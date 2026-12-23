"""Run identity. Historical data are opened read-only and never regenerated."""

import subprocess
import time

from .common import (
    ADAPTER,
    HERE,
    OUT,
    R1,
    ROOT,
    RUN,
    SEEDS,
    SWITCH,
    TASKS,
    P,
    event,
    load,
    once,
    record,
    require,
    sha,
    sig,
)
from .runtime import gpu, resources

CORE = (
    "__init__.py",
    "__main__.py",
    "common.py",
    "policy.py",
    "execution.py",
    "protocol.py",
    "runtime.py",
    "storage.py",
    "probes.py",
    "interface.py",
    "run.sh",
    "schema.py",
    "state.py",
    "memory.py",
    "composites.py",
)
QUEUED = ("queue.py", "progress.py", "cli.py", "audit.py", "metrics.py", "baseline.py")


def sources(names):
    return {n: sha(HERE / n) for n in names}


def current_files(weights):
    return {
        n: [s.st_size, s.st_mtime_ns, s.st_ctime_ns]
        for n in weights["manifest"]["files"]
        for s in [(ROOT / weights["base"] / n).stat()]
    }


def track(path):
    return {str(p.relative_to(ROOT)): sha(p) for p in path}


def freeze():
    from closed_loop.protocol import LIMITS
    from phase125.common import TASK

    from .audit import check
    from .baseline import verify
    from .memory import Progress
    from .probes import prefix_cases
    from .schema import tools
    from .state import State

    old = load(P / "protocol.json")
    env = old["env"]
    status = verify()
    previous = OUT / "baseline.json"
    if previous.exists() and sig(load(previous)) != sig(status):
        require(load(previous)["checks"] == status["checks"], "A changed")
        previous.rename(OUT / ("baseline_initial_" + str(time.time_ns()) + ".json"))
    once(previous, status)
    probes = load(OUT / "probes.json")
    require(probes["A_identical"], "matching R1 required")
    for g in "ACE":
        for x, y in zip(
            prefix_cases(g),
            [z for z in probes["records"] if z["group"] == g],
            strict=True,
        ):
            require(all(y[k] == v for k, v in x.items()), "probe recipe changed: " + g)
    evidence = load(OUT / "interface_probe/replay.json")
    require(
        evidence["verified"] and evidence["same_guard"] and evidence["calls"] == 13,
        "interface test",
    )
    checks = {
        str(n): check(P / "development/new/R1" / str(n), "A", n)
        for n in status["eligible"]
    }
    require(all(x["ok"] for x in checks.values()), "A scoring parity")
    once(OUT / "baseline_audit.json", checks)
    require(
        env["limits"] == LIMITS and env["tools"] == tools(False),
        "controller or registry drift",
    )
    require([x["seed"] for x in old["splits"]["new"]] == list(SEEDS), "seed drift")
    require(
        all(
            record(n)["initial"]["dt"] == 0.002 and not record(n)["scene"]["transport"]
            for n in SEEDS
        ),
        "static task",
    )
    config = dict(
        run_id=RUN,
        phase="12.8",
        seeds=SEEDS,
        scenes=old["splits"]["new"],
        order=TASKS,
        pilot=TASKS[:24],
        groups=SWITCH,
        primary="E-A",
        exploratory=["B-A", "C-A", "D-A"],
        original=old["fingerprint"],
        info=status["identity"],
        model=dict(
            name=env["config"]["model"],
            weight=R1,
            adapter=str(ADAPTER.relative_to(ROOT)),
            generation=env["generation"],
            config=env["config"],
        ),
        budget=LIMITS,
        template=env["start"],
        T=TASK,
        F=False,
        schema14=tools(False),
        schema18=tools(True),
        prompts=dict(
            initial={
                g: [
                    State().render_state() if flags["state"] else "",
                    Progress().render_progress(with_state=flags["state"])
                    if flags["progress"]
                    else "",
                ]
                for g, flags in SWITCH.items()
            },
            dynamic={
                f: (HERE / f).read_text()
                for f in ("state.py", "memory.py", "policy.py")
            },
        ),
        versions=dict(
            B="B1 no extra reads",
            C="C1 explicit expansion",
            D="D1 same-frame review; 0.98",
            E="B1+C1+D1",
        ),
        accounting="one generation per decision; finish or unparsable=0 requests, named reject=1, otherwise per attempted atomic step, no automatic reads, emergency billed; feedback+cmd+unchanged sim clock for cycles",
        rules=env["rules"],
        extra=dict(
            context="<=3876 before generation, full T, ordered whole calls, last feedback, valid view; crop redundant reads first; old photos optional",
            pump="reset off; feedback only; one reserved emergency slot during wait; never award emergency",
            timing="preflight motion checks reserve public minimum; original IK and guarded plan check available sim time, no clipped command; timed wait + tick",
            success="legacy pre-watchdog + explicit completed + active shutdown and retreat + new reviewed frame after last pump segment",
            outcomes="keep policy failures, quarantine program failure; reexecute only affected incomplete work; no optimization",
            suffix="after end of crossing atomic step; later substeps count, inference from next decision; >1e-10 mL",
            pairing="seed, equal weight, percentile paired bootstrap 20000 seed 12800; two-sided exact discordants",
            targets=dict(
                strict=21,
                clearance=0.92,
                rounds=80,
                seconds=200,
                request_limit=3,
                collision=0,
            ),
        ),
        enabled_tests="frozen 12.6 new dev split only; static reset; A references only verified history",
        input_cap=3876,
    )
    once(OUT / "protocol.json", config)
    paths = [
        OUT / f
        for f in (
            "baseline.json",
            "baseline_audit.json",
            "protocol.json",
            "probes.json",
            "interface_probe/replay.json",
            "preflight_tests.log",
        )
    ]
    require(
        "OK" in (OUT / "preflight_tests.log").read_text()[-160:],
        "preflight tests must pass",
    )
    tests = [
        p for p in sorted((HERE / "tests").glob("test_*.py")) if "viewer" not in p.name
    ]
    manifest = dict(
        run_id=RUN,
        created=time.time(),
        environment=gpu(),
        memory=resources(),
        inputs=track(paths),
        base_stats=current_files(env["weights"]),
        core=sources(CORE),
        other=sources(QUEUED),
        tests=track(tests),
        case_signatures={str(n): sig(record(n)) for n in SEEDS},
        version=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
    )
    manifest["fingerprint"] = sig(manifest)
    once(OUT / "manifest.json", manifest)
    event(
        "frozen",
        key=manifest["fingerprint"],
        reused=len(checks),
        inputs=len(manifest["inputs"]),
    )
    return manifest


def verify(all_files=False):
    m = load(OUT / "manifest.json")
    require(
        m["fingerprint"] == sig({k: v for k, v in m.items() if k != "fingerprint"}),
        "manifest corrupted",
    )
    require(
        m["core"] == sources(CORE) and m["other"] == sources(QUEUED), "source drift"
    )
    for name, value in m["inputs"].items():
        require(sha(ROOT / name) == value, "input drift " + name)
    old = load(P / "protocol.json")
    cfg = load(OUT / "protocol.json")
    require(
        old["fingerprint"] == cfg["original"]
        and m["base_stats"] == current_files(old["env"]["weights"]),
        "base drift",
    )
    require(
        sha(ADAPTER / "adapter_config.json") == cfg["info"]["adapter_config"],
        "adapter config drift",
    )
    if all_files:
        from .baseline import verify as history

        require(
            sig(history()) == sig(load(OUT / "baseline.json")),
            "historical receipts changed",
        )
    return m


def key(m, n, g):
    require(sig(record(n)) == m["case_signatures"][str(n)], "scene drift")
    fields = dict(
        manifest=m["fingerprint"],
        seed=n,
        group=g,
        state=m["case_signatures"][str(n)],
        features=SWITCH[g],
    )
    return dict(**fields, fingerprint=sig(fields))
