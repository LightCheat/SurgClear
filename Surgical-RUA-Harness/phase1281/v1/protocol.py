import time
from .common import (
    P,
    V6,
    OUT,
    ROOT,
    HERE,
    RUN,
    ADAPTER,
    R1,
    PILOT,
    SEEDS,
    record,
    load,
    once,
    sha,
    sig,
    require,
    event,
)
from .identity import prefix_digest, verify_history
from .runtime import gpu, resources

CORE = "common execution policy signals notes identity fork screen protocol scenes runtime metrics audit probes".split()


def fingerprints():
    deps = [HERE / (f + ".py") for f in CORE] + [
        ROOT / f
        for f in (
            "phase125/policy.py",
            "phase125/geometry.py",
            "phase125/task.txt",
            "phase128/v1/policy.py",
            "phase128/v1/memory.py",
            "phase128/v1/state.py",
            "phase128/v1/metrics.py",
            "closed_loop/rollout.py",
            "closed_loop/protocol.py",
            "closed_loop/policy.py",
            "rua_agent/tool_executor.py",
            "training/offline/run.py",
            "training/phase12r/collect.py",
            "training/phase12r/batch.py",
            "training/sft/encoding.py",
        )
    ]
    return {str(f.relative_to(ROOT)): sha(f) for f in deps}


def verify():
    cfg = load(OUT / "protocol.json")
    require(
        cfg["digest"] == sig({k: v for k, v in cfg.items() if k != "digest"}),
        "protocol altered",
    )
    expected = cfg["files"].copy()
    if (OUT / "revision/receipt.json").is_file():
        revision = load(OUT / "revision/receipt.json")
        require(
            revision["digest"]
            == sig({k: v for k, v in revision.items() if k != "digest"})
            and revision["parent"] == cfg["digest"],
            "revision digest",
        )
        for name in ("common.py", "scenes.py", "protocol.py"):
            rel = str((HERE / name).relative_to(ROOT))
            require(sha(OUT / "revision" / name) == expected[rel], "pre-fix source")
            expected[rel] = revision["files"][name]
        require(sha(OUT / "revision/reset.json") == revision["resets"], "revision data")
        cfg = dict(
            cfg, revision=revision["digest"], fresh=[dict(s) for s in cfg["fresh"]]
        )
        for meta, fix in zip(
            cfg["fresh"], load(OUT / "revision/reset.json"), strict=True
        ):
            require(
                meta["seed"] == fix["seed"] and meta["sha256"] == fix["old"],
                "wrong revision seed",
            )
            if fix["diff"]:
                meta.update(sha256=fix["new"], revision=revision["digest"])
    require(
        fingerprints() == expected and sha(ADAPTER / "adapter_model.safetensors") == R1,
        "version drift",
    )
    for f, d in cfg["inputs"].items():
        require(sha(ROOT / f) == d, "input drift " + f)
    return cfg


def freeze():
    if (OUT / "protocol.json").exists():
        return verify()
    prev = load(P / "protocol.json")
    verified = verify_history()
    h = load(OUT / "agent3/history.json")
    online = load(OUT / "agent1/signals.json")
    eq = load(OUT / "agent2/equivalence.json")
    triggers = {str(x["seed"]): dict(k=x["k"], kind=x["kind"]) for x in online["rows"]}
    require(
        triggers == h["triggers"] and len(verified) == len(triggers) == 30,
        "trigger drift",
    )
    require(
        eq["verified"]
        and {x["seed"] for x in eq["rows"]}
        == {int(n) for n, t in triggers.items() if not t["k"]},
        "missing history",
    )
    ns = [*PILOT, *[n for n in SEEDS if n not in PILOT and triggers[str(n)]["k"]]]
    require(len(ns) == 16 and h["summary"]["d_suffix_rounds"] == 1642, "pilot coverage")
    require(
        sha(ADAPTER / "adapter_model.safetensors") == prev["model"]["weight"] == R1,
        "adapter",
    )
    fresh = load(OUT / "scenes.json")["selected"]
    inputs = [
        P / "protocol.json",
        P / "review/final.json",
        V6 / "protocol.json",
        OUT / "scenes.json",
        OUT / "agent3/history.json",
        OUT / "agent1/signals.json",
        OUT / "agent2/equivalence.json",
    ]
    plan = dict(
        run_id=RUN,
        frozen=time.time(),
        files=fingerprints(),
        inputs={str(f.relative_to(ROOT)): sha(f) for f in inputs},
        environment=dict(
            gpu=gpu(),
            host=resources(),
            system=load(V6 / "protocol.json")["env"]["system"],
        ),
        rules="R: >=2 sent validation/preflight move rejections in 12 decisions. L: minimum exact repeated same-frame localization period 1..8. Show only from k+1 when still running. Stop tests precede triggers.",
        groups=dict(
            A="Variant T",
            D="phase128 Policy D",
            D1="D plus rejection/loop facts",
            D2="D1 plus evidence and tight budget at 12",
        ),
        **{
            k: prev[k]
            for k in ("model", "schema14", "T", "F", "template", "budget", "input_cap")
        },
        prompts={
            f: (ROOT / f).read_text()
            for f in (
                "phase128/v1/memory.py",
                "phase1281/v1/notes.py",
                "phase1281/v1/policy.py",
            )
        },
        grouping="16 selected historical D prefixes, disjoint new panel. No pooling. 20000 paired bootstrap, seed 1281. Two-sided exact McNemar.",
        scores="phase128 derive, before cleanup. All comparisons paired by seed. D1-D D2-D D2-D1. Fresh D-A and winner-D.",
        gates=(HERE / "screen.py").read_text(),
        pilot=PILOT,
        triggers=triggers,
        branch_order=[
            (g, n)
            for i, n in enumerate(ns)
            for g in (("D1", "D2") if not i % 2 else ("D2", "D1"))
        ],
        fresh=fresh,
        fresh_order="A,D[,winner] left rotate by scene index",
        scene_rule="12810000 ascending six categories twice. Reject used seeds and same pool-count best permutation RMS below 0.002 m. No outcomes.",
        prefix={str(n): prefix_digest(n, triggers[str(n)]["k"]) for n in ns},
    )
    once(OUT / "protocol.json", dict(**plan, digest=sig(plan)))
    event("frozen", digest=sig(plan))
    return verify()


def key(cfg, stage, g, n):
    k = cfg["triggers"][str(n)]["k"] if stage != "fresh" else 0
    item = dict(
        protocol=cfg["digest"],
        stage=stage,
        group=g,
        seed=n,
        k=k,
        case=sig(record(n)),
        prefix=cfg["prefix"].get(str(n)),
        model=R1,
    )
    if k:
        require(item["prefix"] == prefix_digest(n, k), "prefix drift")
    else:
        require(
            item["case"] == next(s["sha256"] for s in cfg["fresh"] if s["seed"] == n),
            "scene drift",
        )
        meta = next(s for s in cfg["fresh"] if s["seed"] == n)
        if "revision" in meta:
            item["revision"] = meta["revision"]
    return dict(**item, fingerprint=sig(item))
