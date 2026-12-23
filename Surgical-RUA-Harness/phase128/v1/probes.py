"""Read only permitted public prefixes and compare same-machine greedy generations."""

from training.sft.encoding import images

from .common import OUT, SEEDS, P, lines, require, save, sha, sig
from .policy import CAP, make, projection
from .schema import NAMES


def historic(seed):
    require(seed in SEEDS, "development only")
    return P / "development/new/R1" / str(seed)


def ingest(agent, x, requests):
    cmd = x["command"]
    requests += int("name" in (cmd or {}))
    if hasattr(agent, "update"):
        row = dict(x, decision_id=x["round"], substep_index=1, step_id=x["step"])
        agent.update(
            projection(row),
            dict(
                remaining_rounds=256 - x["round"],
                remaining_requests=240 - requests,
                remaining_sim_s=round(75 - x["end_s"], 7),
            ),
        )
    agent.record(cmd, x["feedback"], x["frame_after"], x["image"])
    return requests


def check(group, agent, prompt, x, folder):
    tokens = agent.length(prompt)
    raw = agent.enc.render(prompt, True)
    require(
        tokens <= CAP and all((name in raw) == (group in ("C", "E")) for name in NAMES),
        "schema/window",
    )
    require(
        "rgb/" not in raw
        and not any(
            s in raw for s in ("removed_ml", "truth_pixels", "oracle_decision")
        ),
        "disclosure",
    )
    if group == "A":
        require(
            prompt == x["messages"] and tokens == x["output"]["input_tokens"],
            "T or prompt drift",
        )
    return dict(
        group=group,
        decision=x["round"],
        tokens=tokens,
        text_digest=sig(raw),
        frames=[sha(folder / path) for path in images(prompt)],
        history_digest=sig(prompt),
        tools=len(agent.enc.tools),
    )


def prefix_cases(group, seed=12630000, full=False, model=None):
    root = historic(seed)
    agent = make(root, group)
    samples = []
    requests = 0
    for x in lines(root / "interactions.jsonl"):
        i = x["round"]
        if full or i in (1, 3, 6, 34, 76):
            if model is None:
                prompt = agent.prompt()
            else:
                cmd, log = agent.generate(model)
                prompt = log["messages"]
            sample = check(group, agent, prompt, x, root)
            if model is not None:
                if group == "A":
                    require(
                        log["output"]["token_ids"] == x["output"]["token_ids"]
                        and x["command"] == cmd,
                        "frozen A decision drift at " + str(i),
                    )
                sample.update(
                    latency_s=log["latency_s"],
                    output=log["output"],
                    command=cmd,
                    old_latency_s=x["latency_s"] if group == "A" else None,
                )
            samples.append(sample)
        requests = ingest(agent, x, requests)
    return samples


def run(model):
    import torch

    with torch.inference_mode():
        group = "A"
        warm = make(historic(SEEDS[0]), group)
        warm.generate(model)
        samples = []
        for group in ("A", "C", "E"):
            probes = prefix_cases(group, model=model)
            require(len(probes) == 5, "bad probe count")
            samples.extend(probes)
            print("probe", group, [x["tokens"] for x in probes], flush=True)
        save(
            OUT / "probes.json",
            dict(warmup=1, seed=SEEDS[0], A_identical=True, records=samples),
        )
