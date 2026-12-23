"""CPU-only reconstruction, selected exclusively by lack of a public trigger."""

import os
import time
from .common import SEEDS, OUT, lines, load, require, sha, sig, save
from .fork import input_check
from .identity import source
from .metrics import trigger


def verify_untriggered():
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "run in a CPU-only process")
    from phase128.v1.execution import budget
    from training.sft.encoding import images
    from .policy import make

    started = time.time()
    rows = []
    for seed in SEEDS:
        path = source(seed)
        history = list(lines(path / "interactions.jsonl"))
        if trigger(history)["k"] is not None:
            continue
        digests = []
        hashes = load(path / "complete.json")["files"]
        rgb = {n: sha(path / n) for n in hashes if n.startswith("rgb/")}
        require(all(hashes[n] == digest for n, digest in rgb.items()), "RGB drift")
        for group in ("D1", "D2"):
            policy = make(path, group)
            logs = []
            for i, event in enumerate(history, 1):
                prompt, token_hash = input_check(policy, event)
                require(
                    policy.audit == event["context_audit"],
                    "window source or memory changed",
                )
                logs.append(
                    dict(
                        ids=token_hash,
                        image_order=[rgb[s] for s in images(prompt)],
                        length=policy.audit["final_tokens"],
                        messages=sig(prompt),
                    )
                )
                policy.update(event, budget(i, event["requests_after"], event["end_s"]))
                require(policy.tracker.k is None, f"{seed} {group} trigger drift")
                if not event["stop"]:
                    policy.record(
                        event["command"],
                        event["feedback"],
                        event["frame_after"],
                        event["image"],
                    )
            digests.append(sig(logs))
            del policy
        require(len(set(digests)) == 1, "different D1 and D2 inputs")
        row = dict(
            seed=seed,
            rounds=len(history),
            frames=len(rgb),
            tokens=sum(v["length"] for v in logs),
            digests=digests,
            source=hashes["interactions.jsonl"],
            verified=True,
        )
        save(OUT / f"agent2/equivalent/{seed}.json", dict(**row, steps=logs))
        print(seed, len(history), digests[0], flush=True)
        rows.append(row)
    require(len(rows) == 14, "untriggered count")
    return dict(
        verified=True,
        groups=["D1", "D2"],
        count=len(rows),
        rows=rows,
        rounds=sum(r["rounds"] for r in rows),
        started=started,
        wall_s=time.time() - started,
        mode="CPU-only, D1 and D2 vs archived D, same messages, rendered ids including visual patches, RGB hashes, source context and order; no generation",
    )


if __name__ == "__main__":
    summary = verify_untriggered()
    save(OUT / "agent2/equivalence.json", summary)
    print({k: v for k, v in summary.items() if k != "rows"})
