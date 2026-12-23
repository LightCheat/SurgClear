"""CPU-only reconstruction of the current trigger and note length from archived public logs."""

from phase1281.v1.common import P, OUT, SEEDS, lines, once
from phase1281.v1.signals import Tracker
from phase128.v1.policy import projection
from tokenizers import Tokenizer
from training.sft.download import BASE
from collections import Counter
from statistics import mean


def main():
    t = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    out = OUT / "agent1"
    result = []
    lengths = {"D1": [], "D2": []}
    cases = Counter()
    for n in SEEDS:
        items = list(lines(P / "runs" / "D" / str(n) / "interactions.jsonl"))
        tracker = Tracker()
        new = None
        for i, x in enumerate(items):
            first = tracker.update(projection(x), terminal=i + 1 == len(items))
            if not tracker.k or i + 1 == len(items):
                continue
            texts = {}
            for g in lengths:
                text = tracker.render(
                    g, 240 - x["requests_after"], 255 - i, compact=True
                )
                nt = len(t.encode("\n" + text, add_special_tokens=False).ids)
                texts[g] = {"length": nt, "text": text}
                lengths[g].append(nt)
            if first:
                new = dict(
                    seed=n,
                    k=i + 1,
                    kind=tracker.kind,
                    texts=texts,
                    first=tracker.snapshot(),
                )
                cases[tracker.kind] += 1
        row = dict(
            seed=n,
            k=tracker.k,
            kind=tracker.kind,
            remaining=len(items) - tracker.k if tracker.k else 0,
        )
        if new:
            row.update(new)
            print(
                n,
                tracker.k,
                tracker.kind,
                new["texts"]["D1"]["length"],
                new["texts"]["D2"]["length"],
            )
        result.append(row)
    summary = dict(
        cases=cases,
        seeds=len(result),
        remaining=sum(x["remaining"] for x in result),
        max_note_tokens={g: max(arr) for g, arr in lengths.items()},
        mean_note_tokens={g: mean(arr) for g, arr in lengths.items()},
    )
    once(out / "signals.json", dict(summary=summary, rows=result))
    print(summary)


if __name__ == "__main__":
    main()
