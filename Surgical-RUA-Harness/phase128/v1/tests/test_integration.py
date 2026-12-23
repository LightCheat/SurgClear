"""Offline contract tests, authorized public prefixes and non-GPU storage faults."""

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from phase128.v1 import execution as e
from phase128.v1 import progress, runtime, storage
from phase128.v1.common import OUT, SEEDS, TASKS, lines, save
from phase128.v1.policy import make, projection
from phase128.v1.probes import historic, ingest
from phase128.v1.schema import NAMES
from training.sft.encoding import images


class PolicyTests(unittest.TestCase):
    def test_isolation_and_private_future(self):
        p = historic(SEEDS[0])
        data = list(lines(p / "interactions.jsonl"))
        cache = []
        for g in "EACDBE":
            v = make(p, g)
            self.assertFalse(v.history or v.visited or v.enc._patches)
            self.assertEqual(len(v.enc.tools), 18 if g in "CE" else 14)
            self.assertEqual(
                v.windows.prefix,
                len(v.enc.tok.encode(v.windows.base, add_special_tokens=False)),
            )
            request = 0
            for x in data[:4]:
                raw = dict(
                    x, step_id=x["step"], decision_id=x["round"], substep_index=1
                )
                polluted = deepcopy(raw)
                polluted.update(remaining_ml=2, sucked=12.0, future=data[5]["command"])
                polluted["feedback"]["oracle_decision"] = data[7]["command"]
                self.assertEqual(projection(raw), projection(polluted))
                public = projection(polluted if cache else raw)
                request = ingest(v, dict(x, feedback=public["feedback"]), request)
            m = v.prompt()
            body = v.enc.render(m, True)
            self.assertNotIn("oracle_decision", body)
            self.assertTrue(all((n in body) == (g in "CE") for n in NAMES))
            self.assertEqual(images(m), [data[0]["image"]])
            if g == "A":
                self.assertEqual(m, data[4]["messages"])
            else:
                self.assertEqual(bool(v.audit["state"]), g in "BE")
                self.assertEqual(bool(v.audit["progress"]), g in "DE")
            if g == "E":
                cache.append((v.enc.tok.encode(body), images(m)))
        self.assertEqual(cache[0], cache[1])

    def test_composite_history(self):
        p = historic(SEEDS[0])
        x, y, *_ = list(lines(p / "interactions.jsonl"))
        ag = make(p, "E")
        calls = iter([x, y])

        def call(cmd, source):
            a = next(calls)
            self.assertEqual(a["command"], cmd)
            ag.update(
                dict(
                    a,
                    step_id=a["step"],
                    decision_id=1,
                    substep_index=a["step"],
                    source=source,
                ),
                e.budget(1, a["step"], 0),
            )
            return a["feedback"], None

        cmd = dict(name="observe_and_detect", arguments={})
        co = e.composites.run(
            cmd, call, remaining_requests=240, remaining_sim_s=75, pump_enabled=False
        )
        ag.record(cmd, co["feedback"], 1, x["image"])
        m = ag.prompt()
        self.assertEqual(images(m), [x["image"]])
        self.assertEqual(m[-2]["tool_calls"][0]["function"], cmd)
        self.assertEqual(ag.audit["progress"]["remaining_requests"], 238)
        self.assertEqual(ag.audit["progress"]["current_visible_pixels"], 465)
        self.assertLessEqual(ag.length(m), 3876)

    def test_cycles_and_budgets(self):
        stationary = [
            e.stalled(dict(name=n, arguments={}), dict(ok=True), 0.0, 0.0)
            for n in ("get_tcp_pose", "check_collision")
        ] * 4
        self.assertEqual(e.base.stuck_period(stationary), 2)
        stationary[-1] = e.stalled(dict(name="wait", arguments={}), {}, 0.0, 0.1)
        self.assertFalse(e.base.stuck_period(stationary))
        for inp, want in [
            ((None, 3, 1, e.budget(256, 240, 74)), "invalid_decisions"),
            ((None, 0, 2, e.budget(3, 4, 1)), "repeated_without_change"),
            ((None, 0, 0, e.budget(256, 240, 74)), "request_limit"),
            ((None, 1, 0, e.budget(256, 239, 74)), "round_limit"),
            (("time_limit", 0, 0, e.budget(256, 240, 75)), "time_limit"),
        ]:
            self.assertEqual(e.halt(*inp), want)

    def test_expanded_billing_and_stop(self):
        # Scripted fake for orchestration only. No physics and no real model output.
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            cmd = iter(
                [
                    dict(name="suction_for_duration", arguments={"duration_s": 0.3}),
                    dict(name="observe_and_detect", arguments={"bad": 0}),
                    dict(finish=True, status="unable", reason="test"),
                ]
            )

            def generate(_):
                return next(cmd), dict(
                    latency_s=1.0,
                    messages=[],
                    output=dict(input_tokens=8, generated_tokens=2),
                    context_audit=dict(final_tokens=8),
                )

            ag = NS(generate=generate, update=lambda *_: None, record=lambda *_: None)
            root = Path(tmp)
            r = NS(folder=root, step=0, tools=NS(), robot=NS(d=NS(time=0.0)))
            src = []

            def invoke(name, args, meta):
                src.append(meta)
                r.step += 1
                if name == "wait":
                    r.robot.d.time += 0.3
                    return dict(ok=True, pump=True, elapsed_s=0.3)
                return dict(ok=True, enabled=args["enabled"])

            r.invoke = invoke
            safe = NS(after=lambda *_: None, safe_end=lambda: True)
            with (
                patch.object(e, "make", return_value=ag),
                patch.object(e.base, "view", return_value=None),
                patch.object(
                    e.base, "telemetry", side_effect=lambda c: dict(sim_s=c.d.time)
                ),
                (root / "interactions.jsonl").open("w") as f,
            ):
                result = e.run(r, safe, f, None, "E", SEEDS[0], lambda *_: None)
            d = list(lines(root / "decisions.jsonl"))
            a = list(lines(root / "interactions.jsonl"))
            self.assertEqual([x["requests_after"] for x in d], [3, 4, 4])
            self.assertEqual([x["step_id"] for x in a], [1, 2, 3, None, None])
            self.assertEqual([x["decision_id"] for x in src], [1, 1, 1])
            self.assertTrue(all(x["source"] == "composite" for x in src))
            self.assertEqual(sum(x["latency_s"] for x in a), 3)
            self.assertEqual(result["input_tokens"], 24)
            self.assertEqual(result["reason"], "model_unable")
            self.assertEqual(result["invalid"], 1)


class QueueTests(unittest.TestCase):
    def test_pause_and_order(self):
        self.assertEqual("".join(x[1] for x in TASKS[:8]), "EBCDBCDE")
        self.assertEqual(len(set(TASKS)), 120)
        with (
            tempfile.TemporaryDirectory(dir=OUT) as tmp,
            patch.object(runtime, "OUT", Path(tmp)),
        ):
            self.assertFalse(runtime.paused())
            flag = Path(tmp) / "STOP"
            flag.touch()
            with patch.object(runtime, "gpu", side_effect=AssertionError):
                runtime.supervise("ignored")
            flag.unlink()
            self.assertFalse(runtime.paused())

    def test_commit_replay_and_corruption(self):
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            p = Path(tmp)
            key = {"fingerprint": "case"}
            for f in storage.CORE:
                save(p / f, key)
            self.assertEqual(storage.recover(p, key), "replay")
            self.assertEqual(storage.recover(p, key), "replay")
            save(p / "replay.json", dict(verified=True, same_guard=True))
            save(p / "audit.json", dict(ok=True))
            save(p / "row.json", dict(rounds=25))
            digest = storage.commit(p, key)
            self.assertEqual(storage.recover(p, key), "committed")
            self.assertEqual(digest, storage.commit(p, key))
            with self.assertRaises(RuntimeError):
                storage.recover(p, {"fingerprint": "different"})
            save(p / "metrics.json", dict(strict=True))
            with self.assertRaises(RuntimeError):
                storage.recover(p, key)

    def test_partial_write(self):
        with (
            tempfile.TemporaryDirectory(dir=OUT) as tmp,
            patch.object(storage, "OUT", Path(tmp)),
            patch.object(storage, "event"),
        ):
            p = Path(tmp) / "E" / "partial"
            p.mkdir(parents=True)
            (p / "trajectory.jsonl").write_text("{")
            self.assertEqual(storage.recover(p, {}), "run")
            self.assertFalse(p.exists())
            self.assertEqual(
                len(list((Path(tmp) / "interrupted/E").glob("partial-*"))), 1
            )

    def test_ema_ignores_cache(self):
        k = SEEDS[0]
        rows = {(k, "A"): dict(group="A", total_wall_s=88888)}
        self.assertIsNone(progress.estimate(rows, TASKS)["eta_s"])
        rows.update({(k, g): dict(group=g, total_wall_s=1, replay_s=2) for g in "EBCD"})
        self.assertEqual(progress.estimate(rows, TASKS)["eta_s"], 348)
