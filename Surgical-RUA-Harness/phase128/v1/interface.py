"""One *scripted*, explicitly unscored simulator acceptance test. No model and no labels."""

from unittest.mock import patch

from .common import OUT, SEEDS, event, record, require, save, sig
from .composites import run


def exercise():
    from closed_loop import rollout as base
    from rua_agent.tool_executor import ToolExecutor
    from trajectory_collection.trajectory_schema import write_line

    s = record(SEEDS[0])
    commands = [
        dict(name="observe_and_detect", arguments={}),
        dict(
            name="move_and_report",
            arguments=dict(mode="relative", delta_m=[0.0, 0.0, -0.002]),
        ),
        dict(name="suction_for_duration", arguments=dict(duration_s=0.012)),
        dict(name="retreat_and_verify", arguments={}),
        dict(name="observe_and_detect", arguments={}),
    ]
    path = OUT / "interface_probe"
    path.mkdir(exist_ok=False)
    save(path / "script.json", dict(commands=commands, kind="接口检验，不计入策略轨迹"))

    def check(rec, safety, stream, _):
        executor = ToolExecutor(rec.invoke)

        def call(cmd, source):
            fb, img, sent = executor.execute(cmd, turn)
            require(sent, "probe failed before dispatch")
            if img:
                require(
                    (path / rec.view["rgb_path"]).read_bytes() == img, "probe image"
                )
            return fb, safety.after(cmd["name"], fb)

        for turn, cmd in enumerate(commands, 1):
            result = run(
                cmd,
                call,
                remaining_requests=240 - rec.step,
                remaining_sim_s=75 - rec.robot.d.time,
                pump_enabled=executor.observation.active,
            )
            write_line(stream, dict(cmd=cmd, script_turn=turn, **result))
            require(
                result["feedback"]["ok"] and not result["emergency"],
                "interface rejection",
            )
        require(
            rec.step == 13 and safety.safe_end() and executor.observation.frame == 2,
            "interface sequence",
        )
        return dict(
            reason="interface_probe",
            model_finish=None,
            requests=rec.step,
            model_rounds=0,
            invalid=0,
            input_tokens=0,
            output_tokens=0,
            inference_s=0.0,
            returned_home=True,
        )

    with patch.object(base, "run_model", check):
        m = base.rollout(path, s, "script", None, dict(fingerprint=sig(commands)))
    require(
        not m["watchdog_calls"] and not m["flags"].get("live_contact"),
        "script ended unsafe",
    )
    res = base.verify_replay(path, s)
    require(res["verified"] and res["same_guard"], "script replay")
    save(path / "replay.json", res)
    event(
        "interface_verified",
        commands=len(commands),
        atoms=m["tool_calls"],
        frames=res["frames"],
        probe_only=True,
    )
