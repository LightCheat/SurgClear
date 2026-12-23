"""Branch at a false completion. Obtain real camera/segmentation results after the retreat."""

import hashlib
from io import BytesIO

import numpy as np
from PIL import Image

from blood_perception.segmentation.inference import BloodSegmenter
from rua_agent.tool_executor import ToolExecutor
from simulation.control import PiperController
from simulation.environment import film_camera
from simulation.static_task import initialize
from surgical_rua_harness import SurgicalRUAHarness
from trajectory_collection.replay import compare
from trajectory_collection.trajectory_schema import dump, load, rows

from .audit import DEV, OUT, ZERO
from .download import ROOT
from .trajectory_converter import Turn, convert, picture


def replay(folder, controller, net, camera, checkpoint_hash):
    if checkpoint_hash != load(folder / "metadata.json")["checkpoint_sha256"]:
        raise ValueError("wrong segmentation checkpoint")
    initialize(controller, load(folder / "scenario.yaml"))
    tools = SurgicalRUAHarness(camera.capture, net, controller=controller)
    executor = ToolExecutor(lambda name, args, _: getattr(tools, name)(**args))
    calls = list(rows(folder / "trajectory.jsonl"))
    recorded = {x["round"]: x for x in rows(folder / "interactions.jsonl") if x.get("executed")}
    for i, row in enumerate(calls, 1):
        ref = recorded[row["decision"]["round"]]
        feedback, rgb, executed = executor.execute(row["tool_call"], i)
        if not executed:
            raise ValueError("replay rejected")
        compare(ref["feedback"], feedback, f"recheck {folder.name} {i}")
        if rgb:
            with Image.open(folder / row["tool_response"]["rgb_path"]) as original:
                np.testing.assert_allclose(
                    np.asarray(Image.open(BytesIO(rgb))), np.asarray(original), atol=1, rtol=0
                )
    if (
        controller.scene.pump
        or controller.check_collision()["unsafe"]
        or controller.scene.film.sucked_ml > 1e-10
    ):
        raise ValueError("invalid recheck state")
    suffix = []

    def call(name, **args):
        cmd = dict(name=name, arguments=args)
        result, rgb, executed = executor.execute(cmd, len(calls) + len(suffix) + 1)
        if not executed or not result["ok"]:
            raise ValueError("invalid recovery")
        if rgb:
            (OUT / "recheck" / (folder.name + ".png")).write_bytes(rgb)
        suffix.append(dict(cmd=cmd, feedback=result, frame=executor.observation.frame))
        return result

    current = call("observe_scene")["frame_id"]
    detected = call("detect_blood", frame_id=current)
    if detected.get("warning") == "NO_SUCTION_PROGRESS" and detected["regions"]:
        target = max(detected["regions"], key=lambda r: r["area_pixels"])
        call("localize_blood", target_id=target["id"], frame_id=current, sample_count=10)
    return suffix


def recheck(report):
    output = OUT / "recheck"
    output.mkdir(exist_ok=True, parents=True)
    checkpoint = ROOT / "checkpoints/blood_unet.pt"
    checksum = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    folders = []
    for item in report["details"]:
        if item["seed"] not in DEV or item["episode_id"] != f"episode_{item['seed'] - 11999:06d}":
            raise ValueError("not a development scene")
        z = item["zero_shot"]
        if not (
            z["false_completion"]
            and z["no_removal"]
            and z["pump_advanced"]
            and not z["reobserved_after_enable"]
        ):
            continue
        folder = ZERO / item["episode_id"]
        commands = list(rows(folder / "trajectory.jsonl"))
        if (
            commands[-1]["tool_call"]["name"] == "retreat"
            and load(folder / "metrics.json")["autonomous_safe_end"]
            and all(t["decision"]["source"] == "model" for t in commands)
        ):
            folders.append(folder)
    result = {}
    if folders:
        scene = load(folders[0] / "scenario.yaml")
        controller = PiperController(
            ROOT.parent / scene["tissue"], seed=0, kind="clean", seconds=scene["duration_s"]
        )
        net = BloodSegmenter(checkpoint, "cuda")
        with film_camera(controller.scene) as camera:
            for folder in folders:
                result[folder.name] = replay(folder, controller, net, camera, checksum)
                print("recheck", folder.name, len(result[folder.name]), flush=True)
    dump(OUT / "rechecks.json", result)
    return result


def continuation(name, suffix, root):
    history = convert(ZERO / name, root)
    for entry in suffix:
        t = Turn(**entry)
        if t.name == "observe_scene":
            t.image = picture(root, OUT / "recheck" / (name + ".png"))
        yield history.copy(), t
        history.append(t)


if __name__ == "__main__":
    recheck(load(OUT / "audit.json"))
