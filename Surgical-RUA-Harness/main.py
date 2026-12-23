"""Command line entry point for the Surgical-RUA simulation harness."""

import argparse
import json
import os
from pathlib import Path

from rua_agent import cli as rua_cli
from training.sft import cli as sft_cli
from trajectory_collection import cli

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "blood_dataset"
WEIGHTS = ROOT / "checkpoints/blood_unet.pt"
OUT = ROOT / "outputs"


def parse():
    p = argparse.ArgumentParser(description="Surgical-RUA 血液感知与 PiPER 仿真控制")
    subs = p.add_subparsers(dest="mode", required=True)
    for mode, help_text in [
        ("camera", "采集手术台 RGB-D 与标定参数"),
        ("collect", "按场景采集仿真数据集"),
        ("train", "训练 RGB U-Net"),
        ("evaluate", "评估分割与定位"),
        ("demo", "查看感知效果"),
        ("control", "验证一次基于 RGB-D 的 PiPER 运动、吸引与复查"),
    ]:
        sub = subs.add_parser(mode, help=help_text)
        if mode == "collect":
            sub.add_argument("--tissue", type=Path, action="append", help="可多次指定不同模型")
            sub.add_argument("--count", type=int, default=100)
            sub.add_argument("--frames", type=int, default=5)
        elif mode != "train":
            sub.add_argument("--tissue", type=Path, help="TissueLab 历史目录、XML 或 ZIP")
            sub.add_argument("--output", type=Path, default=OUT / mode)
        if mode in ("train", "evaluate", "collect"):
            sub.add_argument("--data", type=Path, default=DATA)
        if mode in ("train", "demo", "evaluate", "control"):
            sub.add_argument("--checkpoint", type=Path, default=WEIGHTS)
            sub.add_argument("--device", default="auto", help="auto、cuda、cuda:0 或 cpu")
        if mode in ("collect", "demo", "train", "control"):
            sub.add_argument(
                "--seed", type=int, default=dict(collect=2026, demo=40, train=42, control=12)[mode]
            )
        if mode == "train":
            sub.add_argument("--epochs", type=int, default=32)
            sub.add_argument("--batch", type=int, default=24)
        if mode == "evaluate":
            sub.add_argument("--split", default="test", choices=("test", "val"))
        if mode == "control":
            sub.add_argument("--video", action="store_true")
        if mode == "demo":
            display = sub.add_mutually_exclusive_group()
            display.add_argument("--viewer", action="store_true")
            display.add_argument("--video", action="store_true")
            sub.add_argument("--fps", type=int, default=10)
            sub.add_argument("--kind", choices=("clean", "blood"), default="blood")
            sub.add_argument("--seconds", type=float, default=5)
    cli.add_commands(subs, ROOT, WEIGHTS)
    rua_cli.add_commands(subs, ROOT, WEIGHTS)
    sft_cli.add_commands(subs)
    args = p.parse_args()
    if args.mode == "demo" and (args.fps < 1 or not 4 <= args.seconds <= 600):
        p.error("演示时长范围为 4 至 600 秒，fps 必须为正")
    return args


def main():
    args = parse()
    os.environ.setdefault("MUJOCO_GL", "glfw" if getattr(args, "viewer", False) else "egl")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    if args.mode in sft_cli.COMMANDS:
        sft_cli.run(args.mode)
    elif args.mode in rua_cli.MODES:
        rua_cli.run(args, ROOT)
    elif args.mode in cli.MODES:
        cli.run(args)
    elif args.mode == "camera":
        from blood_perception.camera_interface import CameraInterface
        from demo import save_frame
        from simulation.environment import load_table

        with CameraInterface(*load_table(args.tissue)) as cam:
            frame = cam.capture()
            save_frame(args.output, frame)
            print(frame.params.to_dict(), args.output)
    elif args.mode == "collect":
        from blood_perception.dataset.blood_dataset import collect

        collect(args.data, args.tissue, count=args.count, frames=args.frames, seed=args.seed)
    elif args.mode == "train":
        from blood_perception.segmentation.train import train

        train(
            args.data,
            args.checkpoint,
            epochs=args.epochs,
            batch=args.batch,
            seed=args.seed,
            device=args.device,
        )
    else:
        from blood_perception.segmentation.inference import BloodSegmenter

        segmenter = BloodSegmenter(args.checkpoint, args.device)
        if args.mode == "control":
            from control_demo import run

            run(args, segmenter)
        elif args.mode == "demo":
            from demo import offline, viewer

            (viewer if args.viewer else offline)(args, segmenter)
        else:
            from validation import evaluate

            print(
                json.dumps(
                    evaluate(
                        args.data, segmenter, args.output, split=args.split, tissue=args.tissue
                    ),
                    indent=2,
                )
            )


if __name__ == "__main__":
    main()
