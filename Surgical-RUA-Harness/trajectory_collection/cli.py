"""Expert, collection, audit, export and replay subcommands."""

import json
from pathlib import Path

from experts.target_selector import STRATEGIES

MODES = ("expert", "trajectories", "replay", "audit", "export")


def add_commands(subs, root, weights):
    for mode, description in zip(
        MODES,
        (
            "运行一次闭环专家",
            "批量采集专家轨迹",
            "逐条重放工具并核对结果",
            "检查数据并输出统计",
            "导出通过筛选的通用多轮轨迹",
        ),
        strict=True,
    ):
        sub = subs.add_parser(mode, help=description)
        if mode in ("expert", "trajectories", "replay"):
            sub.add_argument("--checkpoint", type=Path, default=weights)
            sub.add_argument("--device", default="auto")
            sub.add_argument("--tissue", type=Path)
        if mode in ("expert", "trajectories"):
            sub.add_argument("--expert", default="visual", choices=["visual", "oracle"])
            sub.add_argument("--selector", choices=STRATEGIES, default="weighted_score")
            sub.add_argument(
                "--weights",
                type=float,
                nargs=3,
                default=(0.5, 0.3, 0.2),
                metavar=("AREA", "DISTANCE", "CONFIDENCE"),
            )
            sub.add_argument("--strategy", choices=["single", "multi"], default="multi")
            sub.add_argument("--seed", type=int, default=12025 if mode == "expert" else 12000)
            sub.add_argument("--seconds", type=float, default=75.0)
            sub.add_argument(
                "--pools", type=int, choices=range(4), default=0, help="0 表示随机选取 1 至 3 处"
            )
            sub.add_argument("--transport", action="store_true", help="开启无新增出血的重力流动")
            sub.add_argument("--threshold", type=float, default=0.9)
            sub.add_argument("--operations", type=int, default=8)
            sub.add_argument("--clear-pixels", type=int, default=18)
            sub.add_argument("--clear-frames", type=int, default=2)
            sub.add_argument("--stalls", type=int, default=4)
        if mode == "trajectories":
            sub.add_argument("--count", type=int, default=100)
            sub.add_argument("--workers", type=int, default=1)
        if mode in ("trajectories", "audit", "export"):
            sub.add_argument("--data", type=Path, default=root / "expert_dataset")
        sub.add_argument(
            "--output",
            type=Path,
            default=root
            / "outputs"
            / ("expert" if mode == "expert" else "replay" if mode == "replay" else "collection"),
        )
        if mode == "replay":
            sub.add_argument("episode", type=Path)
            sub.add_argument(
                "--resume", action="store_true", help="数据未改动时从批量回放的中断点继续"
            )
            sub.add_argument("--all", action="store_true", help="将路径解释为数据集，逐回合校验")
            sub.add_argument("--workers", type=int, default=1)
        if mode in ("replay", "expert"):
            sub.add_argument("--video", action="store_true")


def run(args):
    from .trajectory_schema import dump

    out = args.output
    if args.mode in ("audit", "export") and (args.data / "run.json").is_file():
        from .trajectory_schema import load

        run_config = load(args.data / "run.json")
        if "recipe" in run_config:
            if args.mode == "export":
                raise ValueError("零样本评估数据不进入专家训练集")
            from benchmark.audit import check

            counts = [check(args.data / name) for name in run_config["scenarios"]]
            result = {k: sum(x[k] for x in counts) for k in counts[0]}
            result["episodes"] = len(counts)
            args.output.mkdir(parents=True, exist_ok=True)
            dump(args.output / "rua_audit.json", result)
            print(result)
            return
    if args.mode in ("trajectories", "expert"):
        from experts.rule_based_expert import Config

        from .collector import collect, settings

        params = settings(
            args.tissue,
            args.checkpoint,
            args.device,
            args.seconds,
            args.pools,
            args.transport,
            args.threshold,
        )
        config = Config(
            selector=args.selector,
            strategy=args.strategy,
            weights=tuple(args.weights),
            operations=args.operations,
            clear_pixels=args.clear_pixels,
            clear_frames=args.clear_frames,
            stalls=args.stalls,
        )
        single = args.mode == "expert"
        args.data = (
            out / f"{args.expert}_{args.seed}_{args.selector}_{args.strategy}"
            if single
            else args.data
        )
        entries = collect(
            args.data,
            params,
            config,
            seed=args.seed,
            count=1 if single else args.count,
            workers=1 if single else args.workers,
            expert=args.expert,
        )
        if single:
            args.episode = args.data / entries[0]["episode_id"]
            print(json.dumps(entries[0], indent=2, ensure_ascii=False))
            print(args.episode)
            if not args.video:
                return
    if args.mode == "replay" and args.all:
        from .replay import verify_dataset

        if args.video:
            raise ValueError("视频导出请指定单条回合")
        result = verify_dataset(
            args.episode,
            args.checkpoint,
            args.device,
            out,
            workers=args.workers,
            resume=args.resume,
            tissue=args.tissue,
        )
    elif args.mode in ("expert", "replay"):
        from .replay import replay

        out.mkdir(parents=True, exist_ok=True)
        name = args.data.name if args.mode == "expert" else args.episode.name
        result = replay(
            args.episode,
            args.checkpoint,
            args.device,
            tissue=args.tissue,
            video=out / f"{name}.mp4" if args.video else None,
        )
        dump(out / f"{name}.json", result)
    elif args.mode == "export":
        from .dataset_exporter import export

        result = export(args.data, out / "demonstrations.jsonl")
    else:
        from .report import report

        result = report(args.data, out)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(out)
