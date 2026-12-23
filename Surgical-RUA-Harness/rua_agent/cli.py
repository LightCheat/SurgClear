from pathlib import Path

MODES = ("rua", "rua-benchmark", "rua-holdout", "rua-report")


def add_commands(subs, root, checkpoint):
    for mode, title in zip(
        MODES,
        (
            "单场景零样本机器人决策",
            "配对测试零样本模型",
            "保留未执行的新场景",
            "重新生成配对实验报告",
        ),
        strict=True,
    ):
        p = subs.add_parser(mode, help=title)
        if mode == "rua-holdout":
            p.add_argument("--output", type=Path, default=root / "rua_dataset/holdout")
            continue
        p.add_argument("--backend", choices=("api", "local"), default="local")
        p.add_argument("--data", type=Path)
        p.add_argument("--output", type=Path, default=root / "outputs/zero_shot")
        if mode != "rua":
            p.add_argument("--episodes", type=int, default=100)
        if mode == "rua-report":
            continue
        p.add_argument("--model")
        p.add_argument(
            "--local-url", help="已启动的本机 Chat Completions 服务，如 http://127.0.0.1:18171/v1"
        )
        p.add_argument("--max-rounds", type=int, default=32)
        p.add_argument("--checkpoint", type=Path, default=checkpoint)
        p.add_argument("--device", default="auto")
        if mode == "rua":
            p.add_argument("--seed", type=int, default=12025)
            p.add_argument("--video", action="store_true")
        else:
            p.add_argument("--workers", type=int, default=1)


def run(args, root):
    from benchmark.scenes import paired, reserve

    if args.mode == "rua-holdout":
        print(reserve(args.output), args.output)
        return
    single = args.mode == "rua"
    data = args.data or root / "rua_dataset" / (
        ("zero_shot" if args.backend == "local" else "zero_shot_api")
        if single
        else f"benchmark_{args.backend}"
    )
    if args.mode == "rua-report":
        from benchmark.comparison import report

        report(data, args.output, args.episodes)
        return
    from benchmark.runner import output_summary, run_batch
    from rua_agent.agent import Settings
    from rua_agent.backends.api_backend import api_key
    from rua_agent.backends.server import managed
    from trajectory_collection.collector import settings

    if args.backend == "api":
        api_key()
    if single:
        from simulation.control import PiperController
        from simulation.static_task import materialize

        scene = next((s for _, s in paired(100) if s["seed"] == args.seed), None)
        if scene is None:
            if 810000 <= args.seed < 810100:
                raise ValueError("该种子已为独立测试集保留")
            scene = materialize(PiperController(seed=0, kind="clean", seconds=75.0), args.seed)
        tasks = [("episode_000001", scene)]
    else:
        tasks = paired(args.episodes)
    model = args.model or ("gpt-5.4" if args.backend == "api" else "qwen3-vl-8b")
    config = Settings(args.backend, model, args.max_rounds)
    params = settings(
        root.parent / tasks[0][1]["tissue"],
        args.checkpoint,
        args.device,
        seconds=tasks[0][1]["duration_s"],
    )
    missing = any(not (data / name / "metrics.json").is_file() for name, _ in tasks)
    if not missing:
        from trajectory_collection.trajectory_schema import load

        missing = any(
            load(data / name / "metrics.json")["reason"] == "backend_error" for name, _ in tasks
        )
    with managed(missing and args.backend == "local" and not args.local_url):
        entries = run_batch(
            data, tasks, params, config, args.local_url, 1 if single else args.workers
        )
    if single:
        output_summary(entries[0])
        if args.video:
            from trajectory_collection.replay import replay

            replay(
                data / "episode_000001",
                args.checkpoint,
                args.device,
                video=args.output / f"{args.backend}_{args.seed}.mp4",
            )
    else:
        from benchmark.comparison import report

        report(data, args.output, args.episodes)
    print(data)
