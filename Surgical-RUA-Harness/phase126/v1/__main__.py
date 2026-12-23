import sys, fcntl, traceback
from .common import ROOT, OUT, freeze, collect, journal


from .resources import install, Recycle


def main():
    task, *args = sys.argv[1:]
    OUT.mkdir(exist_ok=True, parents=True)
    with (ROOT / "outputs/training/gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal("start", task=task, args=args)
        try:
            install(task)
            if task == "freeze":
                freeze()
            elif task == "sources":
                collect(args[0], int(args[1]))
            else:
                from .jobs import dispatch

                dispatch(task, args)
            journal("return", task=task, args=args)
        except Recycle:
            journal("release_after_commit", task=task, args=args)
            sys.exit(85)
        except BaseException:
            journal("exception", task=task, args=args, detail=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
