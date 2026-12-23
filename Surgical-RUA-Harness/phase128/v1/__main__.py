import sys

from .common import OUT
from .runtime import supervise, worker


def main():
    cmd, *args = sys.argv[1:]
    OUT.mkdir(exist_ok=True, parents=True)
    if cmd == "_worker":
        worker(args[0], int(args[1]))
    elif cmd in ("probe", "interface"):
        supervise(cmd)
    else:
        from .cli import command

        command(cmd, args)


if __name__ == "__main__":
    main()
