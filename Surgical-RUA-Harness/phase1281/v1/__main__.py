import sys
from .runtime import worker

if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "_worker":
        worker(args[0], int(args[1]))
    else:
        from .cli import main

        main(cmd, args)
