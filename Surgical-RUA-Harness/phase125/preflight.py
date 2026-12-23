"""Run integration tests for a fresh ledger, or check the archived preflight."""

import subprocess
import sys

from .common import OUT, ROOT, ensure, load, sealed, sha


def main():
    check = ROOT / "tests/test_phase125.py"
    log = OUT / "preflight.log"
    done = OUT / "tests_pass.json"
    if not done.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        if log.exists():
            import time

            log.rename(log.with_suffix(f".prior-{time.time_ns()}.log"))
        with log.open("xb") as f:
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "unittest",
                    "discover",
                    "-s",
                    "tests",
                    "-p",
                    check.name,
                    "-v",
                ],
                cwd=ROOT,
                stdout=f,
                stderr=subprocess.STDOUT,
                check=True,
            )
        sealed(done, dict(test_sha=sha(check), log=sha(log)))
    ensure(
        load(done) == dict(test_sha=sha(check), log=sha(log))
        and "OK" in log.read_text(),
        "preflight not valid",
    )
    print("verified", log)


if __name__ == "__main__":
    main()
