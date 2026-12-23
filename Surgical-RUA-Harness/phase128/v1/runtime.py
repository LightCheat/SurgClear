"""Exclusive local GPU and process boundary. No network or legacy runners."""

import ctypes
import fcntl
import gc
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .common import ADAPTER, OUT, R1, ROOT, P, event, load, require, sha


def fields(path, keys):
    return {
        k: int(v.split()[0])
        for row in Path(path).read_text().splitlines()
        for k, _, v in [row.partition(":")]
        if k in keys
    }


def resources():
    v = fields("/proc/self/status", {"VmRSS", "VmSwap", "VmHWM"})
    v.update(fields("/proc/meminfo", {"MemAvailable", "SwapFree", "SwapTotal"}))
    v["free_gib"] = round(shutil.disk_usage(OUT).free / 2**30, 3)
    return v


def gpu():
    def query(flags):
        return subprocess.check_output(
            ["nvidia-smi", flags, "--format=csv,noheader,nounits"], text=True
        ).strip()

    name, free, driver = query("--query-gpu=name,memory.free,driver_version").split(
        ", "
    )
    compute = query("--query-compute-apps=pid,process_name,used_memory")
    others = []
    for entry in compute.splitlines():
        pid, cmd, used = entry.split(", ")
        # Existing interactive desktop viewer (C+G), never preempt it.
        if cmd == "/opt/todesk/bin/ToDesk_Session" and int(used) < 1024:
            continue
        if int(pid) != os.getpid():
            others.append(entry)
    return dict(
        gpu=name, driver=driver, free_mib=int(free), compute=compute, others=others
    )


def enough(hw):
    mem = resources()
    return (
        not hw["others"]
        and hw["free_mib"] >= 17000
        and mem["MemAvailable"] >= 6 * 1024**2
        and mem["free_gib"] > 8
    )


def paused():
    return (OUT / "STOP").exists()


def supervise(stage):
    with (ROOT / "outputs/training/gpu.lock").open("a") as lock:
        while not paused():
            current = gpu()
            if enough(current):
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    current["busy_lock"] = True
                else:
                    if enough(gpu()):
                        break
                    fcntl.flock(lock, fcntl.LOCK_UN)
            event("resource_wait", **current, **resources())
            time.sleep(90)
        else:
            return
        event("locked", stage=stage, **gpu(), **resources())
        try:
            while not paused():
                if not enough(gpu()):
                    event("between_batch_wait", **gpu(), **resources())
                    time.sleep(90)
                    continue
                # Child inherits the descriptor so a killed supervisor cannot release
                # the lease while the existing GPU worker is still running.
                rc = subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "phase128.v1",
                        "_worker",
                        stage,
                        str(lock.fileno()),
                    ],
                    pass_fds=(lock.fileno(),),
                ).returncode
                if rc != 85:
                    if rc:
                        raise RuntimeError(
                            f"worker exited {rc}. No policy result inferred."
                        )
                    break
        finally:
            event("releasing", stage=stage, **resources())


def load_model():
    import peft
    import torch

    from training.sft.v0_infer import verify_adapter
    from training.sft.v0_model import base_model, seed_all

    prior = load(P / "protocol.json")["env"]
    cfg = prior["config"]
    start = time.time()
    require(
        torch.cuda.is_bf16_supported()
        and torch.cuda.get_device_name() == prior["system"]["gpu"]
        and torch.version.cuda == prior["system"]["cuda"]
        and gpu()["driver"] == prior["system"]["driver"],
        "GPU drift",
    )
    require(sha(ADAPTER / "adapter_model.safetensors") == R1, "weight drift")
    seed_all(cfg["seed"])
    base = base_model(cfg)
    base.requires_grad_(False)
    model = peft.PeftModel.from_pretrained(
        base, str(ADAPTER), is_trainable=False, local_files_only=True
    )
    model.eval()
    require(
        verify_adapter(model, ADAPTER) == R1
        and not any(p.requires_grad for p in model.parameters()),
        "R1 load",
    )
    event(
        "R1_ready",
        sha256=R1,
        seconds=time.time() - start,
        mb=torch.cuda.memory_allocated() / 2**20,
        tensors=504,
        trainable=0,
        **resources(),
    )
    return model


def collect():
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
    import torch

    torch.cuda.empty_cache()
    m = resources()
    return m, (
        m["VmRSS"] + m["VmSwap"] > 8 * 1024**2
        or m["MemAvailable"] < 4 * 1024**2
        or m["free_gib"] < 10
    )


def worker(stage, fd):
    require(
        os.path.samefile(fd, ROOT / "outputs/training/gpu.lock"), "missing GPU lock"
    )
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    require(enough(gpu()), "GPU preflight failed")
    if stage == "interface":
        from .interface import exercise

        exercise()
        return
    if stage == "probe":
        from .probes import run

        require((OUT / "baseline.json").is_file(), "missing baseline")
        require(not (OUT / "probes.json").exists(), "probe results already present")
        run(load_model())
        event("probed", digest=sha(OUT / "probes.json"))
    else:
        from .queue import batch

        batch()
