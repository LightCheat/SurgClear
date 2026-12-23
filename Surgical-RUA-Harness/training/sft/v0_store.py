"""Atomic, checksummed local checkpoints. No base-model weights are saved."""

import hashlib
import json
import os
import random
import shutil
import time
import uuid
from pathlib import Path

from trajectory_collection.trajectory_schema import write_line

from .v0_data import BASE, digest, dump, load
from .v0_model import fingerprint, np, peft, torch


def append(path, value):
    with path.open("a", encoding="utf8") as f:
        write_line(f, value)


def bytes_on_disk(folder):
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())


def free(dest):
    return shutil.disk_usage(dest).free / 1024**3


def atomic_dir(path, write):
    stage = path.parent / (".incomplete-" + uuid.uuid4().hex)
    stage.mkdir()
    write(stage)
    dump(
        stage / "sha256.json",
        {str(f.relative_to(stage)): digest(f) for f in stage.rglob("*") if f.is_file()},
    )
    if path.exists():
        backup = path.parent / "archive"
        backup.mkdir(exist_ok=True)
        path.rename(backup / (path.name + "-" + str(time.time_ns())))
    stage.replace(path)


def valid_dir(path):
    try:
        hashes = load(path / "sha256.json")
        return (
            "adapter_model.safetensors" in hashes
            and "adapter_config.json" in hashes
            and all(digest(path / key) == h for key, h in hashes.items())
        )
    except (ValueError, OSError, KeyError):
        return False


def adapter(model, path, info):
    def write(tmp):
        model.save_pretrained(tmp, safe_serialization=True, save_embedding_layers=False)
        dump(tmp / "source.json", info)

    atomic_dir(path, write)


def capture_rng():
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(),
    )


def restore_rng(r):
    random.setstate(r["python"])
    np.random.set_state(r["numpy"])
    torch.set_rng_state(r["torch"])
    torch.cuda.set_rng_state(r["cuda"])


def optimizer_hash(optimizer):
    h = hashlib.sha256()
    for group in optimizer.param_groups:
        for p in group["params"]:
            for key, v in sorted(optimizer.state[p].items()):
                h.update(key.encode())
                h.update(
                    v.detach().cpu().numpy().tobytes() if torch.is_tensor(v) else str(v).encode()
                )
    return h.hexdigest()


def checkpoints(dest):
    return sorted((dest / "checkpoints").glob("step-????????"), reverse=True)


def save(dest, cfg, state, model, train, opt, scheduler):
    start = time.monotonic()
    step = state["step"]
    path = dest / "checkpoints" / f"step-{step:08d}"

    def write(tmp):
        model.save_pretrained(tmp, safe_serialization=True, save_embedding_layers=False)
        dump(tmp / "trainer.json", state)
        dump(tmp / "config.json", cfg)
        dump(
            tmp / "manifest.json",
            dict(
                base=str(BASE),
                revision=cfg["revision"],
                plan=digest(dest / "plan.json"),
                adapter=fingerprint(train),
                optimizer=optimizer_hash(opt),
                data=load(dest.parent / "preflight.json")["sha256"],
            ),
        )
        torch.save(
            dict(optimizer=opt.state_dict(), scheduler=scheduler.state_dict(), rng=capture_rng()),
            tmp / "resume.pt",
        )

    atomic_dir(path, write)
    if not valid_dir(path):
        raise RuntimeError("checkpoint write failed")
    dump(dest / "latest.json", dict(step=step, path=str(path)))
    size = bytes_on_disk(path)
    record = dict(
        step=step,
        checkpoint=str(path),
        seconds=time.monotonic() - start,
        bytes=size,
        free_gib=free(dest),
    )
    append(dest / "metrics/checkpoints.jsonl", record)
    # Only registered, valid rolling checkpoints of the current experiment are retired.
    saved = [p for p in checkpoints(dest) if p == path or valid_dir(p)]
    for old in saved[cfg["keep_checkpoints"] :]:
        if old != path and not old.is_symlink() and old.parent == dest / "checkpoints":
            shutil.rmtree(old)
    print("saved", record, flush=True)
    return record


def load_checkpoint(dest, requested, cfg, model, train, opt, scheduler):
    candidates = checkpoints(dest) if requested == "latest" else [Path(requested).resolve()]
    for path in candidates:
        if (
            path.parent == dest / "checkpoints"
            and valid_dir(path)
            and (path / "resume.pt").exists()
        ):
            break
    else:
        raise ValueError("no valid local checkpoint")
    state = load(path / "trainer.json")
    manifest = load(path / "manifest.json")
    if (
        load(path / "config.json") != cfg
        or manifest["plan"] != digest(dest / "plan.json")
        or manifest["data"] != load(dest.parent / "preflight.json")["sha256"]
    ):
        raise ValueError("checkpoint incompatible")
    from safetensors.torch import load_file

    weights = load_file(str(path / "adapter_model.safetensors"))
    peft.set_peft_model_state_dict(model, weights, adapter_name="default")
    # Local files created by this experiment only. No external imports of pickle state.
    payload = torch.load(path / "resume.pt", map_location="cpu", weights_only=False)
    opt.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    if (
        scheduler.last_epoch != state["step"]
        or not opt.param_groups[0]["lr"] == scheduler.get_last_lr()[0] == state["lr"]
    ):
        raise RuntimeError("scheduler mismatch")
    if fingerprint(train) != manifest["adapter"] or optimizer_hash(opt) != manifest["optimizer"]:
        raise RuntimeError("adapter/optimizer mismatch")
    if any(opt.state[p]["step"] != state["step"] for p in train.values()):
        raise RuntimeError("optimizer step mismatch")
    restore_rng(payload["rng"])
    rng = capture_rng()
    if (
        not all(torch.equal(rng[k], payload["rng"][k]) for k in ("torch", "cuda"))
        or rng["python"] != payload["rng"]["python"]
        or not all(
            np.array_equal(x, y) for x, y in zip(rng["numpy"], payload["rng"]["numpy"], strict=True)
        )
    ):
        raise RuntimeError("RNG mismatch")
    append(
        dest / "metrics/resume.jsonl",
        dict(
            step=state["step"],
            source=str(path),
            lr=scheduler.get_last_lr()[0],
            verified=True,
            time=time.time(),
            pid=os.getpid(),
        ),
    )
    # Preserve interrupted tails for diagnosis. Roll back the active curves to the checkpoint.
    for name in ("steps", "validation", "checkpoints"):
        file = dest / "metrics" / (name + ".jsonl")
        if not file.exists():
            continue
        kept = []
        for line in file.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                break
            if r["step"] > state["step"]:
                break
            kept.append(line)
        content = "".join(s + "\n" for s in kept)
        if content != file.read_text():
            shutil.copyfile(file, file.with_suffix(f".interrupted-{time.time_ns()}"))
            tmp = file.with_suffix(".tmp")
            tmp.write_text(content)
            tmp.replace(file)
    # An explicit rollback must not leave newer checkpoints eligible for --resume latest.
    for newer in checkpoints(dest):
        if newer.name > path.name:
            archive = dest / "archive"
            archive.mkdir(exist_ok=True)
            newer.rename(archive / (newer.name + "-" + str(time.time_ns())))
    dump(dest / "latest.json", dict(step=state["step"], path=str(path)))
    print("resumed", path, flush=True)
    return state
