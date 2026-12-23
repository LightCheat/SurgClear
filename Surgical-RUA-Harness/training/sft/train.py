"""Single-process local SFT worker, launched by v0_control. No simulation imports."""

import argparse
import math
import os
import signal
import sys
import time
import traceback
from pathlib import Path

import pynvml as nv
from torch.utils.tensorboard import SummaryWriter

from .v0_data import DATA, KINDS, Encoder, config, dump, hashes, load, plans, rows
from .v0_model import bnb, build, examples, fingerprint, loss_sum, torch
from .v0_store import (
    adapter,
    append,
    capture_rng,
    free,
    load_checkpoint,
    restore_rng,
    save,
)


def schedule(t, total, warm):
    if t < warm:
        return (t + 1) / warm
    return 0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, total - warm)))


def groups(order, accum):
    return [order[i : i + accum] for i in range(0, len(order), accum)]


def total_labels(items):
    return sum(x["layout"]["label_end"] - x["layout"]["label_start"] for x in items)


def gpu():
    h = nv.nvmlDeviceGetHandleByIndex(0)
    return dict(
        allocated_gib=torch.cuda.memory_allocated() / 2**30,
        reserved_gib=torch.cuda.memory_reserved() / 2**30,
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        gpu_percent=nv.nvmlDeviceGetUtilizationRates(h).gpu,
        temp_c=nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU),
        power_w=nv.nvmlDeviceGetPowerUsage(h) / 1000,
    )


def evaluate(model, encoder, data, indices, progress):
    start = time.monotonic()
    model.eval()
    stats = {k: dict(n=0, labels=0, total_loss=0.0) for k in [*KINDS, "all"]}
    try:
        with torch.no_grad():
            for n, index in enumerate(indices, 1):
                row = data[index]
                try:
                    loss, count = loss_sum(model, encoder.batch(row), False)
                    value = float(loss)
                    if not math.isfinite(value) or count != total_labels([row]):
                        raise ValueError("invalid validation loss")
                except Exception as e:
                    raise RuntimeError(f"validation sample {row['id']} {row['layout']}") from e
                for k in (row["kind"], "all"):
                    x = stats[k]
                    x["n"] += 1
                    x["labels"] += count
                    x["total_loss"] += value
                if n % 25 == 0:
                    progress(n, len(indices))
        for x in stats.values():
            x["loss"] = x["total_loss"] / x["labels"]
    finally:
        model.train()
        model.get_base_model().model.visual.eval()
    return dict(scores=stats, seconds=time.monotonic() - start)


class Worker:
    def __init__(self, run, mode, restart):
        self.run = run
        self.dest = run / mode
        self.mode = mode
        self.smoke = mode == "sft_smoke"
        self.restart = restart
        self.step = 0
        self.stopping = False
        self.current = None
        self.pending_rng = None
        self.event = "starting"
        self.epoch = 1
        self.total = None
        self.start = time.monotonic()
        self.previous_time = 0.0
        self.s = {}
        self.cfg = config(mode)
        for name in ("checkpoints", "metrics", "reports", "examples", "tensorboard", "logs"):
            (self.dest / name).mkdir(exist_ok=True, parents=True)
        self.log = self.dest / "metrics"
        signal.signal(signal.SIGTERM, self.request_stop)
        signal.signal(signal.SIGINT, self.request_stop)

    def request_stop(self, *_):
        self.stopping = True

    def elapsed(self):
        return self.previous_time + time.monotonic() - self.start

    def status(self, phase, **kw):
        self.event = phase
        s = self.s
        values = dict(
            phase=phase,
            mode=self.mode,
            pid=os.getpid(),
            time=time.time(),
            step=self.step,
            total=self.total,
            epoch=self.epoch,
            epochs=self.cfg["epochs"],
            elapsed_s=self.elapsed(),
            last_loss=s.get("loss"),
            last_val=s.get("val"),
            best=s.get("best"),
            lr=s.get("lr"),
            eta_s=s.get("eta"),
            free_gib=free(self.dest),
            **kw,
        )
        dump(self.dest / "status.json", values)
        dump(self.run / "status.json", values)

    def tb(self, prefix, record):
        for k, v in record.items():
            if isinstance(v, (int, float)) and k not in ("step", "epoch", "time"):
                self.writer.add_scalar(f"{prefix}/{k}", v, self.step)

    def init(self):
        cfg = self.cfg
        nv.nvmlInit()
        self.status("loading")
        pre = load(self.run / "preflight.json")
        if not pre["verified"] or hashes() != pre["sha256"]:
            raise ValueError("preflight stale")
        self.data = list(rows(DATA / "train.jsonl"))
        self.val = list(rows(DATA / "validation.jsonl"))
        self.plan = plans(self.data, self.val, cfg)
        self.schedule = [groups(x, cfg["accumulate"]) for x in self.plan["epochs"]]
        self.per = len(self.schedule[0])
        self.total = self.per * cfg["epochs"]
        if self.smoke:
            visits = [self.data[i] for i in self.plan["epochs"][0]]
            if (
                len(visits) != 800
                or set(x["kind"] for x in visits) != set(KINDS)
                or {r["layout"]["images"] for r in visits} != {0, 1, 2}
            ):
                raise ValueError("smoke sample coverage")
        else:
            for order in self.plan["epochs"]:
                if sorted(order) != list(range(8795)):
                    raise ValueError("non-natural sampling")
            if not load(self.run / "sft_smoke/pass.json")["passed"]:
                raise ValueError("missing smoke gate")
        for filename, content in [("plan.json", self.plan), ("config.json", cfg)]:
            path = self.dest / filename
            if path.exists() and load(path) != content:
                raise ValueError("changed configuration")
            if not path.exists():
                dump(path, content)
        self.encoder = Encoder(DATA)
        torch.cuda.reset_peak_memory_stats()
        self.model, self.trainable, self.frozen = build(cfg, self.dest)
        if (
            not self.smoke
            and load(self.dest / "model.json")["adapter_initial_sha256"]
            != load(self.run / "sft_smoke/model.json")["adapter_initial_sha256"]
        ):
            raise ValueError("not a clean initialization")
        if cfg["scheduler"] != "cosine" or cfg["optimizer"] != "PagedAdamW8bit":
            raise ValueError("optimizer configuration")
        self.optimizer = bnb.optim.PagedAdamW8bit(
            self.trainable.values(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
        )
        warm = max(1, math.ceil(self.total * cfg["warmup_ratio"]))
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: schedule(step, self.total, warm)
        )
        self.s = dict(
            step=0,
            train_s=0.0,
            visits=0,
            labels=0,
            tokens=0,
            train_loss_sum=0.0,
            eval_s=0.0,
            generation_s=0.0,
            epochs=[],
            peak_allocated=0.0,
            peak_reserved=0.0,
            changes=False,
            lr=self.optimizer.param_groups[0]["lr"],
            elapsed_s=0.0,
            best=None,
            epoch_data=None,
        )
        if self.restart:
            self.s = load_checkpoint(
                self.dest,
                self.restart,
                cfg,
                self.model,
                self.trainable,
                self.optimizer,
                self.scheduler,
            )
            self.step = self.s["step"]
            self.previous_time = self.s["elapsed_s"]
        elif (
            self.optimizer.state
            or self.scheduler.last_epoch != 0
            or (self.log / "steps.jsonl").exists()
        ):
            raise RuntimeError("a new run must start from step zero")
        append(
            self.log / "starts.jsonl",
            dict(
                pid=os.getpid(),
                time=time.time(),
                step=self.step,
                resume=self.restart,
                lr=self.optimizer.param_groups[0]["lr"],
                optimizer_states=len(self.optimizer.state),
                scheduler_step=self.scheduler.last_epoch,
                adapter_initial_sha256=load(self.dest / "model.json")["adapter_initial_sha256"],
            ),
        )
        self.writer = SummaryWriter(
            str(self.dest / "tensorboard"),
            purge_step=self.step + 1 if self.restart else None,
            flush_secs=10,
        )
        self.status("ready", **gpu())
        print(
            self.mode,
            "initial step",
            self.step,
            "total",
            self.total,
            "per epoch",
            self.per,
            "warmup",
            warm,
            flush=True,
        )

    def checkpoint(self):
        self.s["elapsed_s"] = self.elapsed()
        self.writer.flush()
        self.status("saving", **gpu())
        info = save(
            self.dest, self.cfg, self.s, self.model, self.trainable, self.optimizer, self.scheduler
        )
        self.s["save_estimate"] = info["seconds"]
        self.s["ckpt_bytes"] = info["bytes"]

    def estimate(self):
        s = self.s
        remaining = self.total - self.step
        train = s["train_s"] / max(self.step, 1)
        eval_t = s.get("eval_per_sample", train / self.cfg["accumulate"] * 0.32)
        future = range(self.step + 1, self.total + 1)
        eval_n = sum(
            (len(self.val) if t % self.per == 0 and not self.smoke else len(self.plan["subset"]))
            for t in future
            if t % self.cfg["eval_steps"] == 0 or t % self.per == 0
        )
        saves = sum(1 for t in future if t % self.cfg["save_steps"] == 0 or t % self.per == 0)
        return (
            remaining * train
            + eval_n * eval_t
            + saves * s.get("save_estimate", 1.0)
            + (self.cfg["epochs"] - self.step // self.per) * s.get("generation_estimate", 0.0)
        )

    def update(self, indices):
        s = self.s
        stats = s["epoch_data"]
        start = time.monotonic()
        self.pending_rng = capture_rng()
        batch = [self.data[i] for i in indices]
        denominator = total_labels(batch)
        self.optimizer.zero_grad(set_to_none=True)
        sums = []
        records = []
        images = 0
        for row in batch:
            t = time.monotonic()
            self.current = dict(
                id=row["id"], layout=row["layout"], epoch=self.epoch, update=self.step + 1
            )
            loss, n = loss_sum(self.model, self.encoder.batch(row), True)
            if not torch.isfinite(loss) or n != total_labels([row]):
                raise FloatingPointError("invalid loss")
            (loss / denominator).backward()
            value = float(loss.detach())
            sums.append(value)
            torch.cuda.synchronize()
            records.append(
                dict(
                    id=row["id"],
                    kind=row["kind"],
                    duration_s=time.monotonic() - t,
                    loss_sum=value,
                    **row["layout"],
                )
            )
            images += row["layout"]["images"]
            del loss
        if any(p.grad is not None for p in self.frozen.values()) or any(
            p.grad is None for p in self.trainable.values()
        ):
            raise RuntimeError("wrong gradient scope")
        norm = float(
            torch.nn.utils.clip_grad_norm_(
                self.trainable.values(), self.cfg["max_grad_norm"], error_if_nonfinite=True
            )
        )
        lr = self.optimizer.param_groups[0]["lr"]
        # From here on a failed optimizer call could have partially changed the weights.
        self.pending_rng = None
        self.optimizer.step()
        self.scheduler.step()
        torch.cuda.synchronize()
        duration = time.monotonic() - start
        self.step += 1
        if self.step == 1:
            s["changes"] = (
                fingerprint(self.trainable)
                != load(self.dest / "model.json")["adapter_initial_sha256"]
            )
            if not s["changes"] or norm <= 0:
                raise ValueError("LoRA not updated")
        if self.scheduler.last_epoch != self.step:
            raise RuntimeError("step mismatch")
        count = len(batch)
        tokens = sum(r["tokens"] for r in records)
        total = sum(sums)
        mem = gpu()
        for a in [stats, s]:
            a["visits"] += count
            a["labels"] += denominator
            a["tokens"] += tokens
            a["train_s"] += duration
            a["train_loss_sum"] += total
            a["peak_allocated"] = max(a["peak_allocated"], mem["peak_allocated_gib"])
            a["peak_reserved"] = max(a["peak_reserved"], mem["peak_reserved_gib"])
        for r in batch:
            stats["counts"][r["kind"]] += 1
        s.update(step=self.step, loss=total / denominator, lr=self.optimizer.param_groups[0]["lr"])
        s["eta"] = self.estimate()
        record = dict(
            epoch=self.epoch,
            step=self.step,
            time=time.time(),
            elapsed_s=self.elapsed(),
            loss=s["loss"],
            loss_sum=total,
            lr=lr,
            next_lr=s["lr"],
            grad_norm=norm,
            input_tokens=tokens,
            supervised_tokens=denominator,
            mean_length=tokens / count,
            images=images,
            visits=count,
            seconds=duration,
            micro_s=sum(r["duration_s"] for r in records) / count,
            samples_s=count / duration,
            tokens_s=tokens / duration,
            free_gib=free(self.dest),
            eta_s=s["eta"],
            micro=records,
            **mem,
        )
        append(self.log / "steps.jsonl", record)
        self.tb("train", record)
        self.status("training", **mem)
        if self.step % self.cfg["log_steps"] == 0 or self.step == 1:
            self.writer.flush()
            print(
                self.mode,
                self.epoch,
                self.step,
                self.total,
                f"loss {s['loss']:.5f} norm {norm:.4f} lr {lr:.3g} {duration:.2f}s {mem['temp_c']}C ETA {s['eta'] / 3600:.2f}h",
                flush=True,
            )
        self.current = None

    def validate(self, full):
        indices = range(len(self.val)) if full else self.plan["subset"]
        kind = "full" if full else "subset"

        def report(i, n):
            self.status("validation_" + kind, processed=i, expected=n, **gpu())

        report(0, len(indices))
        result = evaluate(self.model, self.encoder, self.val, indices, report)
        rec = dict(epoch=self.epoch, step=self.step, kind=kind, **result)
        append(self.log / "validation.jsonl", rec)
        for k, v in result["scores"].items():
            self.writer.add_scalar(f"validation_{kind}/{k}", v["loss"], self.step)
        s = self.s
        s["val"] = dict(kind=kind, loss=result["scores"]["all"]["loss"], step=self.step)
        s["eval_s"] += result["seconds"]
        s["eval_per_sample"] = result["seconds"] / len(indices)
        print("validation", rec, flush=True)
        return rec

    def end_epoch(self, rec):
        s = self.s
        epoch = s["epoch_data"]
        if not self.smoke:
            expected = load(self.run / "preflight.json")["splits"]["train"]
            for key in ("counts", "labels", "tokens"):
                if epoch[key] != expected[key]:
                    raise ValueError("incomplete epoch: " + key)
            if epoch["visits"] != expected["n"] or rec["scores"]["all"]["n"] != len(self.val):
                raise ValueError("wrong sample count")
        self.status("generating", **gpu())
        t = time.monotonic()
        out = examples(self.model, self.encoder, self.val, self.plan["generation"], self.cfg)
        self.model.train()
        self.model.get_base_model().model.visual.eval()
        dump(self.dest / f"examples/epoch_{self.epoch}.json", out)
        epoch.update(
            epoch=self.epoch,
            step=self.step,
            loss=epoch["train_loss_sum"] / epoch["labels"],
            validation=rec,
            generation_s=time.monotonic() - t,
            valid_generated=sum(x["output"]["valid"] for x in out),
            generated=len(out),
        )
        s["generation_s"] += epoch["generation_s"]
        s["generation_estimate"] = epoch["generation_s"]
        if not self.smoke:
            info = dict(
                epoch=self.epoch,
                step=self.step,
                full_validation=rec["scores"]["all"]["loss"],
                base=str(self.model.config.name_or_path),
            )
            adapter(self.model, self.dest / f"epoch_{self.epoch}", info)
            if not s["best"] or info["full_validation"] < s["best"]["full_validation"]:
                adapter(self.model, self.dest / "best", info)
                s["best"] = info
            if self.step == self.total:
                adapter(self.model, self.dest / "final", info)
        mem = gpu()
        for stats in [s, epoch]:
            for field in ("peak_allocated", "peak_reserved"):
                stats[field] = max(stats[field], mem[field + "_gib"])
        epoch["end_elapsed_s"] = self.elapsed()
        s["epochs"].append(epoch)
        dump(self.dest / f"metrics/epoch_{self.epoch}.json", epoch)
        s["epoch_data"] = None

    def run_all(self):
        self.init()
        cfg = self.cfg
        while self.step < self.total:
            epoch, offset = divmod(self.step, self.per)
            self.epoch = epoch + 1
            if self.s["epoch_data"] is None:
                torch.cuda.reset_peak_memory_stats()
                self.s["epoch_data"] = dict(
                    visits=0,
                    labels=0,
                    tokens=0,
                    train_s=0.0,
                    train_loss_sum=0.0,
                    peak_allocated=0.0,
                    peak_reserved=0.0,
                    counts={k: 0 for k in KINDS},
                    start_elapsed_s=self.elapsed(),
                )
            self.update(self.schedule[epoch][offset])
            epoch_end = self.step % self.per == 0
            if self.step % cfg["eval_steps"] == 0 or epoch_end:
                rec = self.validate(epoch_end and not self.smoke)
                if epoch_end:
                    self.end_epoch(rec)
            stopping = (
                self.stopping
                or (self.run / "STOP").exists()
                or free(self.dest)
                < cfg["disk_reserve_gib"] + self.s.get("ckpt_bytes", 0) * 4 / 2**30
            )
            if (
                self.step % cfg["save_steps"] == 0
                or epoch_end
                or stopping
                or (not self.smoke and self.step == 1)
            ):
                self.checkpoint()
            if stopping and self.step < self.total:
                self.writer.close()
                self.status("paused", **gpu())
                return 75
            if self.smoke and self.step == cfg["restart_step"]:
                self.writer.close()
                self.status("restart_test")
                return 50
        self.s["elapsed_s"] = self.elapsed()
        self.writer.close()
        dump(self.dest / "summary.json", self.s)
        self.status("worker_complete", **gpu())
        return 0


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("run", type=Path)
    arg.add_argument("mode", choices=["sft_v0", "sft_smoke"])
    arg.add_argument("--resume")
    a = arg.parse_args()
    w = Worker(a.run.resolve(), a.mode, a.resume)
    try:
        return w.run_all()
    except Exception as exc:
        traceback.print_exc()
        if (
            w.pending_rng is not None
            and w.step > 0
            and not (w.dest / "checkpoints" / f"step-{w.step:08d}").exists()
        ):
            # A failed accumulation can safely retry every row in its group.
            try:
                w.optimizer.zero_grad(set_to_none=True)
                restore_rng(w.pending_rng)
                w.checkpoint()
            except Exception:
                traceback.print_exc()
        append(
            w.log / "errors.jsonl",
            dict(
                error=repr(exc),
                traceback=traceback.format_exc(),
                step=w.step,
                current=w.current,
                phase=w.event,
                time=time.time(),
            ),
        )
        w.status("error", error=str(exc), current=w.current)
        raise


if __name__ == "__main__":
    sys.exit(main())
