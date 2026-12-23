"""Scene-held-out validation. Only training crops are sampled around mask pixels."""

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from ..dataset.blood_dataset import examples, write_json
from .model import UNet, select_device, tensor


def load_pairs(root, split):
    pairs = []
    for folder, key in examples(root, split):
        rgb = cv2.cvtColor(cv2.imread(str(folder / "rgb" / f"{key}.png")), cv2.COLOR_BGR2RGB)
        y = cv2.imread(str(folder / "masks" / f"{key}.png"), cv2.IMREAD_GRAYSCALE) > 0
        pairs.append((rgb, y, np.argwhere(y)))
    if not pairs or not any(len(row[2]) for row in pairs):
        raise ValueError(f"{split} 缺少有效血液帧，请增加场景数或帧数")
    return pairs


def crops(pairs, rng, batch, side):
    images, masks = [], []
    for i in rng.integers(len(pairs), size=batch):
        rgb, mask, pixels = pairs[i]
        h, w = mask.shape
        if len(pixels) and rng.random() < 0.85:
            y, x = pixels[rng.integers(len(pixels))]
            y = int(np.clip(y - rng.integers(side), 0, h - side))
            x = int(np.clip(x - rng.integers(side), 0, w - side))
        else:
            y, x = rng.integers(h - side + 1), rng.integers(w - side + 1)
        region = np.s_[y : y + side, x : x + side]
        k = int(rng.integers(4))
        images.append(np.rot90(rgb[region], k))
        masks.append(np.rot90(mask[region], k))
    return np.stack(images), np.stack(masks)


@torch.inference_mode()
def validate(net, data, device):
    net.eval()
    probs, truth = [], []
    for start in range(0, len(data), 4):
        subset = data[start : start + 4]
        x = tensor(np.stack([p[0] for p in subset]), device)
        probs.append(net(x).sigmoid().flatten())
        truth.append(torch.as_tensor(np.stack([p[1] for p in subset]), device=device).flatten())
    probs, truth = torch.cat(probs), torch.cat(truth)
    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    denom = truth.sum()
    scores = []
    for threshold in thresholds:
        pred = probs >= threshold
        scores.append(float(2 * (pred & truth).sum() / (pred.sum() + denom)))
    idx = int(np.argmax(scores))
    return scores[idx], thresholds[idx]


def train(root, checkpoint, *, epochs=32, batch=24, seed=42, device="auto"):
    if epochs <= 0 or batch <= 0:
        raise ValueError("epochs 和 batch 必须为正")
    root, checkpoint = Path(root), Path(checkpoint)
    splits = [set((root / f"{s}.txt").read_text().splitlines()) for s in ("train", "val", "test")]
    if sum(map(len, splits)) != len(set.union(*splits)):
        raise ValueError("训练、验证和测试场景有重叠")
    checkpoint.parent.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    device = select_device(device)
    train_data, val_data = load_pairs(root, "train"), load_pairs(root, "val")
    side = min(160, *train_data[0][1].shape)
    net = UNet().to(device, memory_format=torch.channels_last)
    optim = torch.optim.AdamW(net.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, epochs, eta_min=0.00015)
    history = []
    best = -1.0
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for epoch in range(1, epochs + 1):
        net.train()
        losses = []
        for _ in range(max(12, 2 * len(train_data) // batch)):
            rgb, y = crops(train_data, rng, batch, side)
            x = tensor(rgb, device)
            target = torch.as_tensor(y, device=device, dtype=torch.float32)
            # Mild brightness augmentation. Keep small, saturated regions sharp.
            x = (
                (x + 1) * torch.empty((batch, 1, 1, 1), device=device).uniform_(0.92, 1.08) - 1
            ).clamp(-1, 1)
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp, dtype=torch.bfloat16):
                logits = net(x)
            logits = logits.float()
            prob = logits.sigmoid()
            dice_loss = 1 - (2 * (prob * target).sum() + 1) / (prob.sum() + target.sum() + 1)
            loss = F.binary_cross_entropy_with_logits(logits, target) + dice_loss
            loss.backward()
            optim.step()
            losses.append(loss.detach())
        schedule.step()
        score, threshold = validate(net, val_data, device)
        history.append(
            dict(
                epoch=epoch,
                loss=float(torch.stack(losses).mean()),
                val_dice=score,
                threshold=threshold,
            )
        )
        print(history[-1], flush=True)
        if score > best:
            best = score
            torch.save(
                dict(
                    model=net.state_dict(),
                    width=16,
                    threshold=threshold,
                    seed=seed,
                    epoch=epoch,
                    val_dice=best,
                ),
                checkpoint,
            )
        write_json(checkpoint.with_suffix(".json"), history)
    return best
