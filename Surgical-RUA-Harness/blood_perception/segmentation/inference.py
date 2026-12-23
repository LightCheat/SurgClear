from pathlib import Path

import numpy as np
import torch

from .model import UNet, select_device, tensor
from .postprocess import connected_regions


class BloodSegmenter:
    def __init__(self, checkpoint, device="auto", *, min_pixels=12, threshold=None):
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(f"找不到 {checkpoint}，请先运行 main.py train")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.device = select_device(device)
        self.net = UNet(payload["width"])
        self.net.load_state_dict(payload["model"])
        self.net.to(self.device, memory_format=torch.channels_last).eval()
        self.min_pixels = min_pixels
        self.threshold = payload["threshold"] if threshold is None else threshold

    @torch.inference_mode()
    def predict(self, rgb):
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or min(rgb.shape[:2]) < 8:
            raise ValueError("需要 RGB uint8 图像，宽高至少 8 像素")
        x = tensor(np.array(rgb, copy=True)[None], self.device)
        probability = self.net(x)[0].sigmoid().cpu().numpy()
        return connected_regions(probability, self.threshold, self.min_pixels)
