"""Convert the pinned MONAI endoscopic_tool_segmentation weights to ONNX for local CPU use."""

from pathlib import Path
import hashlib
import sys

import torch
from monai.networks.nets import FlexibleUNet

checkpoint, destination = map(Path, sys.argv[1:])
sha256 = "1a24d5f1d30a44474e8bb87abb62f289add2c40a291eac67138242679e928729"
if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != sha256:
    raise ValueError("器械模型校验失败")
torch.set_num_threads(3)
model = FlexibleUNet(
    in_channels=3,
    out_channels=2,
    backbone="efficientnet-b2",
    spatial_dims=2,
    pretrained=False,
    pre_conv=None,
    is_pad=False,
)
model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
model.eval()
torch.onnx.export(
    model,
    torch.zeros(1, 3, 736, 480),
    str(destination),
    input_names=["rgb"],
    output_names=["logits"],
    opset_version=17,
    dynamo=False,
)
