"""Offline loader and preprocessing for the measured, optional camera FPN checkpoint."""

import hashlib

from PIL import Image
import torch
from torch import nn
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.ops import FrozenBatchNorm2d
from torchvision.transforms.functional import pil_to_tensor

CHECKPOINT_SHA256 = "8e78182f70fc6d836aa95c37e6f4f78003b60cb3fad872c3f8fd37a6911e464e"


def _frozen_backbone(module):
    # TorchVision builds its COCO MobileNet with FrozenBatchNorm2d, whereas
    # weights=None uses BatchNorm2d. Reproduce the former *without* downloading
    # an unrelated baseline; the checkpoint provides all weights and statistics.
    for key, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            setattr(module, key, FrozenBatchNorm2d(child.num_features))
        else:
            _frozen_backbone(child)


def load_checked(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != CHECKPOINT_SHA256:
            raise ValueError(
                "Bad Traffic FPN640 checkpoint: SHA-256 does not match the tested v1 release."
            )
        f.seek(0)
        state = torch.load(f, map_location="cpu", weights_only=True)
    net = fasterrcnn_mobilenet_v3_large_fpn(
        weights=None, weights_backbone=None, num_classes=91, min_size=640, max_size=960
    )
    _frozen_backbone(net.backbone.body)
    net.load_state_dict(state, strict=True)
    return net.eval()


def input_for(image):
    small = image.copy()
    small.thumbnail((1200, 1000), Image.Resampling.BILINEAR)
    w, h = image.size
    sw, sh = small.size
    return pil_to_tensor(small).to(dtype=torch.float32).div_(255), (
        w / sw,
        h / sh,
        w / sw,
        h / sh,
    )
