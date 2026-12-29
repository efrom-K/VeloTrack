"""Single-image car detection. Construction and weight downloads never happen at import."""
from dataclasses import dataclass
from pathlib import Path
import os
import torch
from PIL import Image, ImageDraw, ImageOps
from torchvision.models.detection import ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights
from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_FPN_Weights, fasterrcnn_mobilenet_v3_large_fpn
from torchvision.ops import nms
from torchvision import transforms
from model import VeloTrackDetector
from traffic_fpn import input_for as fpn_input, load_checked as load_fpn_checked

PRESET = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
GRID_TRANSFORM = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                                     transforms.Normalize([.485,.456,.406],[.229,.224,.225])])

def checkpoint():
    override = os.getenv("VELOTRACK_WEIGHTS")
    return Path(override) if override else Path(__file__).resolve().parents[1] / "weights/model_weights.pth"

TRAFFIC_PROFILES = {
    # Thresholds chosen on traffic validation only; the general preset stays at .45.
    "traffic": ("VELOTRACK_TRAFFIC_WEIGHTS", "traffic-ssdlite-v1.pth", 320, .35),
    "traffic_fpn": ("VELOTRACK_FPN_WEIGHTS", "traffic-fpn640-v1.pth", 640, .55),
    "traffic480": ("VELOTRACK_MIXED_WEIGHTS", "traffic-mixed480-v2.pth", 480, .25),
}


def traffic_checkpoint(kind="traffic"):
    env, filename, _, _ = TRAFFIC_PROFILES[kind]
    override = os.getenv(env)
    return Path(override) if override else Path(__file__).resolve().parents[1] / "weights" / filename


def load(kind="coco", device="cpu"):
    if kind == "grid":
        path = checkpoint()
        if not path.is_file():
            raise FileNotFoundError("Set VELOTRACK_WEIGHTS to a trusted trained model_weights.pth.")
        model = VeloTrackDetector()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    elif kind == "coco_fpn":
        model = fasterrcnn_mobilenet_v3_large_fpn(
            weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1, min_size=640, max_size=960
        )
    elif kind == "traffic_fpn":
        path = traffic_checkpoint(kind)
        if not path.is_file():
            raise FileNotFoundError("Install the verified Traffic FPN640 checkpoint or set VELOTRACK_FPN_WEIGHTS.")
        model = load_fpn_checked(path)
    elif kind in TRAFFIC_PROFILES:
        path = traffic_checkpoint(kind)
        if not path.is_file():
            raise FileNotFoundError(f"Set {TRAFFIC_PROFILES[kind][0]} to a trusted traffic-camera checkpoint.")
        model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=len(PRESET.meta["categories"]))
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.transform.fixed_size = (TRAFFIC_PROFILES[kind][2],) * 2
    elif kind == "coco":
        model = ssdlite320_mobilenet_v3_large(weights=PRESET)
    else:
        raise ValueError(f"Unknown detector: {kind}")
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    return model.eval().to(device)

def grid_boxes(grid, size, threshold):
    w,h = size
    rows,cols = torch.where(grid[...,0] >= threshold)
    v = grid[rows,cols]
    centers = (torch.stack((cols,rows),1) + v[:,1:3]) / 7
    half = v[:,3:5] / 2
    boxes = torch.cat((centers-half, centers+half),1).clamp(0,1)*v.new_tensor([w,h,w,h])
    keep = nms(boxes, v[:,0], .4)
    return boxes[keep], v[keep,0]

@dataclass(frozen=True)
class Candidates:
    # Compact CPU-only results, never a photo or device model.
    boxes: torch.Tensor | None = None
    scores: torch.Tensor | None = None
    grid: torch.Tensor | None = None


def prepare_image(image):
    return ImageOps.exif_transpose(image).convert("RGB")


@torch.inference_mode()
def predict(image, model, kind, device="cpu"):
    """Run once on an orientation-corrected RGB photo."""
    if kind == "grid":
        return Candidates(grid=model(GRID_TRANSFORM(image)[None].to(device))[0].cpu())
    if kind in {"traffic_fpn", "coco_fpn"}:
        tensor, scale = fpn_input(image)
    else:
        tensor, scale = PRESET.transforms()(image), None
    pred = model([tensor.to(device)])[0]
    keep = pred["labels"] == PRESET.meta["categories"].index("car")
    boxes, scores = pred["boxes"][keep].cpu(), pred["scores"][keep].cpu()
    if scale is not None:
        boxes = boxes * boxes.new_tensor(scale)
    return Candidates(boxes=boxes, scores=scores)


def select_boxes(candidates, size, threshold):
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1")
    if candidates.grid is not None:
        return grid_boxes(candidates.grid, size, threshold)
    keep = candidates.scores >= threshold
    return candidates.boxes[keep], candidates.scores[keep]


def render(image, candidates, threshold):
    boxes, scores = select_boxes(candidates, image.size, threshold)
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    for box, score in zip(boxes.tolist(), scores.tolist()):
        x,y,X,Y = box
        draw.rectangle((x,y,X,Y), outline="#00b478", width=max(2,canvas.width//400))
        draw.text((x+3,max(0,y-13)), f"car {score:.0%}", fill="white", stroke_width=1, stroke_fill="black")
    return canvas, len(scores)


def detect(image, model, kind, threshold=.45, device="cpu"):
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1")
    image = prepare_image(image)
    return render(image, predict(image, model, kind, device), threshold)
