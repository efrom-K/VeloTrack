"""Single-image car detection. Construction and weight downloads never happen at import."""
from pathlib import Path
import os
import torch
from PIL import Image, ImageDraw, ImageOps
from torchvision.models.detection import ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights
from torchvision.ops import nms
from torchvision import transforms
from model import VeloTrackDetector

PRESET = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
GRID_TRANSFORM = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                                     transforms.Normalize([.485,.456,.406],[.229,.224,.225])])

def checkpoint():
    override = os.getenv("VELOTRACK_WEIGHTS")
    return Path(override) if override else Path(__file__).resolve().parents[1] / "weights/model_weights.pth"

def load(kind="coco", device="cpu"):
    if kind == "grid":
        path = checkpoint()
        if not path.is_file():
            raise FileNotFoundError("Set VELOTRACK_WEIGHTS to a trusted trained model_weights.pth.")
        model = VeloTrackDetector()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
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

@torch.inference_mode()
def detect(image, model, kind, threshold=.45, device="cpu"):
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1")
    image = ImageOps.exif_transpose(image).convert("RGB")
    if kind == "grid":
        grid = model(GRID_TRANSFORM(image)[None].to(device))[0].cpu()
        boxes,scores = grid_boxes(grid, image.size, threshold)
    else:
        pred = model([PRESET.transforms()(image).to(device)])[0]
        keep = (pred["labels"] == PRESET.meta["categories"].index("car")) & (pred["scores"] >= threshold)
        boxes,scores = pred["boxes"][keep].cpu(),pred["scores"][keep].cpu()
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    for box, score in zip(boxes.tolist(), scores.tolist()):
        x,y,X,Y = box
        draw.rectangle((x,y,X,Y), outline="#00b478", width=max(2,canvas.width//400))
        draw.text((x+3,max(0,y-13)), f"car {score:.0%}", fill="white", stroke_width=1, stroke_fill="black")
    return canvas, len(scores)
