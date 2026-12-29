# VeloTrack

**Count cars in a road photo, or count car passages across a line in a short video.** A self-hosted computer-vision application with local model inference, visible detection boxes and downloadable results.

![Python](https://img.shields.io/badge/Python-3.11–3.13-3776AB?style=flat-square) ![PyTorch](https://img.shields.io/badge/PyTorch-2.9.1-EE4C2C?style=flat-square) ![UI](https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=flat-square) [![MIT](https://img.shields.io/badge/License-MIT-2E8B57?style=flat-square)](LICENSE) [![CPU checks](https://github.com/efrom-K/VeloTrack/actions/workflows/check.yml/badge.svg)](https://github.com/efrom-K/VeloTrack/actions/workflows/check.yml)

[Quick start](#quick-start) · [Photo detection](#photo-detection) · [Video passages](#video-passages) · [Measured results](#measured-results) · [Tests](#tests)

## Quick start

Install Python 3.11–3.13. For video, additionally install **FFmpeg**, including `ffprobe`, and make sure both commands are on `PATH`. On macOS: `brew install ffmpeg`; Debian/Ubuntu: `sudo apt install ffmpeg`; Windows: install from [FFmpeg's official download page](https://ffmpeg.org/download.html). The Docker frontend includes FFmpeg.

```sh
git clone https://github.com/efrom-K/VeloTrack.git
cd VeloTrack
python -m venv .venv
```

Activate `.venv` (`source .venv/bin/activate` on macOS/Linux or `.\.venv\Scripts\Activate.ps1` in PowerShell):

```sh
python -m pip install -r frontend/requirements.txt
python -m streamlit run frontend/app.py --server.address=127.0.0.1 --server.maxUploadSize=16
```

Open <http://localhost:8501>. The first pretrained analysis downloads official Torchvision weights; cached models can run offline. No upload is sent to a model API. Use only a trusted local server: VeloTrack has no user authentication, and should not be exposed directly to the Internet.

### Docker (CPU)

```sh
docker compose up --build frontend
```

The default Compose UI binds the host port to loopback, persists the Torch cache and mounts optional custom weights read-only. It does not launch training. The native application uses CUDA if available, otherwise CPU. Native M2 CPU was tested; no MPS throughput claim.

## Photo detection

1. Upload a JPG or PNG up to 16 MiB and 16 megapixels.
2. Select a detector and click **Analyze photo**.
3. Adjust minimum confidence to redraw detections without repeating inference; switching model or replacing the uploaded file clears the old count.

| Detector | Use when | Default confidence |
|---|---|---:|
| Pretrained · COCO SSDLite | Lightweight general-photo baseline | .45 |
| General photos · FPN640 | Higher recall on measured ordinary photos, at higher compute/memory cost | .55 |
| Custom · VeloTrack ResNet18 | Compare a compatible, trusted original 7×7 grid checkpoint | .45 |
| Optional traffic-camera profiles | Use already available compatible camera-specific checkpoints | .35 / .25 / .55 |

Only the COCO **car** category is counted by the pretrained models (not trucks, buses or motorcycles). The original grid supports only one car per grid cell. Small cars, night scenes, rain, glare and occlusions may be missed; lowering confidence can increase false detections. Check the boxes rather than relying solely on counts.

The two official pretrained presets download approximately 13 MiB and 74 MiB of weights, respectively. Optional trusted checkpoints are **not distributed** with this repository. The following names or environment variable overrides make them available:

| Default file in `weights/` | Override | Model |
|---|---|---|
| `model_weights.pth` | `VELOTRACK_WEIGHTS` | Original ResNet18 |
| `traffic-ssdlite-v1.pth` | `VELOTRACK_TRAFFIC_WEIGHTS` | Camera SSDLite 320 |
| `traffic-mixed480-v2.pth` | `VELOTRACK_MIXED_WEIGHTS` | Camera SSDLite 480 |
| `traffic-fpn640-v1.pth` | `VELOTRACK_FPN_WEIGHTS` | Camera FPN640 (release digest verified) |

Camera profiles only appear when their local checkpoint exists. Missing or incompatible weights must not produce silently random results. Detector weights and training datasets have their own licensing terms, separate from the source code license.

## Video passages

Open **Video** in the sidebar. Upload an H.264 MP4 (maximum 30 seconds, 16 MiB, Full HD pixel area, 60 fps). Choose the detector, confidence and a vertical or horizontal counting line. Position is a percentage from the left or top, respectively. Click **Count passages**. A car must appear on both sides of the line to register a passage, so a parked car is not a passage.

- Counts are separate for each direction: left → right/right → left or top → bottom/bottom → top.
- Preview the annotated, silent MP4; download it and the CSV (`time_s,clip_track_id,direction`). Track IDs are temporary and valid only for the uploaded clip.
- Processing samples 5 fps, scales frames to at most 640×640 and uses temporary files removed at the end. Inference has a three-minute cap. This is not a live stream, license-plate reader, multi-camera tracker or surveillance identity system.
- Choose fixed-camera clips. Camera motion, missed detections, occlusion, close overlaps and vehicles crossing between sampled frames can distort counts. Synthetic positive/negative controls were verified; accuracy against annotated real traffic video has not yet been measured.

## Measured results

On the Apple M2 CPU, warmed single-photo inference/filtering/drawing (not model load, upload, decode or browser rendering) on the frozen 72-photo COCO panel:

| General detector | Car F1 | Count MAE | Median processing | Peak process RSS |
|---|---:|---:|---:|---:|
| COCO SSDLite (.45) | .169 | 1.67 | 65.6 ms | 450 MiB |
| General FPN640 (.55) | .512 | .83 | 202.9 ms | 899 MiB |

The optional camera FPN640 matched 69/130 labeled cars versus 56/130 for general FPN on 20 held-out frames from one camera, but scored lower on general photos. No new broad accuracy guarantee. Three additional calibration/tiling trials improved small-object coverage in some conditions, but excess false detections or ~4.5× latency prevented promotion. See [evaluation notes and reproduction](research/README.md); shipped thresholds stay unchanged.

To measure your own photo:

```sh
python frontend/benchmark.py --image road.jpg --detector coco_fpn --runs 30
```

## Training (optional)

The original YOLO-like 7×7 grid is separate from the pretrained viewer. Supply a permitted single-car-class dataset under `data/cars/train/images` and matching normalized YOLO files under `data/cars/train/labels`. Training requires a suitable NVIDIA Linux environment with the Container Toolkit:

```sh
docker compose --profile train run --build --rm backend
```

Checkpoints are saved under `weights/`; training, GPU throughput, actual cross-platform performance and physical mobile devices are not validated by the present smoke tests. Mobile devices can use the web UI on a trusted local network; this is not a native mobile app.

## Inside the repository

| Path | Purpose |
|---|---|
| [`frontend/app.py`](frontend/app.py) | Single-photo workflow |
| [`frontend/pages/Video.py`](frontend/pages/Video.py) | Clip workflow and results |
| [`frontend/engine.py`](frontend/engine.py) | Shared local model inference and box processing |
| [`frontend/passages.py`](frontend/passages.py) | Per-clip association and directional crossing events |
| [`frontend/video_analysis.py`](frontend/video_analysis.py) | Bounded FFmpeg decoding, annotation and CSV export |
| [`backend/src`](backend/src) | Original research model and training loop |
| [`research`](research) | Evaluation methods and aggregate findings |

## Tests

```sh
python -m unittest discover -s tests -v
python tests/smoke_ui.py
```

For browser smoke tests use Playwright, Chrome and the running local app:

```sh
python -m pip install playwright
python tests/smoke_interactive_browser.py --url http://127.0.0.1:8501 --image road.jpg
python tests/smoke_video_browser.py --url http://127.0.0.1:8501 --expect-count 0
```

The interactive photo fixture should contain detections that change with confidence. Video testing constructs a synthetic MP4 with FFmpeg; the optional `--photo`/`--crop` arguments let you make a positive crossing control from a permitted vehicle photo. Tested with desktop Chrome and 390px mobile-sized viewport. See [evaluation notes](research/README.md) for limitations.

License: [MIT](LICENSE) (source code only).
