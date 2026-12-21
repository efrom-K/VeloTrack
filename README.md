# VeloTrack

**Upload a road photo and see which cars the model counted.** VeloTrack draws a box and confidence score around each detection and gives you the count for that one image. Run it on a laptop or a server; the inference process never sends your photos to a model API.

![Python](https://img.shields.io/badge/Python-3.11–3.13-3776AB?style=flat-square) ![PyTorch](https://img.shields.io/badge/PyTorch-2.9.1-EE4C2C?style=flat-square) ![UI](https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=flat-square) [![MIT](https://img.shields.io/badge/License-MIT-2E8B57?style=flat-square)](LICENSE) [![CPU checks](https://github.com/efrom-K/VeloTrack/actions/workflows/check.yml/badge.svg)](https://github.com/efrom-K/VeloTrack/actions/workflows/check.yml)

[Start locally](#run-it-locally) · [Choose a detector](#choose-a-detector) · [Performance](#measured-on-apple-m2) · [Docker & training](#docker-and-training)

## Run it locally

Install Python 3.11–3.13 and use a virtual environment. From a terminal:

```sh
git clone https://github.com/efrom-K/VeloTrack.git
cd VeloTrack
python -m venv .venv
```

Activate it with `source .venv/bin/activate` (macOS/Linux) or `.\.venv\Scripts\Activate.ps1` (Windows PowerShell). Then:

```sh
python -m pip install -r frontend/requirements.txt
python -m streamlit run frontend/app.py --server.address=127.0.0.1
```

Open **http://localhost:8501**. Leave **Pretrained · COCO SSDLite** selected, upload a JPG or PNG, then click **Analyze photo**. The first analysis downloads [official Torchvision weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html) (~13.4 MB) into the Torch cache. Later runs use the cache and can work offline. To use a network without downloads, provision that cache beforehand or supply your own trained checkpoint in custom mode.

The minimum-confidence slider controls which boxes are counted. A lower threshold may recover small or partly obscured cars, but also admits false positives. A car appearing in two photos is counted separately; this is **not** a multi-frame tracker, traffic counter or number-plate reader.

## Choose a detector

| Mode | What runs | When to choose it |
| --- | --- | --- |
| **Pretrained · COCO SSDLite** | MobileNetV3 + SSDLite, 320-pixel input, car category only; detector includes NMS | Default for a fresh clone. Trucks, motorcycles and buses are not counted as cars. |
| **Custom · VeloTrack ResNet18** | Original 224×224 model with a 7×7 detection head; overlapping boxes suppressed at 0.4 IoU | Compare your own trained checkpoints. Faster in our test, but its results depend entirely on the checkpoint. |

Custom mode reads **`weights/model_weights.pth`** from the project root or the path set in **`VELOTRACK_WEIGHTS`**. Supply a trusted compatible PyTorch state dict. No custom checkpoint or training dataset is bundled. Missing weights produce an error, never a plausible-looking count from a randomly initialized model. The frontend loads a complete checkpoint without separately downloading ImageNet backbone weights.

## Measured on Apple M2

MacBook Air M2, 8 GB unified memory, native arm64 Python 3.13.18, PyTorch 2.9.1 / Torchvision 0.24.1, CPU with up to 4 Torch threads. Same 960×536 JPEG decoded to RGB before timing. Each fresh process ran five warmups then 30 timed analyses at confidence 0.45.

| Detector | Median per photo | p95 | Peak process RSS | Boxes on fixture |
| --- | ---: | ---: | ---: | ---: |
| COCO SSDLite | 73.62 ms | 83.81 ms | 333.5 MiB | 5 |
| Original grid, local trained checkpoint | 14.50 ms | 15.12 ms | 364.5 MiB | 0 |

Times include preprocessing, forward pass, box filtering and painting the output image; they **exclude** disk decode, import, weights download/load, browser upload and rendering. Peak RSS includes importing the Python runtime and model libraries and is **not** idle UI memory. The two models disagreed on this photo: these are throughput measurements and model outputs, **not** ground truth, real-time FPS guarantees or an accuracy comparison. Use labeled photos from your actual camera before relying on counts.

Benchmark fixture (not redistributed): [Volkswagen Golf Alltrack (2020) 1X7A0289](https://commons.wikimedia.org/wiki/File:Volkswagen_Golf_Alltrack_(2020)_1X7A0289.jpg) by Alexander Migl, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), 960px rendition. To time a photo of your own:

```sh
python frontend/benchmark.py --image road.jpg --detector coco --runs 30
python frontend/benchmark.py --image road.jpg --detector grid --runs 30
```

Peak RSS is reported on macOS and Linux; Windows reports null for that metric.

## Where it runs

- **macOS:** native M2 CPU run verified. No MPS performance claim.
- **Linux / Windows:** Python server entry point and browser UI; a compatible PyTorch installation is required. CUDA is selected when available, otherwise CPU. Those host/device combinations were not benchmarked in this run.
- **Android / iPhone:** browser clients of a reachable server, not native apps or on-device inference. Desktop Chromium at 1280px and a 390px mobile-sized viewport passed the upload-to-result test. Physical phones and Safari were not tested.

The commands above intentionally listen on loopback. For a phone on your own trusted LAN, bind the native server to the host's LAN IP and visit its port 8501. The browser uploads images to that host; the app has no user authentication. Do not expose it directly to the internet. Use access controls and TLS if you provide a shared service.

## Docker and training

```sh
docker compose up --build frontend
```

Open http://localhost:8501. Default Compose serves the CPU UI, binds the published port to loopback, persists the Torch cache, and mounts optional custom weights read-only. Starting the viewer does **not** start training or require NVIDIA hardware.

Training is separate and optional. Supply your own permitted dataset under `data/cars/train/images` (JPG) and `data/cars/train/labels` (matching YOLO text filenames). Each label row is `class x_center y_center width height`, normalized. Prepare a **single car class**: the dataset loader treats every row as a car. One cell of the grid can represent only one object. Run the existing training path on a compatible Linux NVIDIA host with the NVIDIA Container Toolkit:

```sh
docker compose --profile train run --build --rm backend
```

[Training](backend/src/train.py) writes epoch and final checkpoints into `weights/`. The full training and container builds were not exercised in the M2 inference test. Dataset and external model weight rights are separate from this project's source code.

## Inside the repository

| Path | Responsibility |
| --- | --- |
| [frontend/app.py](frontend/app.py) | Upload, select a detector, set the threshold and inspect the annotated photo |
| [frontend/engine.py](frontend/engine.py) | Device-aware inference, strict weight loading, filtering and annotation |
| [frontend/model.py](frontend/model.py) | Original inference network; [training counterpart](backend/src/model.py) shares the parameter layout |
| [backend/src](backend/src) | Dataset loader, research model and training loop |
| [frontend/benchmark.py](frontend/benchmark.py) | Repeatable single-photo latency and process-memory measurement |
| [tests](tests) | Offline regression tests for thresholds, filtering, NMS, clipping and missing weights |

```sh
python -m unittest discover -s tests -v
```

The desktop/mobile-width browser smoke also exercised both detectors, drawing the boxes, and a malformed upload. Future work: evaluate precision/recall on labeled held-out scenes and validate hardware-specific deployments before making broader accuracy or performance claims.

## License

Original VeloTrack source code is released under the [MIT License](LICENSE). Third-party libraries, model weights, photos and datasets retain their own terms.
