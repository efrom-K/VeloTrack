# Photo detector evaluation — December 2026

The stable application uses the existing general and optional camera presets. The experiments below do not change defaults or include new model weights. All results are car-only: a detection matches at most one label (score descending, IoU ≥ .50), F1 uses micro totals, count MAE averages absolute per-frame count errors. Relative small boxes occupy <0.003 of image area; this is **not** COCO's small-object definition.

## Controls and outcomes

Experiments used the [AAU RainSnow Traffic Surveillance Dataset](https://vbn.aau.dk/en/datasets/aau-rainsnow-traffic-surveillance-dataset/) (Bahnsen and Moeslund, 2018), a previously frozen [COCO val2017](https://cocodataset.org/#download) photo sample and the [Car Detection and Tracking Dataset](https://www.kaggle.com/datasets/amitkumargurjar/car-detection-and-tracking-dataset) (one video, not independent camera samples). AAU annotation licenses and image source terms must be respected independently from source-code licensing; the RGB annotations declare CC BY-SA 4.0, while the Kaggle dataset metadata declares CC BY 4.0. No images, weights, dataset manifests, personal identifiers or private notebook outputs are redistributed.

Each AAU trial selected a threshold exclusively on Ostre validation frames plus a predesignated temporal validation segment from the legacy single-camera set. Test frames came from Hjorringvej/Ringvej with different IDs; earlier train/val/test AAU IDs and malformed-label frames were excluded. Exact hash duplication across new panels was checked. These sites were present in earlier research; new images are not an independent new camera domain. Frozen COCO and legacy road panels were regression controls only. Candidate configurations were locked before acquisition of the respective new 42-frame test sample.

| Trial | Fresh AAU F1 | Count MAE | False positives | Small TP |
|---|---:|---:|---:|---:|
| General FPN calibration (.55→.55) | Hjorring .497/.497; Ringvej .314/.314 | unchanged | unchanged | 9/88→9/88 |
| Camera FPN confidence .55→.50 | Hjorring .529/.544; Ringvej .320/.320 | Hjorring 2.88/2.62; Ringvej 1.67/1.67 | 15→18 | 6/88→8/88 |
| General FPN, full frame + 4 tiles | .498/.512 | 2.55/2.05 | 21→45 | 8/94→14/94 |
| General FPN, two-tile agreement | .468/.481 | 2.64/2.48 | 24→29 | 10/109→12/109 |

The COCO SSDLite threshold challenger .45→.30 improved count MAE on the earlier COCO panel 1.67→1.43 but increased false positives 9→21, with no small-car gain on the fresh AAU test cameras. Tiling improved small-car recall on the fresh test, but false detections grew excessively. Two-tile agreement reduced that growth, but found only two additional small cars while approximately quadrupling median inference time (207–230ms baseline, 944–992ms consensus, warmed M2 CPU, excluding decode and UI). **No new preset is promoted.** These are exploratory measurements, not guaranteed performance or fresh independent population estimates.

## Reproduce the evaluation method on your own labelled panels

Use a JSON manifest per split, with image paths relative to that manifest and normalized orientation-corrected XYXY boxes:

```json
[{"site":"camera-a", "image":"images/frame.jpg", "boxes":[[0.10,0.20,0.22,0.35]]}]
```

Keep validation and test camera sites disjoint. Reserve regression contexts separately if a historical single-camera dataset must use temporal guard bands. If labels are incomplete (e.g. stationary cars omitted), treat results as annotation agreement rather than independent real-world truth. No training is required by the evaluation tool; provision trusted weights via the normal application options. Use the same frozen manifest and protocol for each comparison. The exact local historical manifests are not distributed, so the commands reproduce the method rather than claiming bit-identical counts without the original privately maintained split.

```sh
python research/evaluate.py --validation validation.json --test test.json --method threshold --model coco_fpn
python research/evaluate.py --validation validation.json --test test.json --method tiled --model coco_fpn
python research/evaluate.py --validation validation.json --test test.json --method consensus --model coco_fpn
```

Use `--regression regression.json` for separately labelled historical checks, and redirect standard output to a JSON report. The evaluation validates all label boxes, validates cross-split hash uniqueness and never chooses a threshold using test images. Threshold grid .20/.30/.40/.45/.50/.55/.60/.70/.80 for calibration; tiled/consensus use .45/.55/.65/.75/.85/.95. Fixed tiling: one full frame at confidence .55 plus up to four tiles of 60% width and height, 20% overlap, small/medium proposals only (<.015 area), 1.5% internal-edge rejection, baseline boxes retained and duplicate tile boxes suppressed at IoU .45. Consensus additionally requires two distinct tile views above candidate threshold. The public evaluator uses equal-site mean validation F1 and validation false-positive/count-error gates; all test results are evaluated at the frozen selection. A candidate with no eligible threshold is rejected. Next research should use genuinely unseen licensed labelled cameras and focus on small-object resolution and false alarms.
