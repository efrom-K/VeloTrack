"""Evaluate frozen photo methods; never train or tune on the test manifest."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time

import torch
from PIL import Image
from torchvision.ops import box_iou, nms

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'frontend'))
from engine import load, predict, prepare_image

BASE = {'coco': .45, 'coco_fpn': .55, 'traffic_fpn': .55}
SIZES = ('small', 'medium', 'large')


def read_manifest(path):
    records, hashes = [], set()
    for row in json.loads(path.read_text(encoding='utf-8')):
        site, name, boxes = row['site'], row['image'], row['boxes']
        if not isinstance(site, str) or not site.strip() or not isinstance(boxes, list):
            raise ValueError('Invalid manifest row')
        for b in boxes:
            if len(b) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in b):
                raise ValueError('Expected finite normalized XYXY labels')
            if not (0 <= b[0] < b[2] <= 1 and 0 <= b[1] < b[3] <= 1):
                raise ValueError('Invalid normalized XYXY label')
        p = path.parent / name
        with p.open('rb') as f:
            h = hashlib.file_digest(f, 'sha256').hexdigest()
        if h in hashes:
            raise ValueError('Duplicate images inside a split')
        hashes.add(h)
        records.append((site, p, boxes))
    if not records:
        raise ValueError('Empty manifest')
    return records, hashes


def tiled_proposals(im, model):
    W, H = im.size
    tw, th = max(1, math.ceil(.6 * W)), max(1, math.ceil(.6 * H))
    boxes, scores, groups = [], [], []
    for idx, (x, y) in enumerate(sorted({(x, y) for x in (0, W-tw) for y in (0, H-th)})):
        c = predict(im.crop((x, y, x+tw, y+th)), model, 'coco_fpn')
        b = c.boxes
        if not len(b):
            continue
        keep = (b[:, 2]-b[:, 0]) * (b[:, 3]-b[:, 1]) / (W*H) < .015
        if x: keep &= b[:, 0] > .015*tw
        if y: keep &= b[:, 1] > .015*th
        if x+tw < W: keep &= b[:, 2] < .985*tw
        if y+th < H: keep &= b[:, 3] < .985*th
        boxes.append(b[keep] + b.new_tensor([x, y, x, y]))
        scores.append(c.scores[keep])
        groups.append(torch.full((int(keep.sum()),), idx, dtype=torch.long))
    return (torch.cat(boxes), torch.cat(scores), torch.cat(groups)) if boxes else (
        torch.empty((0, 4)), torch.empty(0), torch.empty(0, dtype=torch.long))


def supplemental(base_boxes, base_scores, boxes, scores, groups, threshold, consensus):
    keep = scores >= threshold
    boxes, scores, groups = boxes[keep], scores[keep], groups[keep]
    if consensus and len(boxes):
        matched = ((box_iou(boxes, boxes) >= .45) & (groups[:, None] != groups[None, :])).any(1)
        boxes, scores = boxes[matched], scores[matched]
    if len(base_boxes) and len(boxes):
        distinct = box_iou(boxes, base_boxes).amax(1) < .45
        boxes, scores = boxes[distinct], scores[distinct]
    keep = nms(boxes, scores, .45)
    return torch.cat((base_boxes, boxes[keep])), torch.cat((base_scores, scores[keep]))


def match(site, boxes, scores, gt, sizes):
    order = scores.argsort(descending=True)
    ious = box_iou(boxes[order], gt)
    used = set()
    for values in ious.tolist():
        choices = [(v, i) for i, v in enumerate(values) if i not in used and v >= .5]
        if choices:
            used.add(max(choices)[1])
    return (site, len(scores), sizes, used)


def metrics(rows):
    tp = sum(len(r[3]) for r in rows)
    fp = sum(r[1]-len(r[3]) for r in rows)
    fn = sum(len(r[2])-len(r[3]) for r in rows)
    by_size = {s: [0, 0] for s in SIZES}
    for _, _, sizes, used in rows:
        for i, sz in enumerate(sizes):
            by_size[sz][0] += int(i in used)
            by_size[sz][1] += 1
    return {'n': len(rows), 'tp': tp, 'fp': fp, 'fn': fn,
            'precision': tp/max(1,tp+fp), 'recall': tp/max(1,tp+fn),
            'f1': 2*tp/max(1,2*tp+fp+fn),
            'count_mae': statistics.mean(abs(n-len(sizes)) for _,n,sizes,_ in rows),
            'size_recall': {s: {'tp': hit, 'total': count, 'recall': hit/count if count else None}
                            for s,(hit,count) in by_size.items()}}


def grouped(rows):
    return {site: metrics([r for r in rows if r[0] == site]) for site in sorted({r[0] for r in rows})}


def evaluate(rows, model, method, kind, thresholds):
    out = collections.defaultdict(list)
    elapsed = collections.defaultdict(list)
    for site, path, boxes in rows:
        with Image.open(path) as src:
            im = prepare_image(src)
        W,H = im.size
        gt = torch.tensor(boxes, dtype=torch.float32).reshape(-1,4) * torch.tensor([W,H,W,H])
        sizes = []
        for x,y,X,Y in boxes:
            a = (X-x)*(Y-y)
            sizes.append('small' if a < .003 else 'medium' if a < .015 else 'large')
        start = time.perf_counter()
        full = predict(im, model, kind)
        base_ms = 1000*(time.perf_counter()-start)
        keep = full.scores >= BASE[kind]
        fb,fs = full.boxes[keep],full.scores[keep]
        out['baseline'].append(match(site, fb, fs, gt, sizes))
        if method != 'threshold':
            tb,ts,tg = tiled_proposals(im,model)
        total_ms = 1000*(time.perf_counter()-start)
        for threshold in thresholds:
            if method == 'threshold':
                keep = full.scores >= threshold
                b,s = full.boxes[keep],full.scores[keep]
            else:
                b,s = supplemental(fb,fs,tb,ts,tg,threshold,method == 'consensus')
            out[str(threshold)].append(match(site,b,s,gt,sizes))
        elapsed[site].append((base_ms,total_ms))
    return ({k: {'sites': grouped(v), 'combined': metrics(v)} for k,v in out.items()},
            {s: {'base_ms_p50':statistics.median(v[0] for v in x),
                 'candidate_ms_p50':statistics.median(v[1] for v in x)} for s,x in elapsed.items()})


def choose(summary, thresholds, method):
    base = summary['baseline']['sites']
    eligible = []
    fp, mae, f1 = (.2,.05,1.) if method == 'threshold' else (.25,.1,.01)
    for threshold in thresholds:
        scores = summary[str(threshold)]['sites']
        if all(v['fp'] <= base[s]['fp']+fp*v['n'] and v['count_mae'] <= base[s]['count_mae']+mae
               and v['f1'] >= base[s]['f1']-f1 for s,v in scores.items()):
            quality = statistics.mean(v['f1'] for v in scores.values())
            tie = (-statistics.mean(v['count_mae'] for v in scores.values()) if method == 'threshold'
                   else sum(v['size_recall']['small']['tp'] for v in scores.values()))
            eligible.append((quality,tie,threshold))
    return max(eligible)[2] if eligible else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--validation', type=Path, required=True)
    p.add_argument('--test', type=Path, required=True)
    p.add_argument('--regression', type=Path)
    p.add_argument('--model', choices=list(BASE), default='coco_fpn')
    p.add_argument('--method', choices=['threshold','tiled','consensus'], default='threshold')
    a = p.parse_args()
    if a.method != 'threshold' and a.model != 'coco_fpn':
        p.error('Tiling and consensus use the general FPN640 only')
    torch.set_num_threads(min(3,torch.get_num_threads()))
    train, vh = read_manifest(a.validation)
    m = load(a.model,'cpu')
    grid = [.2,.3,.4,.45,.5,.55,.6,.7,.8] if a.method == 'threshold' else [.45,.55,.65,.75,.85,.95]
    valid, vl = evaluate(train,m,a.method, a.model,grid)
    selected = choose(valid,grid,a.method)
    report = {'method':a.method,'model':a.model,'selected_threshold':selected,'validation':valid,'validation_latency':vl}
    if selected is not None:
        test, th = read_manifest(a.test)
        if vh & th or {r[0] for r in train} & {r[0] for r in test}:
            raise ValueError('Validation/test split overlaps by image or site')
        report['test'],report['test_latency'] = evaluate(test,m,a.method,a.model,[selected])
        if a.regression:
            regress,rh = read_manifest(a.regression)
            if rh & (vh|th):
                raise ValueError('Regression image also appears in validation/test')
            report['regression'],report['regression_latency'] = evaluate(regress,m,a.method,a.model,[selected])
    print(json.dumps(report,indent=2))

if __name__ == '__main__':
    main()
