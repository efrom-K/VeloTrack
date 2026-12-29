"""Warm single-image wall latency (preprocess, model, NMS and annotation)."""
import argparse, json, statistics, time, math, sys
try:
    import resource
except ImportError:  # Windows
    resource = None
from PIL import Image
from engine import load, detect
p=argparse.ArgumentParser()
p.add_argument("--detector",choices=["grid","coco","coco_fpn","traffic","traffic480","traffic_fpn"],default="coco")
p.add_argument("--image",required=True)
p.add_argument("--runs",type=int,default=30)
opts=p.parse_args()
if opts.runs < 1:
    p.error("--runs must be positive")
im=Image.open(opts.image).convert("RGB")
t=time.perf_counter()
model=load(opts.detector)
ms_load=1000*(time.perf_counter()-t)
for _ in range(5): detect(im,model,opts.detector)
times=[]
for _ in range(opts.runs):
    t=time.perf_counter()
    _,n=detect(im,model,opts.detector)
    times.append(1000*(time.perf_counter()-t))
peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource else None
mib=peak/(1024**2 if sys.platform=="darwin" else 1024) if peak is not None else None
print(json.dumps(dict(detector=opts.detector, size=im.size, runs=len(times), count=n, model_load_ms=round(ms_load,1),p50_ms=round(statistics.median(times),2),p95_ms=round(sorted(times)[math.ceil(.95*len(times))-1],2),peak_process_MiB=round(mib,1) if mib is not None else None)))
