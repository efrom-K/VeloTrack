"""Anonymous, per-clip vehicle tracks. Coordinates are fractions of the frame."""
from dataclasses import dataclass
from math import hypot, isfinite


@dataclass(frozen=True)
class Line:
    axis: str = "vertical"
    position: float = .5
    margin: float = .012

    def __post_init__(self):
        if self.axis not in ("vertical", "horizontal") or not 0 < self.margin < min(self.position, 1-self.position):
            raise ValueError("Invalid counting line")

    def side(self, point):
        d = (point[0] if self.axis == "vertical" else point[1]) - self.position
        return 1 if d > self.margin else -1 if d < -self.margin else 0

    def direction(self, side):
        if self.axis == "vertical":
            return "left-to-right" if side > 0 else "right-to-left"
        return "top-to-bottom" if side > 0 else "bottom-to-top"


def center(box):
    l, t, r, b = box
    return ((l+r)/2, (t+b)/2)


def overlap(a, b):
    l, t = max(a[0], b[0]), max(a[1], b[1])
    r, bottom = min(a[2], b[2]), min(a[3], b[3])
    area = max(0, r-l)*max(0, bottom-t)
    return area / ((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area)


@dataclass
class Track:
    id: int
    box: tuple
    last: float
    side: int
    velocity: tuple = (0., 0.)
    counted: bool = False


@dataclass(frozen=True)
class Crossing:
    seconds: float
    track_id: int
    direction: str


class PassageCounter:
    """A fixed line; one crossing per track. No ID is carried between clips."""
    def __init__(self, line, max_gap=0.85):
        self.line, self.max_gap = line, max_gap
        self.tracks = {}
        self.events = []
        self._next, self._last_frame = 1, -1.

    def update(self, seconds, boxes):
        if not isfinite(seconds) or seconds < 0 or seconds <= self._last_frame:
            raise ValueError("Frame times must increase")
        self._last_frame = seconds
        boxes_clean = []
        # The detector provides confidence-sorted boxes; suppress duplicate detections.
        for raw in boxes:
            if len(raw) != 4 or not all(isfinite(x) for x in raw):
                continue
            b = tuple(min(1., max(0., v)) for v in raw)
            if b[2] <= b[0] or b[3] <= b[1] or any(overlap(b, d) > .85 for d in boxes_clean):
                continue
            boxes_clean.append(b)
        boxes = boxes_clean
        self.tracks = {k:v for k,v in self.tracks.items() if seconds-v.last <= self.max_gap}
        # Predict position across brief gaps before assigning one detection to one track.
        candidates = []
        for k, tr in self.tracks.items():
            dt = seconds-tr.last
            dx, dy = tr.velocity[0]*dt, tr.velocity[1]*dt
            pred = tuple(v + (dx if i % 2 == 0 else dy) for i,v in enumerate(tr.box))
            px, py = center(pred)
            for i,b in enumerate(boxes):
                cx, cy = center(b)
                w, h = b[2]-b[0], b[3]-b[1]
                area_ratio = w*h / ((tr.box[2]-tr.box[0])*(tr.box[3]-tr.box[1]))
                if not .25 <= area_ratio <= 4:
                    continue
                gate = min(.22, max(.035, .6*hypot(w,h)) + min(dt,.65)*.12)
                distance = hypot(cx-px, cy-py)
                if distance <= gate:
                    candidates.append((distance/gate + .25*(1-overlap(pred,b)), k, i))
        used, assigned = set(), {}
        for _,k,i in sorted(candidates):
            if k in used or i in assigned:
                continue
            tr, b = self.tracks[k], boxes[i]
            x,y = center(tr.box)
            cx,cy = center(b)
            dt = seconds-tr.last
            tr.velocity = ((cx-x)/dt, (cy-y)/dt)
            side = self.line.side((cx,cy))
            if side:
                if tr.side and side != tr.side and not tr.counted:
                    self.events.append(Crossing(round(seconds, 3),k,self.line.direction(side)))
                    tr.counted = True
                tr.side = side
            tr.last, tr.box = seconds, b
            used.add(k)
            assigned[i] = tr
        for i,b in enumerate(boxes):
            if i not in assigned:
                k = self._next
                self._next += 1
                self.tracks[k] = assigned[i] = Track(k,b,seconds,self.line.side(center(b)))
        return [assigned[i] for i in range(len(boxes))]
