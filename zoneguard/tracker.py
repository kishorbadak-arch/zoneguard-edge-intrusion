"""Small greedy IoU tracker. No dependencies, runs in microseconds for a handful of people."""


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


class Track:
    def __init__(self, tid, box, t):
        self.id, self.box, self.last_seen, self.hits = tid, box, t, 1


class IouTracker:
    def __init__(self, iou_thr=0.25, max_age_s=1.5):
        self.iou_thr, self.max_age_s = iou_thr, max_age_s
        self.tracks, self._next = [], 1

    def update(self, dets, t):
        pairs = sorted(
            ((iou(tr.box, d[:4]), ti, di) for ti, tr in enumerate(self.tracks) for di, d in enumerate(dets)),
            reverse=True)
        used_t, used_d = set(), set()
        for s, ti, di in pairs:
            if s < self.iou_thr:
                break
            if ti in used_t or di in used_d:
                continue
            tr = self.tracks[ti]
            tr.box, tr.last_seen, tr.hits = dets[di][:4], t, tr.hits + 1
            used_t.add(ti); used_d.add(di)
        for di, d in enumerate(dets):
            if di not in used_d:
                self.tracks.append(Track(self._next, d[:4], t)); self._next += 1
        self.tracks = [tr for tr in self.tracks if t - tr.last_seen <= self.max_age_s]
        return [tr for tr in self.tracks if tr.last_seen == t]
