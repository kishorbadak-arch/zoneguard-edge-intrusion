"""Restricted-zone logic: foot-point-in-polygon + dwell time + cooldown."""
import json
import cv2
import numpy as np


def load_zone(path, w, h):
    """zone.json stores normalised (0-1) points so it survives resolution changes."""
    pts = json.load(open(path))["polygon"]
    return np.array([[x * w, y * h] for x, y in pts], np.float32)


def foot_point(box):
    return ((box[0] + box[2]) / 2.0, box[3])   # bottom-centre: where the person touches the floor


def in_zone(poly, pt):
    return cv2.pointPolygonTest(poly, (float(pt[0]), float(pt[1])), False) >= 0


class DwellAlarm:
    """Alert only if a track stays inside for `dwell_s`. Short exits (<= grace_s) don't reset the timer,
    so a missed detection or a flicker does not hide a real intrusion."""

    def __init__(self, dwell_s=1.5, grace_s=0.7, cooldown_s=10.0):
        self.dwell_s, self.grace_s, self.cooldown_s = dwell_s, grace_s, cooldown_s
        self.state = {}          # track id -> [entered_at, last_inside_at, alerted]
        self.last_alert = -1e9

    def update(self, tid, inside, t):
        s = self.state.get(tid)
        if inside:
            if s is None or t - s[1] > self.grace_s:
                s = self.state[tid] = [t, t, False]
            s[1] = t
            if not s[2] and t - s[0] >= self.dwell_s and t - self.last_alert >= self.cooldown_s:
                s[2] = True
                self.last_alert = t
                return True
        return False

    def dwell(self, tid, t):
        s = self.state.get(tid)
        return t - s[0] if s and t - s[1] <= self.grace_s else 0.0
