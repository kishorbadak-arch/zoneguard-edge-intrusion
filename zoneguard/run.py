"""ZoneGuard: restricted-zone intrusion alerts from a fixed factory camera.
Usage: python -m zoneguard.run --source clip.mp4 --model yolov8n_320.onnx --zone zone.json
"""
import argparse, json, os, queue, threading, time
import cv2
import numpy as np
from .detector import PersonDetector
from .tracker import IouTracker
from .zone import DwellAlarm, foot_point, in_zone, load_zone


class LatestFrame:
    """Reader thread that always keeps only the newest frame (live streams) and reconnects on failure.
    For files it plays at the file's own pace so timing logic behaves like a live camera."""

    def __init__(self, source):
        self.source, self.q = source, queue.Queue(maxsize=2)
        self.is_file = os.path.isfile(str(source))
        self.stop = False
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self.stop:
            cap = cv2.VideoCapture(self.source)
            fps = cap.get(cv2.CAP_PROP_FPS) or 15
            t0, n = time.time(), 0
            while not self.stop:
                ok, f = cap.read()
                if not ok:
                    break
                n += 1
                ts = n / fps if self.is_file else time.time()
                if self.is_file:                       # pace file like a live camera
                    time.sleep(max(0, t0 + n / fps - time.time()))
                if self.q.full():
                    try: self.q.get_nowait()           # drop the stale frame, keep latency bounded
                    except queue.Empty: pass
                self.q.put((f, ts))
            cap.release()
            if self.is_file:
                self.q.put(None); return
            time.sleep(2)                              # RTSP dropped: wait, then reconnect

    def read(self, timeout=10):
        try: return self.q.get(timeout=timeout)
        except queue.Empty: return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--zone", required=True)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--stride", type=int, default=2, help="run detector on every Nth frame")
    ap.add_argument("--dwell", type=float, default=1.5)
    ap.add_argument("--out", default="out")
    ap.add_argument("--save-video", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()

    os.makedirs(os.path.join(a.out, "snaps"), exist_ok=True)
    det = PersonDetector(a.model, a.imgsz, a.conf)
    trk, alarm = IouTracker(), DwellAlarm(dwell_s=a.dwell)
    src = LatestFrame(int(a.source) if a.source.isdigit() else a.source)
    log = open(os.path.join(a.out, "events.jsonl"), "a")
    poly, writer, n, lat, t_first = None, None, 0, [], None

    while True:
        item = src.read()
        if item is None:
            break
        frame, ts = item
        if poly is None:
            h, w = frame.shape[:2]
            poly = load_zone(a.zone, w, h)
        n += 1
        t_first = t_first or ts
        tracks = None
        if n % a.stride == 0:
            t0 = time.perf_counter()
            dets = det(frame)
            tracks = trk.update(dets, ts)
            lat.append((time.perf_counter() - t0) * 1000)
            for tr in tracks:
                inside = in_zone(poly, foot_point(tr.box))
                if alarm.update(tr.id, inside, ts):
                    snap = os.path.join(a.out, "snaps", f"{int(ts*1000)}_id{tr.id}.jpg")
                    cv2.imwrite(snap, frame)
                    ev = {"ts": ts, "wall": time.strftime("%Y-%m-%d %H:%M:%S"), "event": "zone_intrusion",
                          "track": tr.id, "dwell_s": round(alarm.dwell(tr.id, ts), 2), "snapshot": snap}
                    log.write(json.dumps(ev) + "\n"); log.flush(); print(ev)
        if a.save_video or a.show:
            vis = frame.copy()
            cv2.polylines(vis, [poly.astype(np.int32)], True, (0, 0, 255), 2)
            for tr in (tracks if tracks is not None else trk.tracks):
                b = [int(v) for v in tr.box]
                bad = alarm.dwell(tr.id, ts) > 0
                cv2.rectangle(vis, b[:2], b[2:], (0, 0, 255) if bad else (0, 255, 0), 2)
                cv2.putText(vis, f"#{tr.id}", (b[0], b[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
            if a.save_video:
                if writer is None:
                    writer = cv2.VideoWriter(os.path.join(a.out, "annotated.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), 15, (vis.shape[1], vis.shape[0]))
                writer.write(vis)
            if a.show:
                cv2.imshow("zoneguard", vis)
                if cv2.waitKey(1) == 27: break

    if lat:
        l = np.array(lat)
        print(f"frames={n} detections_run={len(l)} latency_ms mean={l.mean():.1f} p95={np.percentile(l,95):.1f} "
              f"-> max sustainable ~{1000/l.mean()*a.stride:.0f} camera-FPS at stride {a.stride}")
    if writer: writer.release()


if __name__ == "__main__":
    main()
