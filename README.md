# ZoneGuard – restricted-zone intrusion alerts for a fixed factory camera

Runs on CPU with a nano YOLO exported to ONNX. No torch at runtime, only onnxruntime + OpenCV.

## Setup
    pip install -r requirements.txt
    # one-time, on any machine with ultralytics installed:
    yolo export model=yolov8n.pt format=onnx imgsz=320 simplify=True
    mv yolov8n.onnx yolov8n_320.onnx

## Run
    python degrade_cctv.py raw_clip.mp4 cctv.mp4          # make footage CCTV-like
    python pick_zone.py cctv.mp4 zone.json                # click the danger area, Enter to save
    python -m zoneguard.run --source cctv.mp4 --model yolov8n_320.onnx --zone zone.json --save-video
    # live camera: --source rtsp://user:pass@ip/stream

Outputs: `out/events.jsonl`, `out/snaps/*.jpg`, `out/annotated.mp4`, and a latency summary at the end.
Tests: `python -m pytest tests`

1. Model: YOLOv8n at 320 px, ONNX on CPU

YOLOv8n has about 3M parameters and a file size of roughly 6 MB. At 320×320 it processes about 4× fewer pixels than at 640, so it is much faster, at the cost of missing small or distant people.
ONNX Runtime removes the torch dependency, which matters on an edge box with limited disk and RAM. The same file can later be quantized to INT8 or moved to a Jetson or Raspberry Pi.
The detector only looks for the "person" class. The 79 other class scores are ignored.
Frames are letterboxed: the image is scaled to fit 320 px and padded with grey, so people are not stretched. The decoder maps boxes back to the original frame.

2. Pipeline: stride, tracking, foot point, dwell

Stride 2: the detector runs on every 2nd frame, so a 15 fps camera needs about 7.5 detections per second. This is the main speed knob.
Tracker: a person is matched to the same ID across detections if their new box overlaps the old one (IoU ≥ 0.25). A track survives 1.5 s without a match. It is cheap and has no learned parts, but it can swap IDs when two people cross.
Foot point: the bottom-centre of the box is where the person touches the floor. The zone is a floor area, so someone leaning over from outside is not counted, and the box centre would give false alarms on a tilted camera.
Dwell of 1.5 s: a person walking past the edge of the zone does not trigger an alert, which reduces nuisance alarms. The cost is up to 1.5 s of delay on a real intrusion. That is a tunable trade-off.

3. Robustness

Grace period of 0.7 s: if a detection drops for a moment, for example when the person is partly hidden, the timer is kept. A gap longer than 0.7 s restarts it.
Frame dropping: a reader thread keeps only the newest frames. If the detector is slower than the camera, the system skips frames instead of falling further behind, so alerts reflect what is happening now.
Reconnect: if the RTSP stream drops, it waits 2 s and reconnects in a loop.
A flaw I should correct: the 10 s cooldown is global, not per person. If person A triggers an alert and person B enters the zone 5 s later, B's alert is suppressed. In my summary I said "one alert per person with a 10 s cooldown", which hides this. For a safety product this is wrong. The fix is a per-track "already alerted" flag and a separate rate limit only for notifications. I can make that change if you want.

4. Outputs

events.jsonl has one JSON line per alert, with timestamp, track ID, dwell time and snapshot path, so it is easy to feed into other systems.
Snapshots are a full frame at the moment of the alert, and the annotated video is for your demo.
The latency summary reports mean and p95 detector time. The "max sustainable FPS" is 1000 / mean latency × stride, which is a rough estimate. It ignores video decoding and drawing, so quote your measured end-to-end numbers.

5. CCTV look
Each filter imitates a real flaw:

15 fps, 960×540: typical IP-camera settings.
Rotate by 2°: a slightly off-angle mount.
Contrast down, saturation down, vignette: dull colours and uneven lighting.
Blur sigma 0.9: a soft lens.
Temporal noise: sensor noise in dim light.
CRF 36 with a 600 kb/s cap: blocky compression like a bandwidth-limited camera.

It does not simulate rolling shutter, IR night mode or dust on the lens. You can list these as limitations. Real CCTV footage will always be more convincing than degraded clean footage.

6. Zone setup
Points are stored as fractions of the frame width and height, so the same zone.json works if you change the resolution.

