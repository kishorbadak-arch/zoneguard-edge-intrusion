"""Torch-free person detector: YOLO nano ONNX run with onnxruntime (CPU)."""
import cv2
import numpy as np
import onnxruntime as ort


class PersonDetector:
    def __init__(self, model_path, imgsz=320, conf=0.35, iou=0.5, threads=2):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.imgsz, self.conf, self.iou = imgsz, conf, iou

    def _letterbox(self, img):
        h, w = img.shape[:2]
        r = self.imgsz / max(h, w)
        nh, nw = int(round(h * r)), int(round(w * r))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, np.uint8)
        top, left = (self.imgsz - nh) // 2, (self.imgsz - nw) // 2
        canvas[top:top + nh, left:left + nw] = resized
        return canvas, r, left, top

    def decode(self, out, r, left, top, shape):
        """out: raw YOLOv8 head output, (1, 4+nc, N) or (1, N, 4+nc). Class 0 = person."""
        p = out[0]
        if p.shape[0] < p.shape[1]:          # (4+nc, N) -> (N, 4+nc)
            p = p.T
        scores = p[:, 4]                      # person is class 0
        keep = scores >= self.conf
        p, scores = p[keep], scores[keep]
        if len(p) == 0:
            return []
        cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        x1 = (cx - w / 2 - left) / r
        y1 = (cy - h / 2 - top) / r
        boxes = np.stack([x1, y1, w / r, h / r], 1)
        idx = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), self.conf, self.iou)
        H, W = shape[:2]
        res = []
        for i in np.array(idx).flatten():
            bx, by, bw, bh = boxes[i]
            res.append((max(0, bx), max(0, by), min(W - 1, bx + bw), min(H - 1, by + bh), float(scores[i])))
        return res

    def __call__(self, frame_bgr):
        img, r, left, top = self._letterbox(frame_bgr)
        blob = cv2.dnn.blobFromImage(img, 1 / 255.0, swapRB=True)
        out = self.sess.run(None, {self.inp: blob})[0]
        return self.decode(out, r, left, top, frame_bgr.shape)
