"""Click the corners of the restricted floor area on one frame. Enter = save, r = reset, Esc = quit.
python pick_zone.py clip.mp4 zone.json"""
import json, sys
import cv2

src, out = sys.argv[1], sys.argv[2]
cap = cv2.VideoCapture(src); ok, img = cap.read(); assert ok, "cannot read frame"
h, w = img.shape[:2]; pts = []

def click(e, x, y, *_):
    if e == cv2.EVENT_LBUTTONDOWN: pts.append((x, y))

cv2.namedWindow("zone"); cv2.setMouseCallback("zone", click)
while True:
    v = img.copy()
    for p in pts: cv2.circle(v, p, 4, (0, 0, 255), -1)
    if len(pts) > 1: cv2.polylines(v, [__import__("numpy").array(pts)], len(pts) > 2, (0, 0, 255), 2)
    cv2.imshow("zone", v); k = cv2.waitKey(20)
    if k == 13 and len(pts) >= 3:
        json.dump({"polygon": [[round(x / w, 4), round(y / h, 4)] for x, y in pts]}, open(out, "w")); break
    if k == ord("r"): pts.clear()
    if k == 27: break
