import os
from pathlib import Path
import csv
import math
import cv2
import numpy as np
import torch
from ultralytics import YOLO

from utils_io import (
    get_video_metadata,
    frames_iter,
    make_videowriter,
    ensure_dirs,
)

# ------------------ CONFIG ------------------
VIDEO_IN = Path("../data/interim/video_30fps.mp4")
POSE_CSV = Path("../outputs/overlays/pose_keypoints.csv")   # from Phase 2.2 (for ankle gating)
OUTPUTS  = Path("../outputs/overlays")
OUT_VIDEO = OUTPUTS / "phase2_ball_track.mp4"
OUT_CSV   = OUTPUTS / "ball_track.csv"

YOLO_WEIGHTS = "yolov8n.pt"
CONF_THRES   = 0.10
IOU_THRES    = 0.50
IMGSZ_MAIN   = 640
IMGSZ_RECOV  = 960      # used in recovery mode
DEVICE       = 0 if torch.cuda.is_available() else "cpu"

# Gating
GATE_RADIUS_PX      = 120   # distance to predicted (or last) center
ANKLE_MAX_DIST_PX   = 220   # reject if far from nearest ankle (when ankles visible)
USE_ANKLE_GATE      = True  # set False if you don't want pose gating

# Tracker
USE_CSRT_TRACKER    = True
TRACKER_LOSS_IOU    = 0.10  # if detector & tracker disagree too much, re-init

# Recovery when lost
MAX_MISSED          = 15
RECOVERY_TRIES      = 6     # frames to try bigger imgsz before resetting state

# Heuristics to reject cones (orange & low texture)
ORANGE_H_LO_HI      = (5, 25)     # HSV hue range for orange
ORANGE_S_MIN        = 120         # min saturation for orange
WHITENESS_S_MAX     = 60          # low-sat = “whitish”
WHITENESS_V_MIN     = 140         # high value
MIN_WHITENESS_RATIO = 0.20        # at least 20% white-ish pixels
MAX_ORANGE_RATIO    = 0.12        # at most 12% orange pixels
MIN_TEXTURE_VAR     = 18.0        # Laplacian variance (soccer ball has patterns)

TRAIL_LEN           = 30

# ------------------ UTILS ------------------
def load_pose(csv_path: Path):
    d = {}
    if not csv_path.exists():
        return d
    with open(csv_path, newline="", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            fi = int(r["frame_idx"])
            # ankles (we saved visibilities in Phase 2.2)
            def f2(s):
                try: return float(s) if s not in ("", "none", "nan", None) else None
                except: return None
            lax = f2(r.get("L_ANK_x")); lay = f2(r.get("L_ANK_y")); lav = float(r.get("L_ANK_vis") or 0.0)
            rax = f2(r.get("R_ANK_x")); ray = f2(r.get("R_ANK_y")); rav = float(r.get("R_ANK_vis") or 0.0)
            d[fi] = {"L_ANK": (lax, lay, lav), "R_ANK": (rax, ray, rav)}
    return d

def iou_xywh(a, b):
    # a,b in (x,y,w,h)
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0]+a[2], a[1]+a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0]+b[2], b[1]+b[3]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2-ix1), max(0, iy2-iy1)
    inter = iw*ih
    ua = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
    return inter/ua if ua>0 else 0.0

def crop(frame, x1,y1,x2,y2):
    H,W = frame.shape[:2]
    x1 = max(0,min(W-1,int(x1))); y1 = max(0,min(H-1,int(y1)))
    x2 = max(1,min(W,  int(x2))); y2 = max(1,min(H,  int(y2)))
    return frame[y1:y2, x1:x2].copy()

def color_texture_score(patch_bgr):
    if patch_bgr.size == 0: return 0.0
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    h,s,v = cv2.split(hsv)
    # orange mask
    orange = ((h >= ORANGE_H_LO_HI[0]) & (h <= ORANGE_H_LO_HI[1]) & (s >= ORANGE_S_MIN)).astype(np.uint8)
    orange_ratio = orange.mean()
    # whiteness mask
    white = ((s <= WHITENESS_S_MAX) & (v >= WHITENESS_V_MIN)).astype(np.uint8)
    white_ratio = white.mean()
    # texture (Laplacian variance)
    gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
    var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # heuristic score: reward whiteness + texture, penalize orange
    ok_white = 1.0 if white_ratio >= MIN_WHITENESS_RATIO else 0.0
    ok_orng  = 1.0 if orange_ratio <= MAX_ORANGE_RATIO else 0.0
    ok_tex   = 1.0 if var >= MIN_TEXTURE_VAR else 0.0
    score = (0.45*ok_white + 0.35*ok_tex + 0.20*ok_orng)
    return float(score)

def nearest_ankle_dist(ankles, fi, cx, cy):
    if fi not in ankles: return None
    cand = []
    for key in ("L_ANK","R_ANK"):
        ax, ay, av = ankles[fi].get(key, (None,None,0.0))
        if ax is not None and ay is not None and av >= 0.45:
            cand.append(((ax,ay), av))
    if not cand: return None
    dmin = min(np.hypot(cx - p[0][0], cy - p[0][1]) for p in cand)
    return float(dmin)

# ------------------ MAIN ------------------
def main():
    ensure_dirs(OUTPUTS)
    meta = get_video_metadata(str(VIDEO_IN))
    fps = meta["fps"] if meta["fps"] > 0 else 30.0
    W, H = meta["width"], meta["height"]

    writer = make_videowriter(str(OUT_VIDEO), W, H, fps=fps)

    model = YOLO(YOLO_WEIGHTS).to(DEVICE)
    ankles = load_pose(POSE_CSV)

    # tracking state
    have_track = False
    tracker = None
    last_cx = last_cy = None
    missed = 0
    recov_left = 0
    trail = []

    with open(OUT_CSV, "w", newline="") as fcsv:
        wcsv = csv.writer(fcsv)
        wcsv.writerow(["frame_idx","time_s","x","y","w","h","conf","observed"])

        for fi, frame in frames_iter(str(VIDEO_IN)):
            t = fi / fps
            disp = frame.copy()

            # 1) Try tracker first (cheap)
            trk_box = None
            if USE_CSRT_TRACKER and have_track and tracker is not None:
                ok, box = tracker.update(frame)
                if ok:
                    x,y,w,h = map(int, box)
                    trk_box = (x,y,w,h)

            # 2) Run detector (light or recovery)
            imgsz = IMGSZ_MAIN if recov_left == 0 else IMGSZ_RECOV
            results = model.predict(source=frame, conf=CONF_THRES, iou=IOU_THRES,
                                    imgsz=imgsz, verbose=False, device=DEVICE)
            res = results[0]
            boxes = []
            if res.boxes is not None and len(res.boxes)>0:
                names = res.names
                sb_id = None
                for cid, nm in names.items():
                    if nm == "sports ball": sb_id = cid; break
                if sb_id is not None:
                    xyxy = res.boxes.xyxy.cpu().numpy()
                    conf = res.boxes.conf.cpu().numpy()
                    cls  = res.boxes.cls.cpu().numpy().astype(int)
                    for i in range(xyxy.shape[0]):
                        if cls[i] != sb_id: continue
                        x1,y1,x2,y2 = xyxy[i]
                        w = x2-x1; h=y2-y1
                        cx = x1 + w/2; cy = y1 + h/2
                        # gating by last center
                        ok_gate = True
                        if last_cx is not None and last_cy is not None:
                            if (cx-last_cx)**2 + (cy-last_cy)**2 > (GATE_RADIUS_PX**2):
                                ok_gate = False
                        # ankle proximity gate
                        ok_ank = True
                        if USE_ANKLE_GATE:
                            d_ank = nearest_ankle_dist(ankles, fi, cx, cy)
                            if d_ank is not None and d_ank > ANKLE_MAX_DIST_PX:
                                ok_ank = False
                        # cone rejection (color/texture)
                        patch = crop(frame, int(x1), int(y1), int(x2), int(y2))
                        score = color_texture_score(patch)
                        ok_ct = (score >= 0.6)

                        if ok_gate and ok_ank and ok_ct:
                            boxes.append({
                                "xyxy": (x1,y1,x2,y2),
                                "xywh": (int(x1),int(y1),int(w),int(h)),
                                "center": (float(cx), float(cy)),
                                "conf": float(conf[i]),
                                "score": score
                            })

            # 3) Choose best candidate
            det_box = None
            if boxes:
                # prefer highest (det_conf + 0.25*heur_score), then nearest to last center
                boxes.sort(key=lambda b: -(b["conf"] + 0.25*b["score"]))
                det_box = boxes[0]["xywh"]

            # 4) Fuse tracker & detector
            chosen = None
            observed = 0
            if trk_box is not None and det_box is not None:
                # both available; if iou small, trust detector (re-init tracker)
                if iou_xywh(trk_box, det_box) < TRACKER_LOSS_IOU:
                    chosen = det_box
                    observed = 1
                    if USE_CSRT_TRACKER:
                        tracker = cv2.TrackerCSRT_create()
                        tracker.init(frame, tuple(det_box))
                        have_track = True
                else:
                    chosen = trk_box
                    observed = 0  # tracker-driven this frame
            elif det_box is not None:
                chosen = det_box
                observed = 1
                if USE_CSRT_TRACKER:
                    tracker = cv2.TrackerCSRT_create()
                    tracker.init(frame, tuple(det_box))
                    have_track = True
            elif trk_box is not None:
                chosen = trk_box
                observed = 0
            else:
                # fully lost
                have_track = False
                tracker = None

            # 5) Update state & draw
            cx = cy = w = h = conf = None
            if chosen is not None:
                x,y,w,h = chosen
                cx = x + w/2; cy = y + h/2
                last_cx, last_cy = cx, cy
                missed = 0
                recov_left = 0
                # draw bbox
                cv2.rectangle(disp, (x,y), (x+w, y+h), (0,200,0), 2)
                label = "BALL (det)" if observed==1 else "BALL (trk)"
                cv2.putText(disp, label, (x, max(20, y-8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,200,0), 2, cv2.LINE_AA)
                # trail
                trail.append((int(cx), int(cy)))
                if len(trail) > TRAIL_LEN: trail = trail[-TRAIL_LEN:]
                for i in range(1, len(trail)):
                    cv2.line(disp, trail[i-1], trail[i], (100,255,255), 2)
            else:
                missed += 1
                # trigger recovery: upsize detection temporarily
                if missed > 3:
                    recov_left = min(RECOVERY_TRIES, recov_left+1)
                # fade trail slowly
                if trail: trail = trail[1:]
                if missed > MAX_MISSED:
                    last_cx = last_cy = None
                    recov_left = 0

            # HUD
            cv2.putText(disp, f"Frame {fi}  miss={missed}  recov={recov_left}",
                        (10, H-12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235,235,235), 2, cv2.LINE_AA)

            # write video
            writer.write(disp)

            # CSV
            wcsv.writerow([
                fi, f"{t:.4f}",
                f"{cx:.2f}" if cx is not None else "",
                f"{cy:.2f}" if cy is not None else "",
                f"{w:.2f}"  if w  is not None else "",
                f"{h:.2f}"  if h  is not None else "",
                "",  # conf not used in fused mode
                observed
            ])

    writer.release()
    print(f"✅ Saved: {OUT_VIDEO}")
    print(f"✅ Saved: {OUT_CSV}")

if __name__ == "__main__":
    main()
