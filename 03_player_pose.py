import os
from pathlib import Path
import csv
import math
from typing import List, Tuple, Optional, Dict

import cv2
import numpy as np
import torch
from ultralytics import YOLO

import mediapipe as mp

from utils_io import (
    get_video_metadata,
    frames_iter,
    make_videowriter,
    ensure_dirs,
)

# -----------------------
# CONFIG
# -----------------------
VIDEO_IN   = Path("../data/interim/video_30fps.mp4")
BALL_CSV   = Path("../outputs/overlays/ball_track.csv")  # from Phase 2.1
OUTPUTS    = Path("../outputs/overlays")
OUT_VIDEO  = OUTPUTS / "phase2_pose.mp4"
OUT_CSV    = OUTPUTS / "pose_keypoints.csv"

YOLO_WEIGHTS = "yolov8n.pt"   # person detection
CONF_THRES   = 0.25
IOU_THRES    = 0.50
IMGSZ        = 640
DEVICE       = 0 if torch.cuda.is_available() else "cpu"

# When choosing the main player:
PADDING_FRAC = 0.15           # pad person ROI before sending to MediaPipe Pose
NEAR_BALL_BONUS = True        # prefer player nearest to ball (if ball known this frame)
# If ball not known, fall back to largest bbox.

# MediaPipe Pose indices (BlazePose)
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANK, R_ANK = 27, 28

# Simple EMA smoothing for keypoints (helps later touch logic)
EMA_ALPHA = 0.6

# -----------------------
# Helpers
# -----------------------
def clamp(val, lo, hi):
    return max(lo, min(hi, val))

def pad_and_clip_bbox(x1, y1, x2, y2, w, h, pad_frac=0.15):
    cw = x2 - x1
    ch = y2 - y1
    padw = int(cw * pad_frac)
    padh = int(ch * pad_frac)
    nx1 = clamp(x1 - padw, 0, w - 1)
    ny1 = clamp(y1 - padh, 0, h - 1)
    nx2 = clamp(x2 + padw, 0, w - 1)
    ny2 = clamp(y2 + padh, 0, h - 1)
    return nx1, ny1, nx2, ny2

def load_ball_track(csv_path: Path) -> Dict[int, Tuple[Optional[float], Optional[float], int]]:
    """
    Returns dict: frame_idx -> (cx, cy, observed)
    cx, cy can be None/'' if not available.
    observed=1 if YOLO observed ball that frame, 0 if only predicted, missing if not initialized.
    """
    d = {}
    if not csv_path.exists():
        return d
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fi = int(row["frame_idx"])
            cx = float(row["x"]) if row["x"] else None
            cy = float(row["y"]) if row["y"] else None
            observed = int(row["observed"])
            d[fi] = (cx, cy, observed)
    return d

def pick_main_player(result, ball_xy: Optional[Tuple[float, float]], frame_wh: Tuple[int,int]):
    """
    From YOLO result, pick the best 'person' bbox for this frame.
    Strategy:
      - If ball_xy is known: choose the person whose bbox center is nearest to the ball.
      - Else: choose the largest-area person bbox.
    Returns (x1,y1,x2,y2,conf) or None.
    """
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return None

    names = result.names
    # class id for 'person'
    person_ids = [cid for cid, name in names.items() if name == "person"]
    if not person_ids:
        return None
    person_id = person_ids[0]

    xyxy = boxes.xyxy.cpu().numpy()
    conf = boxes.conf.cpu().numpy()
    cls  = boxes.cls.cpu().numpy().astype(int)

    persons = []
    for i in range(xyxy.shape[0]):
        if cls[i] != person_id:
            continue
        if conf[i] < CONF_THRES:
            continue
        x1, y1, x2, y2 = xyxy[i]
        area = max(1.0, (x2 - x1) * (y2 - y1))
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        persons.append({
            "bbox": (int(x1), int(y1), int(x2), int(y2)),
            "conf": float(conf[i]),
            "area": float(area),
            "center": (float(cx), float(cy)),
        })

    if not persons:
        return None

    if ball_xy is not None and NEAR_BALL_BONUS:
        bx, by = ball_xy
        # pick nearest to ball
        persons.sort(key=lambda p: (p["center"][0] - bx)**2 + (p["center"][1] - by)**2)
        return (*persons[0]["bbox"], persons[0]["conf"])
    else:
        # pick largest
        persons.sort(key=lambda p: p["area"], reverse=True)
        return (*persons[0]["bbox"], persons[0]["conf"])

def ema(prev, new, alpha=0.6):
    if prev is None:
        return new
    return (alpha * new) + (1 - alpha) * prev

def draw_leg_skeleton(img, kpts, valid_mask, color_left=(50,200,255), color_right=(255,120,50)):
    """
    kpts: dict with keys: 'L_HIP','L_KNEE','L_ANK','R_HIP','R_KNEE','R_ANK' -> (x,y) or None
    valid_mask: dict same keys -> bool (visibility good)
    """
    # left leg lines
    if valid_mask["L_HIP"] and valid_mask["L_KNEE"]:
        cv2.line(img, kpts["L_HIP"], kpts["L_KNEE"], color_left, 3)
    if valid_mask["L_KNEE"] and valid_mask["L_ANK"]:
        cv2.line(img, kpts["L_KNEE"], kpts["L_ANK"], color_left, 3)
    # right leg lines
    if valid_mask["R_HIP"] and valid_mask["R_KNEE"]:
        cv2.line(img, kpts["R_HIP"], kpts["R_KNEE"], color_right, 3)
    if valid_mask["R_KNEE"] and valid_mask["R_ANK"]:
        cv2.line(img, kpts["R_KNEE"], kpts["R_ANK"], color_right, 3)
    # joints
    for side, color in [("L", color_left), ("R", color_right)]:
        for joint in ["HIP","KNEE","ANK"]:
            key = f"{side}_{joint}"
            if valid_mask[key]:
                cv2.circle(img, kpts[key], 5, color, -1)

def main():
    ensure_dirs(OUTPUTS)

    # Load ball track to bias player selection
    ball_track = load_ball_track(BALL_CSV)

    # Video meta & writer
    meta = get_video_metadata(str(VIDEO_IN))
    fps = meta["fps"] if meta["fps"] > 0 else 30.0
    width, height = meta["width"], meta["height"]

    writer = make_videowriter(str(OUT_VIDEO), width, height, fps=fps)

    # YOLO person detector
    model = YOLO(YOLO_WEIGHTS)
    model.to(DEVICE)

    # MediaPipe Pose (realtime mode)
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # EMA state dict for smoothing landmarks
    ema_state = {
        "L_HIP": None, "L_KNEE": None, "L_ANK": None,
        "R_HIP": None, "R_KNEE": None, "R_ANK": None,
    }

    # CSV
    with open(OUT_CSV, "w", newline="") as fcsv:
        wcsv = csv.writer(fcsv)
        wcsv.writerow([
            "frame_idx","time_s","bbox_x1","bbox_y1","bbox_x2","bbox_y2","bbox_conf",
            "L_HIP_x","L_HIP_y","L_HIP_vis",
            "L_KNEE_x","L_KNEE_y","L_KNEE_vis",
            "L_ANK_x","L_ANK_y","L_ANK_vis",
            "R_HIP_x","R_HIP_y","R_HIP_vis",
            "R_KNEE_x","R_KNEE_y","R_KNEE_vis",
            "R_ANK_x","R_ANK_y","R_ANK_vis",
            "chosen_rule"  # nearest_ball / largest_area / none
        ])

        for frame_idx, frame_bgr in frames_iter(str(VIDEO_IN)):
            t = frame_idx / fps

            # Get ball position (if any) for this frame
            ball_xy = None
            if frame_idx in ball_track:
                bx, by, observed = ball_track[frame_idx]
                if bx is not None and by is not None:
                    ball_xy = (bx, by)

            # Detect persons in this frame
            result = model.predict(
                source=frame_bgr,
                conf=CONF_THRES,
                iou=IOU_THRES,
                imgsz=IMGSZ,
                verbose=False,
                device=DEVICE
            )[0]

            # Choose main player
            choice_rule = "none"
            person = None
            if ball_xy is not None and NEAR_BALL_BONUS:
                person = pick_main_player(result, ball_xy=ball_xy, frame_wh=(width,height))
                choice_rule = "nearest_ball" if person else "none"
            if person is None:
                person = pick_main_player(result, ball_xy=None, frame_wh=(width,height))
                if person is not None and choice_rule == "none":
                    choice_rule = "largest_area"

            disp = frame_bgr.copy()
            out_row = {
                "bbox": ("","","",""),
                "bbox_conf": "",
                "L_HIP": ("","",0.0), "L_KNEE": ("","",0.0), "L_ANK": ("","",0.0),
                "R_HIP": ("","",0.0), "R_KNEE": ("","",0.0), "R_ANK": ("","",0.0),
            }

            if person is not None:
                x1, y1, x2, y2, pconf = person
                out_row["bbox"] = (x1, y1, x2, y2)
                out_row["bbox_conf"] = pconf

                # Draw person bbox
                cv2.rectangle(disp, (x1,y1), (x2,y2), (80,220,80), 2)
                cv2.putText(disp, f"PLAYER {pconf:.2f}", (x1, max(20, y1-8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80,220,80), 2, cv2.LINE_AA)

                # Pad & crop for MediaPipe Pose
                px1, py1, px2, py2 = pad_and_clip_bbox(x1, y1, x2, y2, width, height, pad_frac=PADDING_FRAC)
                roi = disp[py1:py2, px1:px2]
                roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)

                res = pose.process(roi_rgb)

                kpts = {
                    "L_HIP": None, "L_KNEE": None, "L_ANK": None,
                    "R_HIP": None, "R_KNEE": None, "R_ANK": None,
                }
                vis = {k: 0.0 for k in kpts.keys()}
                valid = {k: False for k in kpts.keys()}

                if res.pose_landmarks:
                    lm = res.pose_landmarks.landmark
                    roi_w = max(1, px2 - px1)
                    roi_h = max(1, py2 - py1)

                    def to_abs(idx):
                        lx = lm[idx].x * roi_w + px1
                        ly = lm[idx].y * roi_h + py1
                        lv = float(lm[idx].visibility)
                        return (int(lx), int(ly), lv)

                    # Extract 6 joints
                    LHIP = to_abs(L_HIP); LKNE = to_abs(L_KNEE); LANK = to_abs(L_ANK)
                    RHIP = to_abs(R_HIP); RKNE = to_abs(R_KNEE); RANK = to_abs(R_ANK)

                    raw_pts = {
                        "L_HIP": LHIP, "L_KNEE": LKNE, "L_ANK": LANK,
                        "R_HIP": RHIP, "R_KNEE": RKNE, "R_ANK": RANK,
                    }

                    # EMA smoothing per joint (on x,y only)
                    for key, (ax, ay, av) in raw_pts.items():
                        if 0 <= ax < width and 0 <= ay < height:
                            # Smooth
                            prev = ema_state[key]
                            new = np.array([ax, ay], dtype=float)
                            if prev is None:
                                sm = new
                            else:
                                sm = EMA_ALPHA * new + (1 - EMA_ALPHA) * prev
                            ema_state[key] = sm
                            kpts[key] = (int(sm[0]), int(sm[1]))
                            vis[key] = av
                            valid[key] = av >= 0.5  # simple visibility gate
                        else:
                            ema_state[key] = ema_state[key]  # keep previous
                            kpts[key] = None
                            vis[key] = 0.0
                            valid[key] = False

                    # Draw legs
                    # For drawing, if smoothed point missing, fall back to raw point if reasonable
                    draw_ready = {}
                    draw_mask = {}
                    for key in kpts.keys():
                        if kpts[key] is not None:
                            draw_ready[key] = kpts[key]
                            draw_mask[key] = True
                        else:
                            # fallback to raw if in-bounds
                            rx, ry, rv = raw_pts[key]
                            if 0 <= rx < width and 0 <= ry < height:
                                draw_ready[key] = (int(rx), int(ry))
                                draw_mask[key] = rv >= 0.3
                            else:
                                draw_ready[key] = (0,0)
                                draw_mask[key] = False

                    draw_leg_skeleton(disp, draw_ready, {
                        "L_HIP": draw_mask["L_HIP"], "L_KNEE": draw_mask["L_KNEE"], "L_ANK": draw_mask["L_ANK"],
                        "R_HIP": draw_mask["R_HIP"], "R_KNEE": draw_mask["R_KNEE"], "R_ANK": draw_mask["R_ANK"],
                    })

                    # Update csv row
                    out_row["L_HIP"] = (kpts["L_HIP"][0], kpts["L_HIP"][1], vis["L_HIP"]) if kpts["L_HIP"] else ("","",0.0)
                    out_row["L_KNEE"] = (kpts["L_KNEE"][0], kpts["L_KNEE"][1], vis["L_KNEE"]) if kpts["L_KNEE"] else ("","",0.0)
                    out_row["L_ANK"] = (kpts["L_ANK"][0], kpts["L_ANK"][1], vis["L_ANK"]) if kpts["L_ANK"] else ("","",0.0)
                    out_row["R_HIP"] = (kpts["R_HIP"][0], kpts["R_HIP"][1], vis["R_HIP"]) if kpts["R_HIP"] else ("","",0.0)
                    out_row["R_KNEE"] = (kpts["R_KNEE"][0], kpts["R_KNEE"][1], vis["R_KNEE"]) if kpts["R_KNEE"] else ("","",0.0)
                    out_row["R_ANK"] = (kpts["R_ANK"][0], kpts["R_ANK"][1], vis["R_ANK"]) if kpts["R_ANK"] else ("","",0.0)

                # Draw ball (if known) to visualize "nearest to ball" rule
                if ball_xy is not None:
                    bx, by = int(ball_xy[0]), int(ball_xy[1])
                    cv2.circle(disp, (bx, by), 5, (0, 200, 255), -1)
                    cv2.putText(disp, "Ball", (bx+6, by-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,200,255), 1, cv2.LINE_AA)

                # CSV write
                wcsv.writerow([
                    frame_idx, f"{t:.4f}",
                    out_row["bbox"][0], out_row["bbox"][1], out_row["bbox"][2], out_row["bbox"][3], f"{out_row['bbox_conf']:.3f}",
                    out_row["L_HIP"][0], out_row["L_HIP"][1], f"{out_row['L_HIP'][2]:.3f}",
                    out_row["L_KNEE"][0], out_row["L_KNEE"][1], f"{out_row['L_KNEE'][2]:.3f}",
                    out_row["L_ANK"][0], out_row["L_ANK"][1], f"{out_row['L_ANK'][2]:.3f}",
                    out_row["R_HIP"][0], out_row["R_HIP"][1], f"{out_row['R_HIP'][2]:.3f}",
                    out_row["R_KNEE"][0], out_row["R_KNEE"][1], f"{out_row['R_KNEE'][2]:.3f}",
                    out_row["R_ANK"][0], out_row["R_ANK"][1], f"{out_row['R_ANK'][2]:.3f}",
                    choice_rule
                ])
            else:
                # No player found this frame
                # CSV with blanks
                wcsv.writerow([
                    frame_idx, f"{t:.4f}",
                    "", "", "", "", "",
                    "", "", "0.000",
                    "", "", "0.000",
                    "", "", "0.000",
                    "", "", "0.000",
                    "", "", "0.000",
                    "none"
                ])

            # HUD
            cv2.putText(disp, f"Frame {frame_idx}  t={t:05.2f}s",
                        (10, height-12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235,235,235), 2, cv2.LINE_AA)
            if person is not None:
                cv2.putText(disp, f"Player selection: {choice_rule}",
                            (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235,235,235), 2, cv2.LINE_AA)

            writer.write(disp)

    writer.release()
    pose.close()
    print(f"✅ Saved: {OUT_VIDEO}")
    print(f"✅ Saved: {OUT_CSV}")

if __name__ == "__main__":
    main()
