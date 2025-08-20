import csv
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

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
OUT_VIDEO  = OUTPUTS / "phase3_rotation.mp4"
OUT_CSV    = OUTPUTS / "ball_rotation.csv"

PATCH_SCALE        = 1.25   # crop box size = PATCH_SCALE * max(w,h) around ball center
PATCH_SIZE         = 64     # resized patch dim (square)
FLOW_WIN_SIZE      = 9      # Farneback parameters
FLOW_NUM_LEVELS    = 3
FLOW_ITER          = 3
FLOW_POLY_N        = 5
FLOW_POLY_SIGMA    = 1.2

EMA_ALPHA          = 0.6    # smoothing for omega and vx
OMEGA_THRESH       = 0.05   # radians-ish per (normalized) pixel; tune
VX_THRESH_PX_S     = 30.0   # px/s threshold to trust horizontal direction

# Drawing
COLOR_FWD   = (60, 210, 60)
COLOR_BACK  = (50, 80, 230)
COLOR_NONE  = (180, 180, 180)
COLOR_TXT   = (235, 235, 235)
COLOR_BOX   = (0, 220, 255)

# -----------------------
# Helpers
# -----------------------
def _to_float_or_none(v):
    if v is None: return None
    s = str(v).strip().lower()
    if s in {"", "none", "nan", "null", "na"}: return None
    try:
        return float(s)
    except ValueError:
        return None

def load_ball_track(csv_path: Path):
    data = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            fi = int(r["frame_idx"])
            data[fi] = {
                "cx": _to_float_or_none(r.get("x")),
                "cy": _to_float_or_none(r.get("y")),
                "w":  _to_float_or_none(r.get("w")),
                "h":  _to_float_or_none(r.get("h")),
                "observed": int(r.get("observed", "0")) if str(r.get("observed","0")).isdigit() else 0
            }
    return data

def crop_ball_patch(frame: np.ndarray, cx: float, cy: float, w: float, h: float,
                    scale: float, out_size: int) -> Tuple[np.ndarray, Tuple[int,int,int,int]]:
    H, W = frame.shape[:2]
    s = int(max(w, h) * scale)
    s = max(16, s)  # avoid too tiny
    x1 = int(cx - s//2); y1 = int(cy - s//2)
    x2 = x1 + s;      y2 = y1 + s
    x1 = max(0, min(W-1, x1)); y1 = max(0, min(H-1, y1))
    x2 = max(1, min(W,   x2)); y2 = max(1, min(H,   y2))
    patch = frame[y1:y2, x1:x2]
    patch = cv2.resize(patch, (out_size, out_size), interpolation=cv2.INTER_LINEAR)
    return patch, (x1, y1, x2, y2)

def farneback_flow(prev_gray: np.ndarray, curr_gray: np.ndarray) -> np.ndarray:
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, curr_gray, None,
        0.5, FLOW_NUM_LEVELS, FLOW_WIN_SIZE, FLOW_ITER, FLOW_POLY_N, FLOW_POLY_SIGMA, 0
    )
    return flow  # shape (H,W,2), components (u,v)

def estimate_omega(flow: np.ndarray) -> float:
    """
    Estimate signed rotation (image-plane) using vorticity-like measure.
    Remove translation first (subtract mean flow). Then average (dx*v - dy*u)/(dx^2+dy^2).
    Positive -> CCW, Negative -> CW.
    """
    H, W = flow.shape[:2]
    # remove translation
    mean_uv = flow.reshape(-1,2).mean(axis=0)
    flow_zm = flow - mean_uv  # translation-free

    # coordinate grid centered
    ys, xs = np.mgrid[0:H, 0:W]
    cx = (W-1)/2.0; cy = (H-1)/2.0
    dx = xs - cx; dy = ys - cy
    r2 = dx*dx + dy*dy

    u = flow_zm[...,0]; v = flow_zm[...,1]
    num = dx * v - dy * u  # z-component of r x v
    # avoid center singularity
    mask = r2 > 1.0
    if mask.sum() < (H*W*0.3):
        return 0.0
    val = (num[mask] / r2[mask]).mean()
    return float(val)

def decide_forward_backward(omega: float, vx_px_s: float) -> Tuple[str, float]:
    """
    Returns (label, confidence)
      label in {"forward","backward","undetermined"}
      confidence in [0,1] (based on |omega|; simple heuristic)
    Mapping:
      vx>0: CW -> forward, CCW -> backward
      vx<0: CCW -> forward, CW -> backward
      small |vx| -> undetermined
    """
    if abs(vx_px_s) < VX_THRESH_PX_S:
        # not enough horizontal motion to disambiguate "forward/backward"
        if abs(omega) >= OMEGA_THRESH:
            # we can still report CW/CCW via confidence, but label as undetermined
            return "undetermined", min(1.0, abs(omega) / (2*OMEGA_THRESH))
        return "undetermined", 0.0

    # omega sign: + = CCW, - = CW
    cw = (omega < -OMEGA_THRESH)
    ccw = (omega >  OMEGA_THRESH)
    if not (cw or ccw):
        return "undetermined", 0.0

    if vx_px_s > 0:   # moving right
        label = "forward" if cw else "backward"
    else:             # moving left
        label = "forward" if ccw else "backward"

    conf = min(1.0, abs(omega) / (2*OMEGA_THRESH))
    return label, conf

def draw_rotation_indicator(img, rect, label: str, conf: float, color):
    x1,y1,x2,y2 = rect
    # small arc/arrow in top-left of the rect
    cx = x1 + 28; cy = y1 + 28; r = 18
    # circle arc
    cv2.ellipse(img, (cx,cy), (r,r), 0, 30, 330, color, 2)
    # arrow head
    p1 = (int(cx + r*np.cos(np.deg2rad(30))), int(cy - r*np.sin(np.deg2rad(30))))
    p2 = (int(cx + (r+8)*np.cos(np.deg2rad(20))), int(cy - (r+8)*np.sin(np.deg2rad(20))))
    cv2.line(img, p1, p2, color, 2)
    # label
    txt = f"{label} ({conf:.2f})" if label != "undetermined" else "spin ?"
    cv2.putText(img, txt, (x1+8, y1-8 if y1-8>16 else y1+16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

# -----------------------
# Main
# -----------------------
def main():
    ensure_dirs(OUTPUTS)
    meta = get_video_metadata(str(VIDEO_IN))
    fps = meta["fps"] if meta["fps"] > 0 else 30.0
    width, height = meta["width"], meta["height"]

    ball = load_ball_track(BALL_CSV)
    writer = make_videowriter(str(OUT_VIDEO), width, height, fps=fps)

    prev_patch_gray = None
    prev_bx = prev_by = None
    ema_vx = None
    ema_omega = None

    with open(OUT_CSV, "w", newline="") as fc:
        wc = csv.writer(fc)
        wc.writerow([
            "frame_idx","time_s",
            "omega", "omega_ema",
            "vx_px_s","vx_ema_px_s",
            "label","confidence"
        ])

        for fi, frame in frames_iter(str(VIDEO_IN)):
            t = fi / fps
            disp = frame.copy()

            # Need a ball estimate for this frame
            bx = by = bw = bh = None
            if fi in ball:
                bx = ball[fi]["cx"]; by = ball[fi]["cy"]
                bw = ball[fi]["w"];  bh = ball[fi]["h"]

            label = "undetermined"
            conf  = 0.0
            omega = 0.0
            rect  = None

            if bx is not None and by is not None and bw and bh:
                patch_bgr, rect = crop_ball_patch(disp, bx, by, bw, bh, PATCH_SCALE, PATCH_SIZE)
                patch_gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)

                # compute flow if we have previous patch
                if prev_patch_gray is not None:
                    flow = farneback_flow(prev_patch_gray, patch_gray)
                    omega = estimate_omega(flow)
                    # EMA smoothing on omega
                    ema_omega = omega if ema_omega is None else (EMA_ALPHA*omega + (1-EMA_ALPHA)*ema_omega)
                else:
                    ema_omega = ema_omega if ema_omega is not None else 0.0

                # horizontal velocity (px/s) from ball center
                vx = None
                if prev_bx is not None:
                    vx = (bx - prev_bx) * fps
                    ema_vx = vx if ema_vx is None else (EMA_ALPHA*vx + (1-EMA_ALPHA)*ema_vx)

                # decide label
                vx_use = ema_vx if ema_vx is not None else (vx if vx is not None else 0.0)
                omg_use = ema_omega if ema_omega is not None else omega
                label, conf = decide_forward_backward(omg_use, vx_use)

                # draw box and indicator
                x1,y1,x2,y2 = rect
                clr = COLOR_NONE if label == "undetermined" else (COLOR_FWD if label=="forward" else COLOR_BACK)
                cv2.rectangle(disp, (x1,y1), (x2,y2), COLOR_BOX, 1)
                draw_rotation_indicator(disp, rect, label, conf, clr)

                # update prevs
                prev_patch_gray = patch_gray
                prev_bx, prev_by = bx, by
            else:
                # no ball; clear prev patch
                prev_patch_gray = None
                prev_bx = prev_by = None

            # HUD
            cv2.putText(disp, f"Frame {fi}  t={t:05.2f}s",
                        (10, height-12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TXT, 2, cv2.LINE_AA)
            writer.write(disp)

            wc.writerow([
                fi, f"{t:.4f}",
                f"{omega:.6f}", f"{ema_omega if ema_omega is not None else 0.0:.6f}",
                f"{(ema_vx if ema_vx is not None else 0.0):.3f}", f"{(ema_vx if ema_vx is not None else 0.0):.3f}",
                label, f"{conf:.3f}"
            ])

    writer.release()
    print(f"✅ Saved: {OUT_VIDEO}")
    print(f"✅ Saved: {OUT_CSV}")

if __name__ == "__main__":
    main()
