import csv
from pathlib import Path
from collections import deque
import cv2
import numpy as np

from utils_io import (
    get_video_metadata,
    frames_iter,
    make_videowriter,
    ensure_dirs,
)

# -----------------------
# CONFIG (tuned for better recall)
# -----------------------
VIDEO_IN   = Path("../data/interim/video_30fps.mp4")
BALL_CSV   = Path("../outputs/overlays/ball_track.csv")       # from 02
POSE_CSV   = Path("../outputs/overlays/pose_keypoints.csv")   # from 03
OUTPUTS    = Path("../outputs/overlays")
OUT_VIDEO  = OUTPUTS / "phase3_touch_detection.mp4"
OUT_CSV    = OUTPUTS / "touch_events.csv"

# Visibility & gating
ANKLE_VIS_THRESH     = 0.50         # ankle must be at least this visible to use
KNEE_VIS_THRESH      = 0.45         # knee fallback if ankle not usable
REQ_CONSEC_FRAMES    = 2            # need 2 consecutive frames under threshold to count

# Proximity threshold: dynamic (k * ball_diameter) with fallback pixels
DYN_THRESH_FACTOR    = 1.15         # a bit more generous than before
FALLBACK_THRESH_PX   = 60           # minimum absolute threshold
MARGIN_PX            = 6            # chosen leg should be this many px closer than the other (if both visible)

# Cooldown so one kick doesn't count multiple times
COOLDOWN_FRAMES      = 8

# Speed-change validation (DISABLED by default; enable if too many false positives)
USE_SPEED_VALIDATION = False
SPEED_EMA_ALPHA      = 0.5
MIN_SPEED_DELTA      = 50.0         # px/s (only used if USE_SPEED_VALIDATION=True)

# Drawing colors
COLOR_LEFT  = (50, 200, 255)
COLOR_RIGHT = (255, 120, 50)
COLOR_BALL  = (0, 220, 255)
COLOR_TXT   = (235, 235, 235)

# -----------------------
# Robust parsers
# -----------------------
def _to_float_or_none(v):
    if v is None:
        return None
    s = str(v).strip()
    if s == "" or s.lower() in {"none", "nan", "null", "na"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None

def _to_float_or_zero(v):
    x = _to_float_or_none(v)
    return 0.0 if x is None else x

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

def load_pose(csv_path: Path):
    data = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            fi = int(r["frame_idx"])
            # ankles
            lax = _to_float_or_none(r.get("L_ANK_x")); lay = _to_float_or_none(r.get("L_ANK_y")); lav = _to_float_or_zero(r.get("L_ANK_vis"))
            rax = _to_float_or_none(r.get("R_ANK_x")); ray = _to_float_or_none(r.get("R_ANK_y")); rav = _to_float_or_zero(r.get("R_ANK_vis"))
            # knees (fallback)
            lkx = _to_float_or_none(r.get("L_KNEE_x")); lky = _to_float_or_none(r.get("L_KNEE_y")); lkv = _to_float_or_zero(r.get("L_KNEE_vis"))
            rkx = _to_float_or_none(r.get("R_KNEE_x")); rky = _to_float_or_none(r.get("R_KNEE_y")); rkv = _to_float_or_zero(r.get("R_KNEE_vis"))
            data[fi] = {
                "L_ANK": (lax, lay, lav), "R_ANK": (rax, ray, rav),
                "L_KNE": (lkx, lky, lkv), "R_KNE": (rkx, rky, rkv),
            }
    return data

def hypot(a, b): return float(np.hypot(a, b))

# Choose best point per leg (ankle if good, else knee if decent)
def select_leg_point(pose_row, leg: str):
    """
    leg in {"L","R"}; returns (x,y,vis,src) where src is "ANK" or "KNE", or (None,None,0.0,"")
    """
    ank = pose_row.get(f"{leg}_ANK", (None,None,0.0))
    kne = pose_row.get(f"{leg}_KNE", (None,None,0.0))
    ax, ay, av = ank
    kx, ky, kv = kne

    if ax is not None and ay is not None and av >= ANKLE_VIS_THRESH:
        return (ax, ay, av, "ANK")
    if kx is not None and ky is not None and kv >= KNEE_VIS_THRESH:
        return (kx, ky, kv, "KNE")
    # otherwise unusable
    return (None, None, 0.0, "")

# -----------------------
# Main
# -----------------------
def main():
    ensure_dirs(OUTPUTS)

    meta = get_video_metadata(str(VIDEO_IN))
    fps = meta["fps"] if meta["fps"] > 0 else 30.0
    width, height = meta["width"], meta["height"]

    ball = load_ball_track(BALL_CSV)
    pose = load_pose(POSE_CSV)
    writer = make_videowriter(str(OUT_VIDEO), width, height, fps=fps)

    left_count = right_count = 0
    cooldown = 0

    # consecutive-under-threshold trackers
    under = {"left": 0, "right": 0}

    # speed (optional)
    prev_bx = prev_by = None
    speed_ema = None
    prev_speed = None

    # flash UI
    flash_timer = 0
    flash_side  = None
    last_touch_xy = None

    with open(OUT_CSV, "w", newline="") as fev:
        wev = csv.writer(fev)
        wev.writerow([
            "frame_idx","time_s","side","distance_px","threshold_px",
            "ball_x","ball_y","ball_w","ball_h","ball_observed",
            "contact_point_x","contact_point_y","contact_src",  # ANK/KNE
            "speed_px_s_before","speed_px_s_after"
        ])

        for fi, frame in frames_iter(str(VIDEO_IN)):
            t = fi / fps
            disp = frame.copy()

            # --- ball ---
            bx = by = bw = bh = None
            bobs = 0
            if fi in ball:
                bx = ball[fi]["cx"]; by = ball[fi]["cy"]; bw = ball[fi]["w"]; bh = ball[fi]["h"]; bobs = ball[fi]["observed"]

            if bx is not None and by is not None:
                cv2.circle(disp, (int(bx), int(by)), 5, COLOR_BALL, -1)

            # ball speed
            speed_now = None
            if bx is not None and by is not None and prev_bx is not None and prev_by is not None:
                px_per_frame = hypot(bx - prev_bx, by - prev_by)
                speed_now = px_per_frame * fps
                speed_ema = speed_now if speed_ema is None else (SPEED_EMA_ALPHA*speed_now + (1-SPEED_EMA_ALPHA)*speed_ema)
            prev_bx, prev_by = bx, by

            # --- leg points (with fallback) ---
            L = pose.get(fi, {})
            lax, lay, lav, lsrc = select_leg_point(L, "L")
            rax, ray, rav, rsrc = select_leg_point(L, "R")

            left_ok  = (lax is not None and lay is not None)
            right_ok = (rax is not None and ray is not None)

            if left_ok:  cv2.circle(disp, (int(lax), int(lay)), 5, COLOR_LEFT, -1)
            if right_ok: cv2.circle(disp, (int(rax), int(ray)), 5, COLOR_RIGHT, -1)

            # distances
            dl = dr = None
            if bx is not None and by is not None:
                if left_ok:  dl = hypot(bx - lax, by - lay)
                if right_ok: dr = hypot(bx - rax, by - ray)

            # threshold
            dyn_thresh = FALLBACK_THRESH_PX
            if bw and bh and bw > 0 and bh > 0:
                dyn_thresh = max(FALLBACK_THRESH_PX, DYN_THRESH_FACTOR * max(bw, bh))

            # update under-threshold counters
            if dl is not None and dl <= dyn_thresh:
                under["left"] += 1
            else:
                under["left"] = 0
            if dr is not None and dr <= dyn_thresh:
                under["right"] += 1
            else:
                under["right"] = 0

            # Decide contact
            touch_side = None
            touch_dist = None
            contact_xy = None
            contact_src = ""

            if cooldown > 0:
                cooldown -= 1
            else:
                # Candidate if has enough consecutive frames under threshold
                cand = []
                if under["left"]  >= REQ_CONSEC_FRAMES and dl is not None:  cand.append(("left",  dl, (lax, lay), lsrc))
                if under["right"] >= REQ_CONSEC_FRAMES and dr is not None:  cand.append(("right", dr, (rax, ray), rsrc))

                if cand:
                    # if both trigger, pick closer; also require margin if both visible
                    cand.sort(key=lambda x: x[1])
                    chosen = cand[0]

                    # margin rule (only if both legs have distances)
                    if len(cand) >= 2 and dl is not None and dr is not None:
                        other = cand[1]
                        if chosen[1] > other[1] - MARGIN_PX:
                            # too close to distinguish — skip this frame
                            chosen = None

                    # speed validation (optional)
                    if chosen and USE_SPEED_VALIDATION and (speed_ema is not None and prev_speed is not None):
                        if abs(speed_ema - prev_speed) < MIN_SPEED_DELTA:
                            chosen = None

                    if chosen:
                        side, dmin, cxy, csrc = chosen
                        touch_side = side
                        touch_dist = dmin
                        contact_xy = cxy
                        contact_src = csrc

                        # update counters/UI
                        if side == "left":
                            left_count += 1
                        else:
                            right_count += 1
                        cooldown = COOLDOWN_FRAMES
                        last_touch_xy = (int(bx), int(by)) if (bx is not None and by is not None) else None
                        flash_side = side
                        flash_timer = 10

                        # write event
                        wev.writerow([
                            fi, f"{t:.4f}", side, f"{touch_dist:.2f}", f"{dyn_thresh:.2f}",
                            f"{bx:.2f}" if bx is not None else "", f"{by:.2f}" if by is not None else "",
                            f"{bw:.2f}" if bw is not None else "", f"{bh:.2f}" if bh is not None else "", bobs,
                            contact_xy[0] if contact_xy else "", contact_xy[1] if contact_xy else "", contact_src,
                            f"{prev_speed:.2f}" if prev_speed is not None else "", f"{speed_ema:.2f}" if speed_ema is not None else ""
                        ])

            # HUD
            cv2.putText(disp, f"Left: {left_count}",  (10, 28),  cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_LEFT, 2, cv2.LINE_AA)
            cv2.putText(disp, f"Right: {right_count}", (width-220, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_RIGHT, 2, cv2.LINE_AA)

            # Debug distances
            ydbg = 56
            dbg = []
            if dl is not None: dbg.append(f"L={dl:.1f}px")
            if dr is not None: dbg.append(f"R={dr:.1f}px")
            dbg.append(f"thr={dyn_thresh:.0f}")
            cv2.putText(disp, " | ".join(dbg), (10, ydbg), cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_TXT, 2, cv2.LINE_AA)

            # Flash ring on touch
            if flash_timer > 0 and last_touch_xy is not None:
                clr = COLOR_LEFT if flash_side == "left" else COLOR_RIGHT
                cv2.circle(disp, last_touch_xy, 20, clr, 3)
                cv2.putText(disp, f"{flash_side.upper()} TOUCH!", (last_touch_xy[0]+12, last_touch_xy[1]-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, clr, 2, cv2.LINE_AA)
                flash_timer -= 1

            # Footer
            cv2.putText(disp, f"Frame {fi}  t={t:05.2f}s", (10, height-12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TXT, 2, cv2.LINE_AA)

            writer.write(disp)
            prev_speed = speed_ema if speed_ema is not None else prev_speed

    writer.release()
    print(f"✅ Saved: {OUT_VIDEO}")
    print(f"✅ Saved: {OUT_CSV}")

if __name__ == "__main__":
    main()
