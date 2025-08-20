import csv
from pathlib import Path
import cv2
import numpy as np

from utils_io import (
    get_video_metadata,
    frames_iter,
    make_videowriter,
    ensure_dirs,
)

# ===================== CONFIG =====================
VIDEO_IN   = Path("../data/interim/video_30fps.mp4")
BALL_CSV   = Path("../outputs/overlays/ball_track.csv")       # from 02
POSE_CSV   = Path("../outputs/overlays/pose_keypoints.csv")   # from 03
OUTPUTS    = Path("../outputs/overlays")
OUT_VIDEO  = OUTPUTS / "phase3_touch+rotation.mp4"
OUT_TOUCH  = OUTPUTS / "touch_events.csv"
OUT_ROT    = OUTPUTS / "ball_rotation.csv"

# --- Touch detection params (recall-friendly) ---
ANKLE_VIS_THRESH     = 0.50
KNEE_VIS_THRESH      = 0.45
REQ_CONSEC_FRAMES    = 2
DYN_THRESH_FACTOR    = 1.15
FALLBACK_THRESH_PX   = 60
MARGIN_PX            = 6
COOLDOWN_FRAMES      = 8
USE_SPEED_VALIDATION = False
SPEED_EMA_ALPHA      = 0.5
MIN_SPEED_DELTA      = 50.0

# --- Rotation params (Log-Polar + Phase Correlation) ---
PATCH_SCALE        = 1.35     # crop around ball center
PATCH_SIZE         = 96       # patch resolution
EMA_ALPHA_ROT      = 0.65     # smoothing for angle & vx
OMEGA_THRESH       = 0.03     # radians/frame threshold for spin significance
LP_CONF_THRESH     = 0.10     # min phase-correlation response considered "good"
VX_DIR_UPDATE      = 8.0      # px/s: update horizontal dir sign if |vx| >= this
SIGN_CORRECTION    = 1        # set -1 if needed to flip CW/CCW sign

# --- Rotation display prefs (requested: only text, dynamic) ---
ALWAYS_SHOW_LABEL  = True     # always show Forward/Backward using last direction
DRAW_BALL_BOX      = False    # don't draw a box around ball
SHOW_ROT_DEBUG     = False    # no degrees/resp on video

# --- Player velocity (m/s) ---
POSE_VIS_TORSO     = 0.50     # min visibility for hips/shoulders
POSE_VIS_FALLBACK  = 0.45     # min visibility for knees/ankles
PLAYER_VEL_ALPHA   = 0.55     # EMA smoothing for player speed (px/s internally)
BALL_DIAM_M        = 0.22     # standard football diameter (meters)
SCALE_ALPHA        = 0.60     # smoothing for px-per-meter estimation
FORCE_PX_PER_M     = None     # e.g., 110.0 to override auto scaling; None -> auto from ball
VEL_TEXT_FRAMES    = 16       # frames to show "v=..." after a touch
DRAW_PLAYER_DOT    = True     # draw small dot at player center

# --- Visuals ---
COLOR_LEFT   = (50, 200, 255)
COLOR_RIGHT  = (255, 120, 50)
COLOR_BALL   = (0, 220, 255)
COLOR_TXT    = (235, 235, 235)
COLOR_PLAYER = (200, 255, 120)
SHOW_TOUCH_FLASH = False      # colored rings on touches (off)

# ===================== HELPERS =====================
def _to_float_or_none(v):
    if v is None: return None
    s = str(v).strip().lower()
    if s in {"", "none", "nan", "null", "na"}: return None
    try:
        return float(s)
    except ValueError:
        return None

def _to_float_or_zero(v):
    x = _to_float_or_none(v)
    return 0.0 if x is None else x

def load_ball_track(csv_path: Path):
    d = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fi = int(r["frame_idx"])
            d[fi] = {
                "cx": _to_float_or_none(r.get("x")),
                "cy": _to_float_or_none(r.get("y")),
                "w":  _to_float_or_none(r.get("w")),
                "h":  _to_float_or_none(r.get("h")),
                "observed": int(r.get("observed", "0")) if str(r.get("observed","0")).isdigit() else 0
            }
    return d

def _read_triplet(row, base):
    return (
        _to_float_or_none(row.get(f"{base}_x")),
        _to_float_or_none(row.get(f"{base}_y")),
        _to_float_or_zero(row.get(f"{base}_vis")),
    )

def load_pose(csv_path: Path):
    """
    Loads a tolerant dict per frame with as many landmarks as available:
      L_ANK,R_ANK,L_KNE,R_KNE, L_HIP,R_HIP, L_SHO,R_SHO
    Missing columns are set to (None,None,0.0)
    """
    d = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fi = int(r["frame_idx"])
            # ankles & knees
            L_ANK = _read_triplet(r, "L_ANK")
            R_ANK = _read_triplet(r, "R_ANK")
            L_KNE = _read_triplet(r, "L_KNEE")
            R_KNE = _read_triplet(r, "R_KNEE")
            # hips/shoulders (optional; may not exist in your CSV)
            L_HIP = _read_triplet(r, "L_HIP")
            R_HIP = _read_triplet(r, "R_HIP")
            L_SHO = _read_triplet(r, "L_SHOULDER")
            R_SHO = _read_triplet(r, "R_SHOULDER")

            d[fi] = {
                "L_ANK": L_ANK, "R_ANK": R_ANK,
                "L_KNE": L_KNE, "R_KNE": R_KNE,
                "L_HIP": L_HIP, "R_HIP": R_HIP,
                "L_SHO": L_SHO, "R_SHO": R_SHO,
            }
    return d

def select_leg_point(pose_row, leg: str):
    """leg in {'L','R'} -> (x,y,vis,src) where src in {'ANK','KNE',''}"""
    ank = pose_row.get(f"{leg}_ANK", (None,None,0.0))
    kne = pose_row.get(f"{leg}_KNE", (None,None,0.0))
    ax, ay, av = ank
    kx, ky, kv = kne
    if ax is not None and ay is not None and av >= ANKLE_VIS_THRESH:
        return (ax, ay, av, "ANK")
    if kx is not None and ky is not None and kv >= KNEE_VIS_THRESH:
        return (kx, ky, kv, "KNE")
    return (None, None, 0.0, "")

def pose_center(pose_row):
    """
    Robust player center: average of available hips/shoulders (preferred),
    else knees/ankles as fallback. Returns (cx, cy) or (None, None)
    """
    def acc(keys, vis_th):
        pts = []
        for k in keys:
            x,y,v = pose_row.get(k, (None,None,0.0))
            if x is not None and y is not None and v >= vis_th:
                pts.append((x,y))
        if not pts: return None
        pts = np.array(pts, dtype=np.float32)
        return float(pts[:,0].mean()), float(pts[:,1].mean())

    torso = acc(["L_HIP","R_HIP","L_SHO","R_SHO"], POSE_VIS_TORSO)
    if torso is not None: return torso
    legs = acc(["L_KNE","R_KNE","L_ANK","R_ANK"], POSE_VIS_FALLBACK)
    if legs is not None: return legs
    return (None, None)

def hypot(a, b): return float(np.hypot(a, b))

# ---------- Rotation helpers ----------
def crop_ball_patch(frame, cx, cy, w, h, scale, out_size):
    H, W = frame.shape[:2]
    s = int(max(w, h) * scale); s = max(16, s)
    x1 = int(cx - s//2); y1 = int(cy - s//2)
    x2 = x1 + s; y2 = y1 + s
    x1 = max(0, min(W-1, x1)); y1 = max(0, min(H-1, y1))
    x2 = max(1, min(W,   x2)); y2 = max(1, min(H,   y2))
    patch = frame[y1:y2, x1:x2]
    patch = cv2.resize(patch, (out_size, out_size), interpolation=cv2.INTER_LINEAR)
    return patch, (x1, y1, x2, y2)

def preprocess_patch(patch_bgr, out_size):
    """Gray + CLAHE + circular mask + Hanning window -> float32 [0,1]."""
    gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3,3), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4,4))
    gray = clahe.apply(gray)
    gray = cv2.resize(gray, (out_size, out_size), interpolation=cv2.INTER_LINEAR)
    h, w = gray.shape
    yy, xx = np.ogrid[:h, :w]
    cx, cy = (w-1)/2.0, (h-1)/2.0
    r = min(cx, cy) - 2
    mask = ((xx-cx)**2 + (yy-cy)**2) <= (r*r)
    win = np.outer(np.hanning(h), np.hanning(w))
    f = gray.astype(np.float32) / 255.0
    f *= win.astype(np.float32)
    f *= mask.astype(np.float32)
    return f

def logpolar_phase_rotation(prev_f, curr_f):
    """
    Estimate signed rotation angle (radians) between prev and curr patches
    using Log-Polar transform + phase correlation.
    Returns (angle_rad, response[0..1]).
    """
    h, w = prev_f.shape
    center = (w/2.0, h/2.0)
    r_max = min(center)
    M = w / np.log(r_max)
    lp_prev = cv2.logPolar(prev_f, center, M, cv2.WARP_FILL_OUTLIERS)
    lp_curr = cv2.logPolar(curr_f, center, M, cv2.WARP_FILL_OUTLIERS)
    (sx, sy), resp = cv2.phaseCorrelate(lp_prev, lp_curr)
    angle = -SIGN_CORRECTION * (sx / w) * (2.0 * np.pi)
    angle = ((angle + np.pi) % (2*np.pi)) - np.pi  # normalize to (-π, π]
    return float(angle), float(resp)

def draw_rotation_text(img, rect, label):
    """White 'Forward' / 'Backward' text with black outline. No shapes/boxes."""
    if label not in ("forward", "backward"):
        return
    x1, y1, x2, y2 = rect
    txt = "Forward" if label == "forward" else "Backward"
    ty = y1 - 8 if y1 - 8 > 18 else y1 + 22
    tx = x1 + 8
    cv2.putText(img, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

# ===================== MAIN =====================
def main():
    ensure_dirs(OUTPUTS)
    meta = get_video_metadata(str(VIDEO_IN))
    fps = meta["fps"] if meta["fps"] > 0 else 30.0
    W, H = meta["width"], meta["height"]

    ball = load_ball_track(BALL_CSV)
    pose = load_pose(POSE_CSV)
    writer = make_videowriter(str(OUT_VIDEO), W, H, fps=fps)

    # ---- Touch state ----
    left_count = right_count = 0
    cooldown = 0
    under = {"left": 0, "right": 0}
    prev_bx = prev_by = None
    speed_ema = None
    prev_speed = None
    flash_timer = 0
    flash_side = None
    last_touch_xy = None

    # ---- Rotation state ----
    prev_patch_f = None
    ema_vx = None
    ema_angle = None
    last_dir_sign = 1    # +1: right, -1: left
    last_label = None    # "forward"/"backward"

    # ---- Player velocity state (m/s) ----
    prev_pcx = prev_pcy = None
    player_speed_px_s_ema = None
    px_per_m_ema = None   # dynamic pixels-per-meter from ball size
    # Fixed scale override?
    px_per_m_fixed = float(FORCE_PX_PER_M) if FORCE_PX_PER_M is not None else None

    # Velocity text after touch
    vel_text_timer = 0
    vel_text_xy = None
    vel_text_str = ""

    with open(OUT_TOUCH, "w", newline="") as f_touch, open(OUT_ROT, "w", newline="") as f_rot:
        Wt = csv.writer(f_touch)
        Wr = csv.writer(f_rot)
        # Touch CSV now logs player speed in m/s only
        Wt.writerow([
            "frame_idx","time_s","side","distance_px","threshold_px",
            "ball_x","ball_y","ball_w","ball_h","ball_observed",
            "contact_x","contact_y","contact_src",
            "player_speed_m_s"
        ])
        Wr.writerow([
            "frame_idx","time_s","angle_raw_rad","angle_ema_rad",
            "ball_vx_ema_px_s","px_per_meter_est","player_speed_m_s","label","resp"
        ])

        for fi, frame in frames_iter(str(VIDEO_IN)):
            t = fi / fps
            disp = frame.copy()

            # ---------- BALL ----------
            bx = by = bw = bh = None
            bobs = 0
            if fi in ball:
                bx = ball[fi]["cx"]; by = ball[fi]["cy"]
                bw = ball[fi]["w"];  bh = ball[fi]["h"]
                bobs = ball[fi]["observed"]

            if bx is not None and by is not None:
                cv2.circle(disp, (int(bx), int(by)), 4, COLOR_BALL, -1)

            # Update dynamic px-per-meter from ball size (median-smoothed via EMA)
            if px_per_m_fixed is None:
                if bw and bh and bw > 0 and bh > 0:
                    d_px_inst = max(bw, bh)  # approx diameter in pixels
                    px_per_m_inst = d_px_inst / float(BALL_DIAM_M)  # px per meter
                    if px_per_m_ema is None:
                        px_per_m_ema = px_per_m_inst
                    else:
                        px_per_m_ema = SCALE_ALPHA*px_per_m_inst + (1.0 - SCALE_ALPHA)*px_per_m_ema
            # chosen scale to use this frame
            px_per_m_use = px_per_m_fixed if px_per_m_fixed is not None else px_per_m_ema

            # Ball velocity (for rotation mapping & old touch validation)
            ball_vx = 0.0
            if bx is not None and by is not None and prev_bx is not None and prev_by is not None:
                pxpf = hypot(bx - prev_bx, by - prev_by)
                speed_now = pxpf * fps
                speed_ema = speed_now if speed_ema is None else (SPEED_EMA_ALPHA*speed_now + (1-SPEED_EMA_ALPHA)*speed_ema)
                ball_vx = (bx - prev_bx) * fps
                ema_vx = ball_vx if ema_vx is None else (EMA_ALPHA_ROT*ball_vx + (1-EMA_ALPHA_ROT)*ema_vx)
                if abs(ema_vx) >= VX_DIR_UPDATE:
                    last_dir_sign = 1 if ema_vx > 0 else -1
            prev_bx, prev_by = bx, by

            # ---------- PLAYER CENTER + VELOCITY (m/s) ----------
            pr = pose.get(fi, {})
            pcx, pcy = pose_center(pr)
            if pcx is not None and pcy is not None and DRAW_PLAYER_DOT:
                cv2.circle(disp, (int(pcx), int(pcy)), 4, COLOR_PLAYER, -1)

            if pcx is not None and pcy is not None and prev_pcx is not None and prev_pcy is not None:
                dpx = hypot(pcx - prev_pcx, pcy - prev_pcy)
                player_speed_px_s = dpx * fps
                if player_speed_px_s_ema is None:
                    player_speed_px_s_ema = player_speed_px_s
                else:
                    player_speed_px_s_ema = PLAYER_VEL_ALPHA*player_speed_px_s + (1-PLAYER_VEL_ALPHA)*player_speed_px_s_ema
            prev_pcx, prev_pcy = pcx, pcy

            # Convert to m/s using current scale
            player_speed_m_s = None
            if player_speed_px_s_ema is not None and px_per_m_use is not None and px_per_m_use > 0:
                player_speed_m_s = player_speed_px_s_ema / px_per_m_use

            # ---------- TOUCH DETECTION ----------
            lax, lay, lav, lsrc = select_leg_point(pr, "L")
            rax, ray, rav, rsrc = select_leg_point(pr, "R")
            left_ok  = (lax is not None and lay is not None)
            right_ok = (rax is not None and ray is not None)
            if left_ok:  cv2.circle(disp, (int(lax), int(lay)), 5, COLOR_LEFT, -1)
            if right_ok: cv2.circle(disp, (int(rax), int(ray)), 5, COLOR_RIGHT, -1)

            dl = dr = None
            if bx is not None and by is not None:
                if left_ok:  dl = hypot(bx - lax, by - lay)
                if right_ok: dr = hypot(bx - rax, by - ray)

            dyn_thr = FALLBACK_THRESH_PX
            if bw and bh and bw > 0 and bh > 0:
                dyn_thr = max(FALLBACK_THRESH_PX, DYN_THRESH_FACTOR * max(bw, bh))

            under["left"]  = under["left"]+1  if (dl is not None and dl <= dyn_thr) else 0
            under["right"] = under["right"]+1 if (dr is not None and dr <= dyn_thr) else 0

            if cooldown > 0:
                cooldown -= 1
            else:
                cand = []
                if under["left"]  >= REQ_CONSEC_FRAMES and dl is not None:  cand.append(("left",  dl, (lax, lay), lsrc))
                if under["right"] >= REQ_CONSEC_FRAMES and dr is not None:  cand.append(("right", dr, (rax, ray), rsrc))
                if cand:
                    cand.sort(key=lambda x: x[1])
                    chosen = cand[0]
                    if len(cand) >= 2 and dl is not None and dr is not None:
                        other = cand[1]
                        if chosen[1] > other[1] - MARGIN_PX:
                            chosen = None
                    if chosen and USE_SPEED_VALIDATION and (speed_ema is not None and prev_speed is not None):
                        if abs(speed_ema - prev_speed) < MIN_SPEED_DELTA:
                            chosen = None
                    if chosen:
                        side, dmin, cxy, csrc = chosen
                        if side == "left": left_count  += 1
                        else:              right_count += 1
                        cooldown = COOLDOWN_FRAMES

                        # Prepare velocity label near ball (m/s)
                        if bx is not None and by is not None:
                            vel_text_xy = (int(bx), int(by))
                            if player_speed_m_s is not None:
                                vel_text_str = f"v={player_speed_m_s:.2f} m/s"
                            else:
                                vel_text_str = "v=-- m/s"
                            vel_text_timer = VEL_TEXT_FRAMES

                        # Write touch row (m/s)
                        Wt.writerow([
                            fi, f"{t:.4f}", side, f"{dmin:.2f}", f"{dyn_thr:.2f}",
                            f"{bx:.2f}" if bx is not None else "", f"{by:.2f}" if by is not None else "",
                            f"{bw:.2f}" if bw is not None else "", f"{bh:.2f}" if bh is not None else "", bobs,
                            cxy[0] if cxy else "", cxy[1] if cxy else "", csrc,
                            f"{player_speed_m_s:.3f}" if player_speed_m_s is not None else ""
                        ])

            # HUD counters + debug distances
            cv2.putText(disp, f"Left: {left_count}",  (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_LEFT, 2, cv2.LINE_AA)
            cv2.putText(disp, f"Right: {right_count}", (W-220, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_RIGHT, 2, cv2.LINE_AA)
            dbg = []
            if dl is not None: dbg.append(f"L={dl:.1f}px")
            if dr is not None: dbg.append(f"R={dr:.1f}px")
            dbg.append(f"thr={dyn_thr:.0f}")
            if px_per_m_use is not None:
                dbg.append(f"scale~{px_per_m_use:.1f}px/m")
            cv2.putText(disp, " | ".join(dbg), (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_TXT, 2, cv2.LINE_AA)

            # Player velocity HUD (top-center) in m/s
            if player_speed_m_s is not None:
                vtxt = f"Player v: {player_speed_m_s:.2f} m/s"
                tsize, _ = cv2.getTextSize(vtxt, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                tx = (W - tsize[0]) // 2
                cv2.putText(disp, vtxt, (tx, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30,30,30), 3, cv2.LINE_AA)
                cv2.putText(disp, vtxt, (tx, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)

            # Optional touch flash ring (disabled by default)
            if SHOW_TOUCH_FLASH and flash_timer > 0 and last_touch_xy is not None:
                clr = COLOR_LEFT if flash_side == "left" else COLOR_RIGHT
                cv2.circle(disp, last_touch_xy, 20, clr, 3)
                cv2.putText(disp, f"{flash_side.upper()} TOUCH!", (last_touch_xy[0]+12, last_touch_xy[1]-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, clr, 2, cv2.LINE_AA)
                flash_timer -= 1

            # Velocity text at touch location (m/s)
            if vel_text_timer > 0 and vel_text_xy is not None:
                vx_txt, vy_txt = vel_text_xy
                cv2.putText(disp, vel_text_str, (vx_txt+10, vy_txt-12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,0,0), 3, cv2.LINE_AA)
                cv2.putText(disp, vel_text_str, (vx_txt+10, vy_txt-12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2, cv2.LINE_AA)
                vel_text_timer -= 1

            # ---------- ROTATION (text-only: Forward/Backward) ----------
            angle_raw = 0.0
            resp = 0.0
            rect = None
            label = last_label if last_label is not None else "forward"  # default display

            if bx is not None and by is not None and bw and bh:
                patch_bgr, rect = crop_ball_patch(disp, bx, by, bw, bh, PATCH_SCALE, PATCH_SIZE)
                curr_f = preprocess_patch(patch_bgr, PATCH_SIZE)

                if prev_patch_f is not None:
                    angle_raw, resp = logpolar_phase_rotation(prev_patch_f, curr_f)
                    ema_angle = angle_raw if ema_angle is None else (EMA_ALPHA_ROT*angle_raw + (1-EMA_ALPHA_ROT)*ema_angle)

                    # Determine spin sign (ignore tiny angles)
                    spin_sign = 0
                    if abs(ema_angle) >= OMEGA_THRESH and resp >= LP_CONF_THRESH:
                        spin_sign = 1 if ema_angle > 0 else -1

                    # Map to Forward/Backward using last_dir_sign (persistent)
                    if spin_sign != 0:
                        if last_dir_sign > 0:   # moving right recently
                            label = "forward" if spin_sign < 0 else "backward"   # CW -> forward
                        else:                   # moving left recently
                            label = "forward" if spin_sign > 0 else "backward"   # CCW -> forward
                        last_label = label

                    # Draw just the text label
                    if rect is not None:
                        if DRAW_BALL_BOX:
                            x1, y1, x2, y2 = rect
                            cv2.rectangle(disp, (x1, y1), (x2, y2), (80, 80, 80), 1)
                        draw_rotation_text(disp, rect, label)

                    # Optional debug
                    if SHOW_ROT_DEBUG and rect is not None:
                        x1, y1, x2, y2 = rect
                        cv2.putText(disp, f"ang={np.degrees(ema_angle):+.1f}  resp={resp:.2f}  dir={last_dir_sign:+d}",
                                    (x1+8, y2+16 if y2+16 < H-6 else y1+16),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TXT, 2, cv2.LINE_AA)
                else:
                    ema_angle = 0.0

                prev_patch_f = curr_f
            else:
                prev_patch_f = None

            # Footer + write
            cv2.putText(disp, f"Frame {fi}  t={t:05.2f}s", (10, H-12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TXT, 2, cv2.LINE_AA)
            writer.write(disp)

            # CSV rows (per-frame rotation + speeds/scales)
            Wr.writerow([
                fi, f"{t:.4f}",
                f"{angle_raw:.6f}",
                f"{ema_angle if ema_angle is not None else 0.0:.6f}",
                f"{ema_vx if ema_vx is not None else 0.0:.3f}",
                f"{px_per_m_use:.2f}" if px_per_m_use is not None else "",
                f"{player_speed_m_s:.3f}" if player_speed_m_s is not None else "",
                label, f"{resp:.3f}"
            ])

    writer.release()
    print(f"✅ Saved video: {OUT_VIDEO}")
    print(f"✅ Saved touch CSV: {OUT_TOUCH}")
    print(f"✅ Saved rotation CSV: {OUT_ROT}")

if __name__ == "__main__":
    main()
