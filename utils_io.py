import os
import cv2
import ffmpeg
from pathlib import Path

def ensure_dirs(*dirs):
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)

def get_video_metadata(path: str):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    fps  = cap.get(cv2.CAP_PROP_FPS) or 0.0
    w    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n    = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur  = n / fps if fps > 0 else 0.0
    cap.release()
    return {"fps": fps, "width": w, "height": h, "frames": n, "duration_sec": dur}

def force_fps_ffmpeg(in_path: str, out_path: str, fps: int = 30):
    (
        ffmpeg
        .input(in_path)
        .output(out_path, r=fps, vcodec='libx264', acodec='aac', preset='fast', pix_fmt='yuv420p', movflags='+faststart')
        .overwrite_output()
        .run(quiet=True)
    )
    return out_path

def force_fps_opencv(in_path: str, out_path: str, fps: int = 30):
    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {in_path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
    ok, frame = cap.read()
    while ok:
        writer.write(frame)  # re-encode sequential frames at desired FPS
        ok, frame = cap.read()
    writer.release()
    cap.release()
    return out_path

def make_videowriter(out_path: str, width: int, height: int, fps: float = 30.0):
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    return cv2.VideoWriter(out_path, fourcc, fps, (width, height))

def frames_iter(path: str):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield idx, frame
        idx += 1
    cap.release()
