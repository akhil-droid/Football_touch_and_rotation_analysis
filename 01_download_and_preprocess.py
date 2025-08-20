import os
from pathlib import Path
from pytube import YouTube
import shutil
import subprocess

from utils_io import (
    ensure_dirs,
    get_video_metadata,
    force_fps_ffmpeg,
    force_fps_opencv,
    make_videowriter,
    frames_iter
)

# ---- CONFIG ----
YOUTUBE_URL = "https://www.youtube.com/watch?v=k9gRgg_tW24"
DATA_RAW = Path("../data/raw")
DATA_INTERIM = Path("../data/interim")
DATA_PROCESSED = Path("../data/processed")
OUTPUTS = Path("../outputs/overlays")
TARGET_FPS = 30

def has_ffmpeg():
    try:
        subprocess.run(["ffmpeg", "-version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        return True
    except Exception:
        return False

# def download_youtube(url: str, out_dir: Path) -> Path:
#     yt = YouTube(url)
#     stream = yt.streams.filter(progressive=True, file_extension="mp4").order_by('resolution').desc().first()
#     out_path = stream.download(output_path=str(out_dir))
#     return Path(out_path)

def download_youtube(url: str, out_dir: Path) -> Path:
    """
    Robust YouTube downloader.
    1) Try pytube progressive MP4 (simple, no ffmpeg merge needed).
    2) Fallback to yt-dlp. If ffmpeg is available, merge best video+audio to MP4.
       If not, grab best progressive MP4.
    Returns the final local file path.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # -------- Try pytube first --------
    try:
        from pytube import YouTube
        yt = YouTube(url)
        # Prefer progressive MP4 (video+audio in one file).
        stream = (yt.streams.filter(progressive=True, file_extension="mp4")
                  .order_by('resolution').desc().first())
        if stream:
            path = stream.download(output_path=str(out_dir))
            return Path(path)
        else:
            # Fall back to highest video-only mp4 (rarely needed; we’ll let yt-dlp handle merges instead)
            raise RuntimeError("No progressive MP4 stream found via pytube; using yt-dlp fallback.")
    except Exception as e:
        print(f"[pytube] Download failed or unavailable ({e}). Falling back to yt-dlp…")

    # -------- Fallback: yt-dlp --------
    try:
        import yt_dlp
        ydl_has_ffmpeg = has_ffmpeg()
        out_tmpl = str(out_dir / "%(id)s.%(ext)s")

        # If ffmpeg is available, download best video+audio and merge to MP4.
        # If not, prefer a single progressive MP4 file. Fall back to best if MP4 unavailable.
        if ydl_has_ffmpeg:
            fmt = 'bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/best'
            merge_output = 'mp4'
        else:
            fmt = 'b[ext=mp4]/best[ext=mp4]/b'
            merge_output = None  # no merging without ffmpeg

        ydl_opts = {
            'format': fmt,
            'merge_output_format': merge_output,
            'outtmpl': out_tmpl,
            'noprogress': True,
            'quiet': True,
        }

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            vid_id = info.get('id', 'video')
            candidate_mp4 = out_dir / f"{vid_id}.mp4"
            if candidate_mp4.exists():
                return candidate_mp4

            prepared = Path(ydl.prepare_filename(info))
            if prepared.exists():
                return prepared

            # last resort: newest file in the folder
            newest = max(out_dir.glob("*.*"), key=lambda p: p.stat().st_mtime)
            return newest

    except Exception as e:
        raise RuntimeError(f"[yt-dlp] Failed to download video: {e}")


def main():
    ensure_dirs(DATA_RAW, DATA_INTERIM, DATA_PROCESSED, OUTPUTS)

    # 1) Download
    print("[1/5] Downloading YouTube video…")
    raw_path = download_youtube(YOUTUBE_URL, DATA_RAW)
    print(f"Downloaded: {raw_path}")

    # 2) Normalize container/fps to MP4 @ 30fps
    normalized_path = DATA_INTERIM / "video_30fps.mp4"
    print("[2/5] Normalizing to 30fps MP4…")
    try:
        if has_ffmpeg():
            force_fps_ffmpeg(str(raw_path), str(normalized_path), TARGET_FPS)
        else:
            print("FFmpeg not found; using OpenCV fallback (slower, but OK).")
            force_fps_opencv(str(raw_path), str(normalized_path), TARGET_FPS)
    except Exception as e:
        raise RuntimeError(f"Failed to normalize video: {e}")

    # 3) Metadata
    print("[3/5] Reading metadata…")
    meta = get_video_metadata(str(normalized_path))
    print(f"Metadata: {meta}")

    # 4) Frame extraction pipeline (demonstration)
    print("[4/5] Testing frame generator (read a few frames)…")
    sample_count = 0
    for idx, frame in frames_iter(str(normalized_path)):
        sample_count += 1
        if sample_count >= 5:
            break
    print(f"Read {sample_count} frames successfully.")

    # 5) Prepare a VideoWriter for future overlays
    print("[5/5] Creating a sample writer…")
    writer_path = OUTPUTS / "overlay_demo_init.mp4"
    writer = make_videowriter(str(writer_path), meta["width"], meta["height"], fps=TARGET_FPS)
    writer.release()
    print(f"Writer ready (empty file created): {writer_path}")

    print("✅ Phase 1 complete.")

if __name__ == "__main__":
    main()
