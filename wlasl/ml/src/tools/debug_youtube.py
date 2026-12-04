"""
Why do ~22% of the YouTube clips have no hand?  Test: does the bbox from the csv fit the
video we download?  For a few YouTube rows we download the video the way wlasl_extract.py
does (<=480p) and also in higher quality (video only, up to 1080p), then print the video size
next to the bbox and save a picture with the bbox drawn on it (folder debug_yt/).

Run (inside the .venv, needs internet):   python debug_youtube.py
"""

import os
import subprocess  # nosec B404
import sys
import tempfile

import cv2
import pandas as pd

N_BAD, N_GOOD = 5, 2
FORMATS = {
    "480p (current)": "best[height<=480][ext=mp4]/best[height<=480]/best",
    "up to 1080p": "bestvideo[height<=1080][vcodec^=avc1]/bestvideo[height<=1080][ext=mp4]/bestvideo[height<=1080]",
}


def download(url, path, fmt):
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--remote-components",
        "ejs:github",
        "-f",
        fmt,
        "--no-playlist",
        "-q",
        "--socket-timeout",
        "30",
        "-o",
        path,
        url,
    ]
    try:
        p = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=300)  # nosec B603
    except Exception as e:  # noqa: BLE001 - report any failure to the user
        return False, type(e).__name__
    ok = p.returncode == 0 and os.path.exists(path) and os.path.getsize(path) > 0
    return ok, "" if ok else (p.stderr.strip().splitlines() or ["?"])[-1][:120]


def inspect(path, row, tag, out_dir):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return "cannot open (codec?)"
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fs, fe = int(row.frame_start), int(row.frame_end)
    mid = (fs - 1 + (fe if fe > 0 else n)) // 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, mid))
    ok, frame = cap.read()
    cap.release()
    x1, y1, x2, y2 = int(row.x1), int(row.y1), int(row.x2), int(row.y2)
    fits = x2 <= w and y2 <= h
    if ok:
        cv2.rectangle(
            frame, (max(0, x1), max(0, y1)), (min(w - 1, x2), min(h - 1, y2)), (0, 0, 255), 3
        )
        name = f"{row.video_id}_{row.gloss}_{tag.split()[0]}.jpg"
        cv2.imwrite(os.path.join(out_dir, name), frame)
    return (
        f"video {w}x{h}, {fps:.0f} fps, {n} frames | bbox fits inside video: "
        f"{'YES' if fits else 'NO'} | clip range inside video: {'YES' if (fe <= n and fs <= n) else 'NO'}"
    )


def main():
    meta = pd.read_csv("checked100/wlasl100_ok.csv", dtype={"video_id": str})
    log = pd.read_csv("kp2000/keypoints_log.csv", dtype={"video_id": str}).rename(
        columns={"status": "kp_status"}
    )
    m = meta.merge(log[["video_id", "kp_status", "hand_frac"]], on="video_id")
    m = m[m.kp_status == "ok"].copy()
    m["hand_frac"] = m.hand_frac.astype(float)
    col = "video_url" if "video_url" in m.columns else "url"
    yt = m[m[col].str.contains("youtu")]
    bad = yt[yt.hand_frac == 0].drop_duplicates(col).head(N_BAD)
    good = yt[yt.hand_frac > 0.4].drop_duplicates(col).head(N_GOOD)
    os.makedirs("debug_yt", exist_ok=True)

    for kind, rows in (("NO HAND", bad), ("HAND OK", good)):
        for row in rows.itertuples():
            print(
                f"\n[{kind}] id={row.video_id} gloss={row.gloss}  bbox=({row.x1},{row.y1},{row.x2},{row.y2})"
                f"  frames {row.frame_start}..{row.frame_end}  csv fps={row.fps}"
            )
            for tag, fmt in FORMATS.items():
                tmp = tempfile.mkdtemp(prefix="dbg_")
                path = os.path.join(tmp, "v.mp4")
                ok, err = download(getattr(row, col), path, fmt)
                print(
                    f"   {tag:15s}: "
                    + (inspect(path, row, tag, "debug_yt") if ok else f"download failed: {err}")
                )
    print("\nimages saved in debug_yt/  (red rectangle = bbox from the csv)")


if __name__ == "__main__":
    main()
