"""
WLASL -> keypoints. For every row: download the video, crop it with the row's bbox,
cut it to [frame_start, frame_end], run MediaPipe Holistic, save a .npy file,
then DELETE the video. Only the small .npy files stay on disk.

Install once (versions matter, newer mediapipe removed the API used here):
  py -m pip install mediapipe==0.10.21 "numpy<2" opencv-python==4.11.0.86 pandas requests yt-dlp

YouTube also needs a JavaScript runtime (deno) installed:
  winget install DenoLand.Deno

YouTube bbox fix: the bbox columns are in pixels of the ORIGINAL video (often 1280x720), so a
360p download makes the crop land in the wrong place. For YouTube links the script now guesses the
original height from the bbox, downloads video-only at that height, and rescales the bbox if the
height it got is different. To redo YouTube rows that were already extracted the old way:
  py wlasl_extract.py --csv checked100/wlasl100_ok.csv --out_dir kp2000 --redo_youtube
(it is resumable, and a clip that was ok is never replaced by a failure)

Run (run the 2000 file once; 100/300/1000 are produced from it automatically):
  py wlasl_extract.py --csv checked2000/wlasl2000_ok.csv --out_dir kp2000

Each .npy has shape (T, 258) float32 per frame:
  pose 33 x (x, y, z, visibility) = 132
  left hand 21 x (x, y, z)        = 63
  right hand 21 x (x, y, z)       = 63
Coordinates are normalised (0-1) relative to the bbox crop. Undetected parts are zeros.

Outputs in out_dir:
  keypoints/<video_id>.npy
  keypoints_log.csv                 status per row (resume-friendly)
  <name>_kp_verified.csv            rows with a usable keypoint file (+ kp_path, n_frames, hand_frac)
  <name>_{train,val,test}_kp.csv
  wlasl{100,300,1000,2000}_{train,val,test}_kp.csv   subsets by label (when the csv has 'label')
  preview/                          a few cropped first frames to eyeball that the bbox is right
"""

import argparse
import faulthandler
import hashlib
import os
import shutil
import subprocess  # nosec B404
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed

faulthandler.enable()  # a hard crash in OpenCV/MediaPipe prints where it happened (also in workers)

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402

UA = {"User-Agent": "Mozilla/5.0"}
FEATURES = 258
_HOL = None


# ---------------------------------------------------------------- downloading
def is_youtube(url):
    return "youtube.com" in url or "youtu.be" in url


def get_web(url, path):
    r = requests.get(url, headers=UA, stream=True, timeout=30, allow_redirects=True)
    if r.status_code != 200:
        return f"http_{r.status_code}"
    if "text/html" in r.headers.get("Content-Type", "").lower():
        return "html_page"
    with open(path, "wb") as f:
        f.writelines(r.iter_content(1 << 16))
    return None


STD_HEIGHTS = (360, 480, 720, 1080, 1440, 2160)


def guess_ref_height(rows):
    """Height of the video the bbox was computed on. The bbox usually reaches the bottom of the
    frame, so the smallest standard height that contains every bbox is the best guess."""
    boxes = [r["bbox"] for r in rows if r["bbox"] is not None]
    if not boxes:
        return None
    need_h = max(max(float(b[3]), float(b[2]) * 9 / 16) for b in boxes)
    for h in STD_HEIGHTS:
        if h >= need_h:
            return h
    return STD_HEIGHTS[-1]


def get_youtube(url, path, height):
    # "--remote-components ejs:github" lets yt-dlp download the JS challenge solver
    # (needs deno installed). Without it YouTube returns "Requested format is not available".
    # Video only (no audio, no ffmpeg needed); h264 first because OpenCV reads it reliably.
    fmt = (
        f"bestvideo[height<={height}][vcodec^=avc1]/bestvideo[height<={height}][ext=mp4]/"
        f"bestvideo[height<={height}]/best[height<={height}]/best"
    )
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
    p = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=600)  # nosec B603
    return None if p.returncode == 0 else "yt_dlp_failed"


# ----------------------------------------------------------------- keypoints
def holistic():
    global _HOL
    if _HOL is None:
        import mediapipe as mp

        _HOL = mp.solutions.holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            refine_face_landmarks=False,
        )
    else:
        _HOL.reset()  # forget tracking state from the previous clip
    return _HOL


def frame_vec(res):
    pose = np.zeros((33, 4), np.float32)
    if res.pose_landmarks:
        pose = np.array(
            [
                [landmark.x, landmark.y, landmark.z, landmark.visibility]
                for landmark in res.pose_landmarks.landmark
            ],
            np.float32,
        )

    def hand(h):
        if h:
            return np.array(
                [[landmark.x, landmark.y, landmark.z] for landmark in h.landmark], np.float32
            )
        return np.zeros((21, 3), np.float32)

    vec = np.concatenate(
        [
            pose.ravel(),
            hand(res.left_hand_landmarks).ravel(),
            hand(res.right_hand_landmarks).ravel(),
        ]
    )
    has_hand = bool(res.left_hand_landmarks or res.right_hand_landmarks)
    return vec, has_hand


def crop_box(frame, bbox):
    if bbox is None:
        return frame
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 20 or y2 - y1 < 20:  # bbox does not fit this video: use the full frame
        return frame
    return frame[y1:y2, x1:x2]


def extract_clip(path, start0, end0, bbox, min_frames, preview_path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None, 0.0, "cannot_open"
    hol = holistic()
    for _ in range(start0):
        if not cap.grab():
            break
    vecs, hands, i = [], 0, start0
    while end0 < 0 or i < end0:
        ok, frame = cap.read()
        if not ok:
            break
        frame = crop_box(frame, bbox)
        if preview_path and not vecs:
            cv2.imwrite(preview_path, frame)
        vec, has_hand = frame_vec(hol.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        vecs.append(vec)
        hands += has_hand
        i += 1
    cap.release()
    if len(vecs) < min_frames:
        return None, 0.0, "too_few_frames"
    return np.stack(vecs), hands / len(vecs), None


# --------------------------------------------------------------------- worker
def do_url(url, rows, kp_dir, preview_dir, height, use_bbox, min_frames):
    """Download one url, extract every row that uses it, delete the video."""
    out = []
    tmp = tempfile.mkdtemp(prefix="wlasl_")
    path = os.path.join(
        tmp, hashlib.sha1(url.encode(), usedforsecurity=False).hexdigest()[:16] + ".mp4"
    )
    ref_h = guess_ref_height(rows) if (use_bbox and is_youtube(url)) else None
    try:
        if is_youtube(url):
            err = get_youtube(url, path, min(ref_h or height, height))
        else:
            err = get_web(url, path)
    except Exception as e:  # noqa: BLE001 - any download error is logged as the failure reason
        err = type(e).__name__
    if err or not os.path.exists(path) or os.path.getsize(path) == 0:
        shutil.rmtree(tmp, ignore_errors=True)
        return [(r["video_id"], f"failed:{err or 'empty'}", 0, 0.0) for r in rows]
    scale = 1.0  # we may have received a smaller video than the bbox assumes
    if ref_h:
        cap = cv2.VideoCapture(path)
        vh = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        cap.release()
        if vh > 0:
            scale = vh / ref_h
    for r in rows:
        try:
            prev = os.path.join(preview_dir, r["video_id"] + ".jpg") if r["preview"] else None
            bbox = (
                tuple(float(v) * scale for v in r["bbox"])
                if (use_bbox and r["bbox"] is not None)
                else None
            )
            arr, hand_frac, err = extract_clip(path, r["start0"], r["end0"], bbox, min_frames, prev)
            if err:
                out.append((r["video_id"], f"failed:{err}", 0, 0.0))
                continue
            np.save(os.path.join(kp_dir, r["video_id"] + ".npy"), arr)
            out.append((r["video_id"], "ok", len(arr), round(hand_frac, 3)))
        except Exception as e:  # noqa: BLE001 - one bad clip must not stop the run
            out.append((r["video_id"], f"failed:{type(e).__name__}", 0, 0.0))
    shutil.rmtree(tmp, ignore_errors=True)
    return out


# ----------------------------------------------------------------------- main
def save_log(log, path):
    pd.DataFrame(log.values(), columns=["video_id", "status", "n_frames", "hand_frac"]).to_csv(
        path, index=False
    )


def save_redo(args):
    if args.redo_youtube:
        with open(args.redo_path, "w") as f:
            f.write("\n".join(sorted(args.redo_done)))


def run(groups, workers, args, kp_dir, preview_dir, log, log_path):
    if not groups:
        return
    done = 0

    def take(recs):
        nonlocal done
        for rec in recs:
            old = log.get(rec[0])
            if not (old and old[1] == "ok" and rec[1] != "ok"):  # keep a good clip
                log[rec[0]] = rec
            if args.redo_youtube:
                args.redo_done.add(rec[0])
        done += 1
        if done % 25 == 0 or done == len(groups):
            print(f"  {done}/{len(groups)} links")
            save_log(log, log_path)
            save_redo(args)

    if workers == 0:  # no extra processes: slower, but a crash shows the link and the real error
        for i, (u, rows) in enumerate(groups.items(), 1):
            print(f"  [{i}/{len(groups)}] {u}", flush=True)
            take(
                do_url(
                    u, rows, kp_dir, preview_dir, args.max_height, not args.no_bbox, args.min_frames
                )
            )
        return
    with ProcessPoolExecutor(workers) as ex:
        futs = [
            ex.submit(
                do_url,
                u,
                rows,
                kp_dir,
                preview_dir,
                args.max_height,
                not args.no_bbox,
                args.min_frames,
            )
            for u, rows in groups.items()
        ]
        for f in as_completed(futs):
            take(f.result())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="e.g. checked2000/wlasl2000_ok.csv")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument(
        "--workers",
        type=int,
        default=4,
        help="parallel processes for normal links (0 = run in this process, for debugging)",
    )
    ap.add_argument(
        "--yt_workers",
        type=int,
        default=2,
        help="keep low, YouTube blocks heavy use (0 = run in this process, for debugging)",
    )
    ap.add_argument(
        "--max_height",
        type=int,
        default=1080,
        help="cap on the YouTube download height (the bbox decides the height up to this)",
    )
    ap.add_argument(
        "--redo_youtube",
        action="store_true",
        help="re-extract YouTube rows even if they are already ok (bbox fix)",
    )
    ap.add_argument("--no_bbox", action="store_true", help="do not crop with the bbox columns")
    ap.add_argument("--min_frames", type=int, default=5)
    ap.add_argument("--retry_failed", action="store_true")
    ap.add_argument(
        "--limit", type=int, default=0, help="only process the first N links (for a quick test)"
    )
    args = ap.parse_args()

    df = pd.read_csv(args.csv, dtype={"video_id": str})
    url_col = "video_url" if "video_url" in df.columns else "url"
    kp_dir = os.path.join(args.out_dir, "keypoints")
    preview_dir = os.path.join(args.out_dir, "preview")
    os.makedirs(kp_dir, exist_ok=True)
    os.makedirs(preview_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "keypoints_log.csv")

    log = {}
    if os.path.exists(log_path):
        old = pd.read_csv(log_path, dtype={"video_id": str}).fillna("")
        log = {r.video_id: tuple(r) for r in old.itertuples(index=False)}

    args.redo_path = os.path.join(args.out_dir, "redo_youtube_done.txt")
    args.redo_done = set()
    if args.redo_youtube and os.path.exists(args.redo_path):
        with open(args.redo_path) as f:
            args.redo_done = set(f.read().split())

    def need(vid, url):
        if args.redo_youtube and is_youtube(url):
            return vid not in args.redo_done
        if vid not in log:
            return True
        status = log[vid][1]
        if status == "ok":
            return not os.path.exists(os.path.join(kp_dir, vid + ".npy"))
        return args.retry_failed

    has_box = all(c in df.columns for c in ("x1", "y1", "x2", "y2"))
    n_prev = 0
    groups = {}
    for r in df.itertuples(index=False):
        vid = str(r.video_id)
        if not need(vid, str(getattr(r, url_col))):
            continue
        fs = getattr(r, "frame_start", 1)
        fe = getattr(r, "frame_end", -1)
        fs = 1 if pd.isna(fs) else int(fs)
        fe = -1 if pd.isna(fe) else int(fe)
        item = {
            "video_id": vid,
            "start0": max(0, fs - 1),
            "end0": fe,
            "bbox": (r.x1, r.y1, r.x2, r.y2) if has_box else None,
            "preview": n_prev < 20,
        }
        n_prev += 1
        groups.setdefault(str(getattr(r, url_col)), []).append(item)

    urls = list(groups)
    if args.limit:
        urls = urls[: args.limit]
        groups = {u: groups[u] for u in urls}
    web = {u: g for u, g in groups.items() if not is_youtube(u)}
    yt = {u: g for u, g in groups.items() if is_youtube(u)}
    print(f"{len(df)} rows, {len(groups)} links to process ({len(web)} web, {len(yt)} youtube)")

    log_path_local = log_path
    print("web:")
    run(web, args.workers, args, kp_dir, preview_dir, log, log_path_local)
    print("youtube:")
    run(yt, args.yt_workers, args, kp_dir, preview_dir, log, log_path_local)
    save_log(log, log_path)
    save_redo(args)

    # ---- final tables
    lg = pd.DataFrame(log.values(), columns=["video_id", "kp_status", "n_frames", "hand_frac"])
    m = df.merge(lg, on="video_id", how="left")
    m["kp_status"] = m["kp_status"].fillna("not_processed")
    m["kp_path"] = m["video_id"].map(lambda v: os.path.join(kp_dir, v + ".npy"))
    good = m[m["kp_status"] == "ok"].copy()
    name = os.path.splitext(os.path.basename(args.csv))[0].replace("_ok", "")
    good.to_csv(os.path.join(args.out_dir, f"{name}_kp_verified.csv"), index=False)

    print("\n--- summary ---")
    print(f"rows in: {len(m)}   keypoints ok: {len(good)}   removed: {len(m) - len(good)}")
    print("failure reasons:")
    print(m[m.kp_status != "ok"]["kp_status"].value_counts().to_string())
    if len(good):
        print(
            f"mean fraction of frames with a detected hand: {good.hand_frac.astype(float).mean():.2f}"
        )

    if "split" in m.columns:
        total = m.gloss.nunique()
        for s in ("train", "val", "test"):
            part = good[good.split == s]
            part.to_csv(os.path.join(args.out_dir, f"{name}_{s}_kp.csv"), index=False)
            print(f"{s}: {len(part)} rows, glosses present {part.gloss.nunique()} / {total}")
        if "label" in good.columns:
            for k in (100, 300, 1000, 2000):
                if k > m.gloss.nunique():
                    continue
                sub = good[good.label < k]
                for s in ("train", "val", "test"):
                    sub[sub.split == s].to_csv(
                        os.path.join(args.out_dir, f"wlasl{k}_{s}_kp.csv"), index=False
                    )
                print(
                    f"WLASL{k}: "
                    + ", ".join(
                        f"{s} {int((sub.split == s).sum())} rows / {sub[sub.split == s].gloss.nunique()} glosses"
                        for s in ("train", "val", "test")
                    )
                )


if __name__ == "__main__":
    main()
