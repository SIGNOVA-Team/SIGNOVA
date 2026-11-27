"""
Command line: predict the sign in a video.

    python src/wlasl_predict.py video.mp4
    python src/wlasl_predict.py video.mp4 --bbox 344,36,876,720 --model artifacts/wlasl100/final.pt --json

Without --bbox the centre of the frame is used (width = 0.9 x height); the model was trained on videos
cropped around the signer, so give the signer's box in pixels when the signer is not in the centre.
"""

import argparse
import json
import sys

from wlasl_inference import WLASLPredictor, parse_bbox


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument(
        "--model", default=None, help="path to final.pt (default: the largest model in artifacts/)"
    )
    ap.add_argument("--bbox", default=None, help="x1,y1,x2,y2 around the signer, in pixels")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--json", action="store_true", help="print the raw result dict as JSON")
    args = ap.parse_args()

    try:
        predictor = WLASLPredictor(args.model)
        result = predictor.predict_video(
            args.video, top_k=args.topk, bbox=parse_bbox(args.bbox) if args.bbox else None
        )
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"error: {e}")

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if result["status"] != "ok":
        sys.exit(f"{result['error_code']}: {result['message']}")
    print(
        f"model: {predictor.dataset} | crop: {tuple(result['bbox'])} | hand detected in {result['hand_frac']:.0%} of frames"
    )
    for rank, item in enumerate(result["top_k"], 1):
        print(f"  {rank}. {item['gloss']:15s} {item['confidence']:6.1%}")
    for w in result["warnings"]:
        print(f"warning: {w}")


if __name__ == "__main__":
    main()
