"""
Writes checked2000/wlasl2000_alive.csv = the metadata without the websites that are dead.

A site counts as dead when none of its clips worked in the first run. Retrying them only wastes hours
(every request ends in 404, a web page instead of a video, or a connection error).

    python make_alive_csv.py
    python make_alive_csv.py --csv checked2000/wlasl2000_ok.csv --log kp2000/keypoints_log.csv
"""

import argparse
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

ap = argparse.ArgumentParser()
CSV_CANDIDATES = ("data/checked2000/wlasl2000_ok.csv", "checked2000/wlasl2000_ok.csv")
ap.add_argument(
    "--csv", default=next((c for c in CSV_CANDIDATES if Path(c).exists()), CSV_CANDIDATES[-1])
)
ap.add_argument("--log", default="kp2000/keypoints_log.csv")
ap.add_argument("--out", default=None, help="default: wlasl2000_alive.csv next to --csv")
ap.add_argument(
    "--min_rows",
    type=int,
    default=100,
    help="a site needs at least this many processed rows to be called dead",
)
args = ap.parse_args()
out = Path(args.out) if args.out else Path(args.csv).with_name("wlasl2000_alive.csv")

meta = pd.read_csv(args.csv, dtype={"video_id": str})
log = pd.read_csv(args.log, dtype={"video_id": str})
col = "video_url" if "video_url" in meta.columns else "url"
m = meta.merge(log[["video_id", "status"]], on="video_id", how="left")
m["website"] = m[col].map(lambda u: urlparse(str(u)).netloc.replace("www.", ""))
m["worked"] = m["status"].eq("ok")
m["processed"] = m["status"].notna()

by_site = m.groupby("website").agg(
    rows=("worked", "size"), worked=("worked", "sum"), processed=("processed", "sum")
)
dead = by_site[(by_site["worked"] == 0) & (by_site["processed"] >= args.min_rows)].index.tolist()

alive = meta[~m["website"].isin(dead).values]
alive.to_csv(out, index=False)
print(f"dead websites (no clip worked): {dead if dead else 'none'}")
print(f"rows: {len(meta)} -> {len(alive)} (removed {len(meta) - len(alive)})")
print(f"saved: {out}")
for site in dead:
    print(f"\ncheck one {site} link by hand (it should NOT be a video):")
    print(f'  curl -I -L "{m.loc[m["website"] == site, col].iloc[0]}"')
