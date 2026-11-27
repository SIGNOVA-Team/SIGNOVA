"""
Where do the failed downloads come from?  Reads only the metadata csv and the extraction log.

    python check_failures.py
    python check_failures.py --csv checked2000/wlasl2000_ok.csv --log kp2000/keypoints_log.csv

One row per website: how many clips it has, how many worked, and why the others failed.
ConnectionError / timeouts are usually temporary (retry them); http_404 and html_page are dead links.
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
args = ap.parse_args()

meta = pd.read_csv(args.csv, dtype={"video_id": str})
log = pd.read_csv(args.log, dtype={"video_id": str})
col = "video_url" if "video_url" in meta.columns else "url"
m = meta.merge(log[["video_id", "status"]], on="video_id", how="left")
m["result"] = m["status"].fillna("not_processed").str.replace("failed:", "", regex=False)
m["website"] = m[col].map(lambda u: urlparse(str(u)).netloc.replace("www.", ""))

table = pd.crosstab(m["website"], m["result"])
table.insert(0, "rows", table.sum(axis=1))
if "ok" not in table:
    table["ok"] = 0
table.insert(1, "ok", table.pop("ok"))
table.insert(2, "ok_%", (100 * table["ok"] / table["rows"]).round(0).astype(int))
print(table.sort_values("rows", ascending=False).to_string())

total = m["result"].value_counts()
print("\nall rows:", len(m), "| ok:", int(total.get("ok", 0)))
temp = [
    k
    for k in total.index
    if k
    in (
        "ConnectionError",
        "ConnectTimeout",
        "ReadTimeout",
        "TimeoutExpired",
        "ChunkedEncodingError",
    )
]
print("probably temporary (worth a retry):", int(sum(total[k] for k in temp)))
print(
    "dead links (404 or a web page instead of a video):",
    int(total.get("http_404", 0) + total.get("html_page", 0)),
)
