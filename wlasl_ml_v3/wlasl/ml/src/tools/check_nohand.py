"""Which video sources produce clips with NO detected hand? (reads only the csv + the log)"""

from urllib.parse import urlparse

import pandas as pd

meta = pd.read_csv("checked100/wlasl100_ok.csv", dtype={"video_id": str})
log = pd.read_csv("kp2000/keypoints_log.csv", dtype={"video_id": str}).rename(
    columns={"status": "kp_status"}
)
m = meta.merge(log[["video_id", "kp_status", "hand_frac"]], on="video_id")
m = m[m.kp_status == "ok"].copy()

col = "video_url" if "video_url" in m.columns else "url"
m["domain"] = m[col].map(lambda u: urlparse(str(u)).netloc.replace("www.", ""))
m["hand_frac"] = m.hand_frac.astype(float)
m["no_hand"] = m.hand_frac == 0

g = (
    m.groupby("domain")
    .agg(
        clips=("no_hand", "size"), no_hand=("no_hand", "sum"), mean_hand_frac=("hand_frac", "mean")
    )
    .round(2)
)
g["no_hand_%"] = (100 * g.no_hand / g.clips).round(1)
print("top sources:")
print(g.sort_values("clips", ascending=False).head(12).to_string())
print("\nno-hand % by split:")
print((100 * m.groupby("split").no_hand.mean()).round(1).to_string())
print(f"\ntotal: {int(m.no_hand.sum())} of {len(m)} clips have no hand at all")
