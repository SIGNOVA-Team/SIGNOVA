from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from streamlit_app.services.runtime import ROOT


@dataclass(frozen=True)
class Dataset:
    name: str
    language: str
    samples: str
    classes: str
    signers: str
    representation: str
    split: str
    task: str
    source: str
    access: str
    note: str


DATASETS = (
    Dataset("Isharah-500", "Saudi Sign Language (SASL)", "7,500", "490 known sentences", "15",
            "Video-derived holistic landmarks; 356-D SF1 features", "Train / dev / test metadata", "Continuous",
            "https://snalyami.github.io/Isharah_CSLR/", "Dataset terms apply; raw videos are not bundled.",
            "The SLI evaluation uses a constrained known-sentence candidate set."),
    Dataset("ArabSign", "Arabic Sign Language (ArSL)", "9,335", "50 sentences; report also describes 98 glosses", "See manifests",
            "RGB video and 126-D hand keypoints", "Signer-independent manifest available", "Continuous",
            "https://hamzah-luqman.github.io/ArabSign/", "Third-party dataset terms apply; media not bundled.",
            "Repository reports contain different vocabulary descriptions; inspect dataset card and evaluation report."),
    Dataset("How2Sign", "American Sign Language (ASL)", "35,263 sentence records", "1,200+ words (report)", "11 listed",
            "Multiview video, text, timestamps and keypoints metadata", "31,165 train · 1,741 val · 2,357 test", "Continuous",
            "https://how2sign.github.io/", "Dataset access and license conditions apply; raw video is external.",
            "Repository QC notes signer overlap across the official split; do not describe this split as signer-independent."),
    Dataset("KArSL-502", "Arabic Sign Language (KArSL corpus)", "75,514 video inventory records", "502 source classes; 500-class PASS benchmark", "3",
            "Video metadata, third-party Pose manifests and 32 × 150 frozen features", "Signer-disjoint train / val / test manifests", "Isolated",
            "https://hamzah-luqman.github.io/KArSL/", "Raw video and Pose data are external; review source licenses and rights.",
            "The repository does not establish KArSL as Egyptian Sign Language; video-to-Pose identity remains unverified."),
    Dataset("WLASL-2000", "American Sign Language (ASL)", "13,785 valid-link video records", "2,000 classes", "Not verified here",
            "Video links / metadata; media not bundled", "Train / validation / test CSV manifests", "Isolated",
            "https://dxli94.github.io/WLASL/", "Video access depends on original sources and their terms.",
            "This checkout provides a reference pipeline and result files; local media/checkpoint availability varies."),
)


def load_split_counts() -> dict[str, dict[str, int]]:
    """Count only small repository split manifests, never raw dataset media."""
    specs = {
        "ArabSign": (ROOT / "data/arabsign/splits/arabsign_split_manifest_signer_independent.csv", "split"),
        "How2Sign": (ROOT / "data/how2sign/splits/how2sign_split_manifest.csv", "split"),
        "WLASL-2000": (ROOT / "wlasl/data/wlasl2000_ok.csv", "split"),
    }
    result: dict[str, dict[str, int]] = {}
    for dataset, (path, field) in specs.items():
        if not path.is_file():
            continue
        counts: dict[str, int] = {}
        with path.open(encoding="utf-8-sig", newline="") as source:
            for row in csv.DictReader(source):
                split = row.get(field, "").strip().lower()
                if split:
                    counts[split] = counts.get(split, 0) + 1
        result[dataset] = counts
    isharah = {}
    for split, filename in (("train", "isharah500_si_train.csv"), ("dev", "isharah500_si_dev.csv"),
                            ("test", "isharah500_si_test.csv")):
        path = ROOT / "isharah500/metadata" / filename
        if path.is_file():
            with path.open(encoding="utf-8-sig", newline="") as source:
                isharah[split] = max(0, sum(1 for _ in csv.reader(source)) - 1)
    if isharah:
        result["Isharah-500"] = isharah
    return result
