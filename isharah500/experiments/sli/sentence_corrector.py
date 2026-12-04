import csv
from pathlib import Path
from training.sentences.ctc import _edits


class SentenceCorrector:

    def __init__(self, train_csv):

        with Path(train_csv).open(
            encoding="utf-8-sig"
        ) as f:
            self.candidates = sorted({
                tuple(row["gloss"].split())
                for row in csv.DictReader(f)
                if row["gloss"].strip()
            })

        self.known = set(self.candidates)

        if not self.candidates:
            raise ValueError("Empty sentence vocabulary")

    def correct(self, gloss):

        tokens = tuple(gloss.split())

        if not tokens or tokens in self.known:
            return gloss

        matches = [
            candidate
            for candidate in self.candidates
            if _edits(tokens, candidate) == 1
        ]

        if len(matches) == 1:
            return " ".join(matches[0])

        return gloss
