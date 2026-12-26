"""Download and prepare the HARD (Hotel Arabic Reviews Dataset) balanced split.

The dataset is published by the authors (Elnagar, Khalifa, Einea, 2018) in a
public GitHub repository:

    https://github.com/elnagara/HARD-Arabic-Dataset

The balanced file there is a ZIP that contains one tab-separated text file
encoded in UTF-16. This script downloads it, decodes it, keeps the two columns
we need (the star rating and the review text) and writes a small CSV that the
training script reads.

Usage:
    python data/download_data.py

Output:
    data/hard_balanced.csv   with columns: review, rating, label
                             label = 1 for ratings 4-5, 0 for ratings 1-2
"""

import csv
import io
import os
import urllib.request
import zipfile

URL = "https://raw.githubusercontent.com/elnagara/HARD-Arabic-Dataset/master/data/balanced-reviews.zip"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_CSV = os.path.join(HERE, "hard_balanced.csv")


def fetch_bytes(url: str) -> bytes:
    print(f"Downloading {url}")
    with urllib.request.urlopen(url, timeout=180) as response:
        return response.read()


def main() -> None:
    raw = fetch_bytes(URL)

    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        name = archive.namelist()[0]
        print(f"Reading {name} from the archive")
        text = archive.read(name).decode("utf-16")

    # The file starts with a header line:
    #   no \t Hotel name \t rating \t user type \t room type \t nights \t review
    reader = csv.reader(io.StringIO(text), delimiter="\t")
    header = next(reader)
    rating_idx = header.index("rating")
    review_idx = header.index("review")

    rows = []
    skipped = 0
    for row in reader:
        if len(row) <= max(rating_idx, review_idx):
            skipped += 1
            continue
        try:
            rating = int(row[rating_idx])
        except ValueError:
            skipped += 1
            continue
        review = row[review_idx].strip()
        if not review:
            skipped += 1
            continue
        # 1-2 stars -> negative (0), 4-5 stars -> positive (1), 3 stars -> dropped
        if rating in (1, 2):
            label = 0
        elif rating in (4, 5):
            label = 1
        else:
            skipped += 1
            continue
        rows.append((review, rating, label))

    with open(OUT_CSV, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["review", "rating", "label"])
        writer.writerows(rows)

    positives = sum(r[2] for r in rows)
    print(f"Wrote {len(rows):,} reviews to {OUT_CSV}")
    print(f"  positive: {positives:,}   negative: {len(rows) - positives:,}")
    print(f"  skipped (neutral / malformed): {skipped:,}")


if __name__ == "__main__":
    main()
