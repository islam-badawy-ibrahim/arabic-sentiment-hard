#!/usr/bin/env python3
"""Predict the sentiment of a single Arabic review.

Usage:
    python predict.py "الفندق كان نظيف والموظفين متعاونين"
    python predict.py            # then type reviews one by one, empty line to exit

The model is the one saved by train.py in models/model.joblib. It prints the
label (positive / negative) and the confidence, which is a calibrated
probability for the predicted class.
"""

import sys
from pathlib import Path

import joblib
from scipy.sparse import hstack

from preprocess import clean_text

MODEL_PATH = Path(__file__).resolve().parent / "models" / "model.joblib"
LABELS = {0: "negative", 1: "positive"}


def load_model(path: Path = MODEL_PATH) -> dict:
    if not path.exists():
        sys.exit(f"Model not found at {path}. Run: python data/download_data.py && python train.py")
    return joblib.load(path)


def predict(bundle: dict, text: str) -> tuple[str, float]:
    """Return (label, confidence) for one review."""
    cleaned = clean_text(text)
    # The two vectorizers were fitted during training; here we only transform.
    features = hstack(
        [
            bundle["word_vectorizer"].transform([cleaned]),
            bundle["char_vectorizer"].transform([cleaned]),
        ]
    ).tocsr()

    classifier = bundle["classifier"]
    label = int(classifier.predict(features)[0])

    if hasattr(classifier, "predict_proba"):
        confidence = float(classifier.predict_proba(features)[0][label])
    else:
        # Only reached if someone saved an uncalibrated LinearSVC by hand.
        # The decision value is a margin, so squash it to 0-1 for display.
        margin = float(classifier.decision_function(features)[0])
        confidence = 1.0 / (1.0 + pow(2.718281828, -abs(margin)))

    return LABELS[label], confidence


def main() -> None:
    bundle = load_model()

    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
        label, confidence = predict(bundle, text)
        print(f"{label}  (confidence {confidence:.2f})")
        return

    print(f"Model: {bundle['model_name']}. Type an Arabic review, empty line to exit.")
    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            break
        label, confidence = predict(bundle, text)
        print(f"{label}  (confidence {confidence:.2f})")


if __name__ == "__main__":
    main()
