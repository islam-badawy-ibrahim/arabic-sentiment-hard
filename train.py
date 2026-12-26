#!/usr/bin/env python3
"""Train and evaluate Arabic sentiment classifiers on the HARD dataset.

What the script does, in order:

1. Loads data/hard_balanced.csv (created by data/download_data.py).
2. Cleans the review text with preprocess.clean_text.
3. Splits the data once into a training part (80%) and a test part (20%),
   stratified by label. The test part is not used for any decision.
4. Fits the TF-IDF features on the training part only, so nothing from the
   test part leaks into the model. The features are word 1-2 grams and
   character 3-5 grams, concatenated into one matrix.
5. Compares three classifiers with 5-fold stratified cross-validation on the
   training part: LinearSVC, LogisticRegression and MultinomialNB.
   The winner is chosen on the cross-validated macro F1.
6. Refits the winner on the whole training part and evaluates it once on the
   held-out test part.
7. Saves results/metrics.json, results/test_predictions.csv,
   results/classification_report.txt and models/model.joblib.

Run:
    python train.py                  # full dataset, about 3 minutes on a CPU
    python train.py --max-reviews 40000   # faster, subsampled run

The machine used for the numbers in the README had 1 CPU and about 1.5 GB of
memory in use during training.
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from preprocess import clean_series

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

ROOT = Path(__file__).resolve().parent
DATA_CSV = ROOT / "data" / "hard_balanced.csv"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

SCORING = {
    "accuracy": "accuracy",
    "precision_macro": "precision_macro",
    "recall_macro": "recall_macro",
    "f1_macro": "f1_macro",
}


def load_data(path: Path, max_reviews: int | None = None) -> pd.DataFrame:
    """Read the prepared CSV and optionally take a random subsample."""
    df = pd.read_csv(path)
    df = df.dropna(subset=["review"])
    df = df[df["review"].str.strip().str.len() > 0]
    if max_reviews is not None and len(df) > max_reviews:
        # Balanced subsample: the same number of reviews from each class.
        per_class = max_reviews // 2
        parts = [
            df[df["label"] == label].sample(
                n=min(per_class, int((df["label"] == label).sum())),
                random_state=RANDOM_STATE,
            )
            for label in (0, 1)
        ]
        df = pd.concat(parts)
    return df.reset_index(drop=True)


def build_features() -> tuple[TfidfVectorizer, TfidfVectorizer]:
    """Two TF-IDF vectorizers: one on words, one on character n-grams.

    Word n-grams capture "not clean" style phrases. Character n-grams capture
    Arabic prefixes, suffixes and spelling variants that word tokens miss,
    which matters because the reviews mix Modern Standard Arabic with dialects.
    """
    word = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_features=200_000,
        sublinear_tf=True,
    )
    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_features=100_000,
        sublinear_tf=True,
    )
    return word, char


def get_models() -> dict:
    """The three classifiers we compare. Default hyperparameters on purpose.

    We do not tune anything on the test part. If you want to tune, do it inside
    the cross-validation loop with GridSearchCV.
    """
    return {
        "LinearSVC": LinearSVC(C=1.0, max_iter=5000, random_state=RANDOM_STATE),
        "LogisticRegression": LogisticRegression(
            C=1.0, max_iter=2000, solver="liblinear", random_state=RANDOM_STATE
        ),
        "MultinomialNB": MultinomialNB(alpha=1.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_CSV)
    parser.add_argument(
        "--max-reviews",
        type=int,
        default=None,
        help="Use a random subsample of this many reviews (default: all).",
    )
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)
    timings = {}

    # ------------------------------------------------------------------ data
    started = time.time()
    df = load_data(args.data, args.max_reviews)
    print(f"Loaded {len(df):,} reviews")
    print(f"  positive: {int(df['label'].sum()):,}   negative: {int((1 - df['label']).sum()):,}")

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["review"],
        df["label"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )
    print(f"  train: {len(X_train_text):,}   test: {len(X_test_text):,}")

    # ---------------------------------------------------------------- clean
    X_train_text = clean_series(X_train_text)
    X_test_text = clean_series(X_test_text)
    timings["load_and_clean_seconds"] = round(time.time() - started, 1)

    # ------------------------------------------------------------- features
    # Fitted on the training part only. The test part is only transformed.
    started = time.time()
    word_vec, char_vec = build_features()
    X_train_word = word_vec.fit_transform(X_train_text)
    X_test_word = word_vec.transform(X_test_text)
    X_train_char = char_vec.fit_transform(X_train_text)
    X_test_char = char_vec.transform(X_test_text)

    X_train = hstack([X_train_word, X_train_char]).tocsr()
    X_test = hstack([X_test_word, X_test_char]).tocsr()
    timings["features_seconds"] = round(time.time() - started, 1)
    print(
        f"Features: {X_train.shape[1]:,} columns, "
        f"{X_train.nnz / 1e6:.1f}M non-zeros in the training matrix"
    )

    # ---------------------------------------------------- cross-validation
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    models = get_models()
    cv_results = {}

    for name, model in models.items():
        started = time.time()
        scores = cross_validate(
            model, X_train, y_train, cv=cv, scoring=SCORING, n_jobs=1
        )
        seconds = round(time.time() - started, 1)
        cv_results[name] = {
            metric: {
                "mean": round(float(scores[f"test_{metric}"].mean()), 4),
                "std": round(float(scores[f"test_{metric}"].std()), 4),
            }
            for metric in SCORING
        }
        cv_results[name]["seconds"] = seconds
        print(
            f"  {name:20s} macro F1 {cv_results[name]['f1_macro']['mean']:.4f} "
            f"+/- {cv_results[name]['f1_macro']['std']:.4f}   "
            f"accuracy {cv_results[name]['accuracy']['mean']:.4f}   "
            f"({seconds:.0f}s)"
        )

    # The choice is made on cross-validated macro F1 only.
    best_name = max(cv_results, key=lambda n: cv_results[n]["f1_macro"]["mean"])
    print(f"Best model on cross-validation: {best_name}")

    # ------------------------------------------------- final fit and test
    started = time.time()
    best_model = models[best_name]

    # LinearSVC gives a distance from the decision boundary, not a probability.
    # Wrapping it in a 3-fold calibration lets predict.py print a real
    # probability instead of a raw margin.
    if not hasattr(best_model, "predict_proba"):
        best_model = CalibratedClassifierCV(best_model, cv=3)

    best_model.fit(X_train, y_train)
    y_pred = best_model.predict(X_test)
    timings["final_fit_seconds"] = round(time.time() - started, 1)

    test_metrics = {
        "model": best_name,
        "n_test": int(len(y_test)),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_macro": round(
            float(precision_score(y_test, y_pred, average="macro")), 4
        ),
        "recall_macro": round(float(recall_score(y_test, y_pred, average="macro")), 4),
        "f1_macro": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist(),
    }
    print(
        f"Test: accuracy {test_metrics['accuracy']:.4f}  "
        f"precision {test_metrics['precision_macro']:.4f}  "
        f"recall {test_metrics['recall_macro']:.4f}  "
        f"macro F1 {test_metrics['f1_macro']:.4f}"
    )

    # ----------------------------------------------------------------- save
    metrics = {
        "dataset": {
            "name": "HARD - Hotel Arabic Reviews Dataset (balanced split)",
            "source": "https://github.com/elnagara/HARD-Arabic-Dataset",
            "n_reviews": int(len(df)),
            "n_train": int(len(X_train_text)),
            "n_test": int(len(X_test_text)),
            "positive_rate": round(float(df["label"].mean()), 4),
            "max_reviews": args.max_reviews,
        },
        "setup": {
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "cv_folds": CV_FOLDS,
            "features": (
                "word TF-IDF (1,2), min_df=2, max_features=200000, sublinear_tf "
                "+ char_wb TF-IDF (3,5), min_df=3, max_features=100000, sublinear_tf"
            ),
            "n_features": int(X_train.shape[1]),
            "model_selection": "best mean macro F1 over 5-fold CV on the training part",
        },
        "cross_validation": cv_results,
        "best_model": best_name,
        "test": test_metrics,
        "timings_seconds": timings,
    }

    (RESULTS_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    pd.DataFrame(
        {
            "review": X_test_text.values,
            "true_label": y_test.values,
            "predicted_label": y_pred,
        }
    ).to_csv(RESULTS_DIR / "test_predictions.csv", index=False, encoding="utf-8")

    report = classification_report(
        y_test, y_pred, target_names=["negative", "positive"], digits=4
    )
    (RESULTS_DIR / "classification_report.txt").write_text(report, encoding="utf-8")
    print()
    print(report)

    joblib.dump(
        {
            "word_vectorizer": word_vec,
            "char_vectorizer": char_vec,
            "classifier": best_model,
            "model_name": best_name,
            "test_metrics": test_metrics,
        },
        MODELS_DIR / "model.joblib",
        compress=3,
    )
    print(f"Saved {MODELS_DIR / 'model.joblib'} and files in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
