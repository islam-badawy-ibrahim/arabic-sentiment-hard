# Arabic sentiment classification on HARD

Binary sentiment classification of Arabic hotel reviews with scikit-learn.
Given a review, the model says whether it is **positive** or **negative**.

This is a course-level project: a classic TF-IDF + linear classifier pipeline,
evaluated honestly on a held-out test set.

## Task and data

* Task: binary text classification (Arabic sentiment).
* Dataset: **HARD**, the Hotel Arabic-Reviews Dataset (Elnagar, Khalifa and
  Einea, 2018). Reviews were collected from Booking.com and mix Modern Standard
  Arabic with Gulf and Levantine dialects.
* Size used here: **105,698 reviews**, perfectly balanced (52,849 positive and
  52,849 negative). Ratings 4-5 are positive, 1-2 are negative, 3-star reviews
  are dropped.
* Source: <https://github.com/elnagara/HARD-Arabic-Dataset> (the
  `balanced-reviews.zip` file). The dataset is published for research use, so
  check its terms before using it in anything commercial.

If you use the data, cite the authors:

```
Elnagar A., Khalifa Y.S., Einea A. (2018) Hotel Arabic-Reviews Dataset
Construction for Sentiment Analysis Applications. In: Intelligent Natural
Language Processing: Trends and Applications, Studies in Computational
Intelligence, vol 740, pp. 35-52. Springer.
```

## Pipeline

1. **Cleaning** (`preprocess.py`): remove HTML leftovers, links, Arabic
   diacritics, tatweel and punctuation, then collapse spaces. Arabic letters,
   Latin letters and digits are kept. No stemming and no stop-word list.
2. **Features**: word TF-IDF with 1-2 grams (200k features) concatenated with
   character TF-IDF with 3-5 grams (100k features). Character n-grams help with
   Arabic prefixes, suffixes and dialect spelling that word tokens miss.
3. **Models compared** with 5-fold cross-validation on the training part:
   LinearSVC, LogisticRegression, MultinomialNB.
4. **Selection**: the model with the best mean cross-validated macro F1 is
   refit on the whole training part and evaluated once on the test part.

## How to run

```bash
pip install -r requirements.txt

python data/download_data.py      # downloads HARD and writes data/hard_balanced.csv
python train.py                   # trains, evaluates, writes results/ and models/
python predict.py "الفندق كان نظيف والموظفين متعاونين"
python make_plots.py              # redraws the two figures from results/
```

`predict.py` without an argument opens a small prompt where you can type
reviews one by one.

Python 3.10 or newer. Runtime on a normal laptop CPU: about **2 minutes** for
the full dataset, with around 1.5 GB of memory in use. The whole dataset is used, no subsampling. For
a quick run there is a flag:

```bash
python train.py --max-reviews 40000
```

## Results

Cross-validation on the training part (84,558 reviews, 5 folds):

| Model              | macro F1 (CV)     | accuracy (CV)     |
| ------------------ | ----------------- | ----------------- |
| LinearSVC          | 0.9357 ± 0.0010   | 0.9357 ± 0.0010   |
| **LogisticRegression** | **0.9407 ± 0.0007** | **0.9407 ± 0.0007** |
| MultinomialNB      | 0.9056 ± 0.0010   | 0.9056 ± 0.0010   |

Held-out test set (21,140 reviews, used once, after the model was chosen):

| Metric            | Value  |
| ----------------- | ------ |
| Accuracy          | 0.9413 |
| Precision (macro) | 0.9413 |
| Recall (macro)    | 0.9413 |
| Macro F1          | 0.9413 |

Per class on the test set:

| Class    | Precision | Recall | F1     | Support |
| -------- | --------- | ------ | ------ | ------- |
| negative | 0.9452    | 0.9369 | 0.9410 | 10,570  |
| positive | 0.9374    | 0.9457 | 0.9416 | 10,570  |

![Confusion matrix](results/confusion_matrix.png)

![Model comparison](results/model_comparison.png)

Files in `results/`: `metrics.json` (everything above, machine readable),
`classification_report.txt`, the two figures, and `test_predictions.csv`
(the per-review predictions on the test set). The trained model is written to
`models/model.joblib`; both it and the data CSV are generated files and are not
committed.

## How the evaluation avoids leakage

* The train/test split happens once, at the start, stratified, `random_state=42`.
  The test part is not used for any decision.
* Both TF-IDF vectorizers are fitted on the training part only, then applied to
  the test part.
* The model is chosen by cross-validation inside the training part.
* No hyperparameter was tuned on the test set. The classifiers use their
  default settings on purpose.
* Nothing in `results/` is typed by hand; every number comes from `train.py`.

## Limits

* HARD has label noise: some 1-2 star reviews are written positively and the
  other way round. Published work reports accuracy ceilings around 94-96% for
  this dataset, so the numbers above are in the expected range, not a sign of a
  perfect model.
* The model is trained on hotel reviews only. It will be weaker on tweets,
  comments or news text.
* Negation and sarcasm are handled only through n-grams.

## What I would do next

1. Add Arabic-specific normalization (alef/ya/ta-marbuta) and a light stemmer,
   then measure whether it helps.
2. Tune `C` and the feature sizes inside the cross-validation loop.
3. Compare against a transformer baseline (AraBERT or MARBERT) to see how much
   a pre-trained model adds on the same split.
4. Look at the misclassified reviews and group them by error type.
5. Wrap `predict.py` in a small web demo.
