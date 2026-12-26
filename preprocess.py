"""Light text cleaning for Arabic hotel reviews.

The reviews come from Booking.com, so they contain a bit of web noise:
HTML leftovers, links, punctuation, emoji and Arabic diacritics (tashkeel).
We only clean that noise. We do not stem, do not remove stop words and do not
unify letter shapes (alef/ya/ta-marbuta), because those steps are easy to get
wrong and TF-IDF with n-grams already copes with most of it.

Everything here works on a single string, so the same function is used at
training time and at prediction time.
"""

import re

# Arabic diacritics (harakat) and the Quranic annotation marks.
DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
# Anything that looks like an HTML tag, e.g. <br> or <b>.
HTML_TAG = re.compile(r"<[^>]{1,200}>")
# Links.
URL = re.compile(r"(https?://\S+|www\.\S+)")
# Tatweel: the "stretch" character ـ used for decoration.
TATWEEL = re.compile(r"\u0640+")
# Keep Arabic letters (U+0621-U+064A), Arabic-Indic digits, Latin letters and
# digits, and whitespace. Everything else (punctuation, emoji, symbols) becomes
# a space so that words on both sides stay separate words.
NOT_WANTED = re.compile(r"[^\u0621-\u064A\u0660-\u0669\u06F0-\u06F9A-Za-z0-9\s]")
WHITESPACE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Return a cleaned version of one review."""
    if not isinstance(text, str):
        return ""
    text = HTML_TAG.sub(" ", text)
    text = URL.sub(" ", text)
    text = DIACRITICS.sub("", text)
    text = TATWEEL.sub("", text)
    text = NOT_WANTED.sub(" ", text)
    text = WHITESPACE.sub(" ", text)
    return text.strip()


def clean_series(series):
    """Same as clean_text but for a pandas Series (used on the full dataset)."""
    return series.astype(str).map(clean_text)
