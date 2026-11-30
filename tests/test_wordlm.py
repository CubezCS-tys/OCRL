"""The line reader's beam search and word model (ocrl.recog.wordlm), on made-up frame probabilities."""
import math
import pickle

import numpy as np

from ocrl.recog.wordlm import WordLM, beam_decode, lm_words

CHARS = list(" ابتنه0123456789")


def _frames(rows):
    """rows: per frame a dict {char or '' for blank: probability}; the rest of the mass is spread thin."""
    lp = np.full((len(rows), 1 + len(CHARS)), math.log(1e-6), np.float32)
    for t, r in enumerate(rows):
        for c, p in r.items():
            lp[t, 0 if c == "" else 1 + CHARS.index(c)] = math.log(p)
    return lp


def _lm(tmp_path):
    uni = {"بات": 50, "بنت": 1}
    path = tmp_path / "lm.pkl"
    pickle.dump({"N": 1000, "uni": uni, "bi": {}, "ctx": {}, "min_uni": 2}, open(path, "wb"))
    return WordLM(str(path))


def test_words_and_keys():
    assert lm_words("(الكتاب)،") == ["الكتاب"]
    assert lm_words("١٣٥٠ه") == [None, "ه"]  # a number stuck to a word is judged as if a space stood between
    assert lm_words("النار-إذن-") == ["النار", "اذن"]  # alef forms folded: the reader decides hamza
    assert lm_words("ABC") == [None] and lm_words("-") == [] and lm_words("گل") == [None]


def test_beam_without_model_is_greedy_on_sharp_frames():
    lp = _frames([{"ب": 0.99}, {"": 0.99}, {"ا": 0.99}, {"ت": 0.99}, {"": 0.99}])
    assert beam_decode(lp, CHARS) == "بات"


def test_model_chooses_only_among_readings_the_image_allows(tmp_path):
    lm = _lm(tmp_path)
    # the middle letter is unsure between ا and ن: the model picks the common word
    rows = [{"ب": 0.99}, {"ن": 0.55, "ا": 0.44}, {"ت": 0.99}]
    assert beam_decode(_frames(rows), CHARS) == "بنت"
    assert beam_decode(_frames(rows), CHARS, lm, alpha=0.2, beta=1.6) == "بات"
    # a sure reading is kept even when the model prefers another word
    rows = [{"ب": 0.99}, {"ن": 0.999}, {"ت": 0.99}]
    assert beam_decode(_frames(rows), CHARS, lm, alpha=0.2, beta=1.6) == "بنت"
    # digits are not judged
    rows = [{"1": 0.6, "7": 0.39}, {"": 0.99}, {"2": 0.99}]
    assert beam_decode(_frames(rows), CHARS, lm, alpha=0.2, beta=1.6) == "12"
