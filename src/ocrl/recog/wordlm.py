"""Beam search over a CTC line reader's frame probabilities, with an optional word language model.

The reader reads a mirrored line, so an Arabic line comes out in reading order word by word; only the stretches the
page prints left to right (numbers, Latin) come out back to front. The language model therefore runs on the reader's
own output order, and judges only words made of plain Arabic letters (see `lm_words`). Numbers, Latin, and words with
letters outside the plain Arabic alphabet are not judged and break the word context; signs are passed over. A word the
model has never seen gets the probability of its rarest kept word, so a name is not pushed towards a common word
unless the image allows it.

The model (scripts/build_word_lm.py) is interpolated absolute-discount bigrams over unigrams:
    P(w | p) = max(c(p w) - D, 0) / c(p) + D * types(p) / c(p) * P(w),   P(w) = c(w) / N.
Each completed word adds alpha * log P(w | p) + beta to a reading's score; the reading must also stay within
`margin` (natural log) of the best reading the reader alone would give among the beam's final readings.
"""

from __future__ import annotations

import math
import pickle

import numpy as np

from ocrl.recog.realink import fold
from ocrl.text import strip_marks

_LETTERS = frozenset(chr(c) for c in list(range(0x0621, 0x063B)) + list(range(0x0641, 0x064B)))
NEG = -1e30


_KEY = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه"})


def lm_words(tok: str) -> list[str | None]:
    """What the model judges in one space-separated token, in order: each word's key (see below), or None where
    the word context breaks. A word is a run of plain Arabic letters; signs between runs (a hyphen, a bracket,
    a comma) only separate them, so "النار-إذن" and "النار - إذن" are judged alike, and a number stuck to a word
    ("١٣٥٠ه") is judged as if a space stood between. Numbers break the context; a run touching Latin letters or
    letters outside the plain Arabic alphabet is not judged and breaks it too (a name, a foreign word).
    The key folds the letters that prints and Azure write differently for the same word (alef with or without
    hamza, final ya with or without dots, ta marbuta or ha), so that those stay the reader's call: Azure adds
    hamzas that old prints lack, and the model would otherwise push the reader to them."""
    t = strip_marks(fold(tok))
    runs: list[list] = []  # [kind, text]: A plain Arabic letters, D digits, O other letters, P signs
    for c in t:
        k = "A" if c in _LETTERS else "D" if c.isdigit() else "O" if c.isalnum() else "P"
        if runs and runs[-1][0] == k:
            runs[-1][1] += c
        else:
            runs.append([k, c])
    out: list[str | None] = []
    for i, (k, text) in enumerate(runs):
        if k == "P":
            continue
        if k == "A" and not (i > 0 and runs[i - 1][0] == "O") and not (i + 1 < len(runs) and runs[i + 1][0] == "O"):
            out.append(text.translate(_KEY))
        elif not out or out[-1] is not None:
            out.append(None)
    return out


def lm_core(tok: str) -> str | None:
    """The key of a token that is one judged word alone, else None (for counting what the model knows)."""
    w = lm_words(tok)
    return w[0] if len(w) == 1 else None


class WordLM:
    def __init__(self, path: str, discount: float = 0.75):
        d = pickle.load(open(path, "rb"))
        self.N, self.uni, self.bi, self.ctx = d["N"], d["uni"], d["bi"], d["ctx"]
        self.D = discount
        self.log_oov = math.log(d.get("min_uni", 2) / self.N)
        self._cache: dict = {}

    def logp(self, w: str, prev: str | None) -> float:
        key = (prev, w)
        r = self._cache.get(key)
        if r is not None:
            return r
        cu = self.uni.get(w)
        pu = cu / self.N if cu else math.exp(self.log_oov)
        if prev is None or prev not in self.ctx:
            r = math.log(pu)
        else:
            cp, tp = self.ctx[prev]
            cb = self.bi.get(prev + " " + w, 0)
            r = math.log(max(cb - self.D, 0) / cp + self.D * tp / cp * pu)
        if len(self._cache) > 500_000:
            self._cache.clear()
        self._cache[key] = r
        return r


def _lse(a: float, b: float) -> float:
    if a < b:
        a, b = b, a
    if b <= NEG:
        return a
    return a + math.log1p(math.exp(b - a))


def beam_decode(logp: np.ndarray, chars: list[str], lm: WordLM | None = None, alpha: float = 0.0, beta: float = 0.0,
                beam: int = 16, prune: float = -9.0, topk: int = 8, margin: float = float("inf")) -> str:
    """CTC prefix beam search. logp: [T, 1 + len(chars)] log probabilities, blank at index 0."""
    T = logp.shape[0]
    idx = {c: i + 1 for i, c in enumerate(chars)}
    beams = {"": [0.0, NEG]}  # prefix -> [log p ending in blank, log p ending in a letter]
    lms = {"": (0.0, None)}  # prefix -> (language-model score of its completed words, last judged word)

    def lm_state(prefix: str, ch: str):
        s, ctx = lms[prefix]
        if ch != " " or lm is None:
            return s, ctx
        word = prefix[prefix.rfind(" ") + 1:]
        if not word:
            return s, ctx
        for w in lm_words(word):
            if w is None:
                ctx = None
            else:
                s += alpha * lm.logp(w, ctx) + beta
                ctx = w
        return s, ctx

    for t in range(T):
        lp = logp[t]
        cand = np.nonzero(lp[1:] > prune)[0] + 1
        if len(cand) > topk:
            cand = cand[np.argsort(-lp[cand])[:topk]]
        nxt: dict[str, list[float]] = {}
        b0 = float(lp[0])
        for prefix, (pb, pnb) in beams.items():
            tot = _lse(pb, pnb)
            n = nxt.setdefault(prefix, [NEG, NEG])
            n[0] = _lse(n[0], tot + b0)
            last = prefix[-1] if prefix else None
            for c in cand:
                ch = chars[c - 1]
                pc = float(lp[c])
                if ch == last:
                    n[1] = _lse(n[1], pnb + pc)
                    src = pb
                else:
                    src = tot
                if src <= NEG:
                    continue
                np_ = prefix + ch
                m = nxt.setdefault(np_, [NEG, NEG])
                m[1] = _lse(m[1], src + pc)
                if np_ not in lms:
                    lms[np_] = lm_state(prefix, ch)
            if last is not None and last not in [chars[c - 1] for c in cand]:
                ci = idx[last]
                n[1] = _lse(n[1], pnb + float(lp[ci]))
        ranked = sorted(nxt.items(), key=lambda kv: _lse(*kv[1]) + lms[kv[0]][0], reverse=True)[:beam]
        beams = dict(ranked)
    finals = []
    for prefix, (pb, pnb) in beams.items():
        ac = _lse(pb, pnb)
        s, _ = lm_state(prefix, " ") if lm is not None and prefix and not prefix.endswith(" ") else lms[prefix]
        finals.append((ac + s, ac, prefix))
    best_ac = max(f[1] for f in finals)
    ok = [f for f in finals if f[1] >= best_ac - margin]
    return max(ok)[2]
