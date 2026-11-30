"""A small word language model for the line reader's beam search, from the text of the owner's journals.

Text: the desk release database's block text (built from Azure's reading of 2,573 documents; one version per
document) plus Azure's own JSON for the folders of <id>/<id>.json under /home/yassine/data that the database lacks.
Left out: every document behind experiment 103's blind lines, the unseen development set, the exam, and the
documents whose lines choose the LM weight (out/lm/dev_stems.json).
Text is brought to the form the scorers compare (Persian letters folded, tatweel and vowel marks dropped, alef forms
kept), and counted by the keys `ocrl.recog.wordlm.lm_words` gives (alef forms, final ya and ta marbuta folded); only
words made of Arabic letters alone are counted (the beam search does not judge the rest).

    uv run python scripts/build_word_lm.py [--out out/lm/words.pkl]
"""
import argparse, json, os, pickle, sqlite3
from collections import Counter
from pathlib import Path

from ocrl.recog.wordlm import lm_words

D = Path("/home/yassine/data")
DB = D / "inkscript_labelled/data/desk/releases/R20261104T151029.db"
ap = argparse.ArgumentParser()
ap.add_argument("--out", default="out/lm/words.pkl")
ap.add_argument("--min-uni", type=int, default=2)
ap.add_argument("--min-bi", type=int, default=2)
a = ap.parse_args()

excl = {json.loads(l)["stem"] for l in open(D / "inkscript_labelled/experiments/103_writer_as_judge/out/blind/disputes.jsonl")}
for f in ("out/labeller/unseen_pages.json", "out/labeller/check_pages.json"):
    excl |= {p["doc"] for p in json.load(open(f))["pages"]}
for d in ("unseen_docs", "check_docs"):
    excl |= set(os.listdir(D / d))
if Path("out/lm/dev_stems.json").exists():
    excl |= set(json.load(open("out/lm/dev_stems.json")))

uni, bi, used = Counter(), Counter(), set()


def add_text(text: str):
    for line in text.split("\n"):
        prev = None
        for tok in line.split():
            for w in lm_words(tok):
                if w is None:
                    prev = None
                    continue
                uni[w] += 1
                if prev is not None:
                    bi[prev + " " + w] += 1
                prev = w


c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
first = dict(c.execute("select stem, min(version_id) from versions group by stem"))
for stem, vid in sorted(first.items()):
    if stem in excl:
        continue
    used.add(stem)
    for (t,) in c.execute("select text from blocks where version_id = ? and text is not null order by ord", (vid,)):
        add_text(t)
print(f"database: {len(used)} documents, {sum(uni.values()):,} words", flush=True)

for sub in sorted(os.listdir(D)):
    p = D / sub
    if not p.is_dir() or sub in ("unseen_docs", "check_docs", "inkscript_labelled"):
        continue
    for stem in sorted(os.listdir(p)):
        js = p / stem / f"{stem}.json"
        if stem in excl or stem in used or not js.exists():
            continue
        try:
            az = json.loads(js.read_text(encoding="utf-8")); az = az.get("analyzeResult", az)
        except Exception:
            continue
        used.add(stem)
        for pg in az.get("pages", []):
            add_text("\n".join(ln["content"] for ln in pg.get("lines", [])))
print(f"all: {len(used)} documents, {sum(uni.values()):,} words, {len(uni):,} distinct, {len(bi):,} distinct pairs", flush=True)
assert not used & excl
N = sum(uni.values())
uni = {w: n for w, n in uni.items() if n >= a.min_uni}
# context counts over all bigrams (before pruning), for the interpolation weights
ctx, types = Counter(), Counter()
for k, n in bi.items():
    p = k.split(" ", 1)[0]
    ctx[p] += n; types[p] += 1
bi = {k: n for k, n in bi.items() if n >= a.min_bi}
ctx = {w: (ctx[w], types[w]) for w in uni if w in ctx}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
pickle.dump({"N": N, "uni": uni, "bi": bi, "ctx": ctx, "docs": sorted(used), "min_uni": a.min_uni, "min_bi": a.min_bi}, open(a.out, "wb"))
print(f"kept {len(uni):,} words (seen {a.min_uni}+ times), {len(bi):,} pairs (seen {a.min_bi}+ times) -> {a.out} ({os.path.getsize(a.out) / 1e6:.0f} MB)")
