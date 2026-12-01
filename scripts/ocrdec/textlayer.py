"""Label PDF text layers of sampled pages against Azure's text. -> out/ocrdec/textlayer_cands.jsonl"""
import json, random, re, subprocess, unicodedata
from collections import Counter
from pathlib import Path
O = Path("/home/yassine/OCRL/out/ocrdec")
R = random.Random(1)
idx = {}
for l in open(O / "index.jsonl"):
    r = json.loads(l)
    if r["n"] >= 8 and abs(r["angle"]) < 5: idx.setdefault(r["doc"], []).append(r)
docs = sorted(idx); R.shuffle(docs)
MARKS = re.compile("[ً-ٰٟۖ-ۭـ]")
FOLD = str.maketrans({"ی": "ي", "ى": "ي", "ک": "ك", "ە": "ه", "ة": "ه", "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ۀ": "ه", "ؤ": "و", "ئ": "ي",
                      **{chr(0x660 + i): str(i) for i in range(10)}, **{chr(0x6F0 + i): str(i) for i in range(10)}})
def words(t): return Counter(w for w in re.findall(r"\w+", MARKS.sub("", t).translate(FOLD).lower()) if len(w) > 1)
def f1(a, b):
    if not a or not b: return 0.0, 0.0, 0.0
    ov = sum((a & b).values()); p = ov / sum(b.values()); r = ov / sum(a.values())
    return (2 * p * r / (p + r) if ov else 0.0), p, r
def run(*a): return subprocess.run(a, capture_output=True, text=True, timeout=60).stdout
out = open(O / "textlayer_cands.jsonl", "w")
for doc in docs[:200]:
    r = R.choice(idx[doc]); pdf = f"/home/yassine/data/{r['src']}/{doc}/{doc}.pdf"; p = str(r["page"])
    nf = len(run("pdffonts", "-f", p, "-l", p, pdf).splitlines()[2:])
    info = run("pdfinfo", "-f", p, "-l", p, "-box", pdf)
    m = re.search(rf"Page\s+{p} size:\s+([\d.]+) x ([\d.]+)", info); pw, ph = (float(m[1]), float(m[2])) if m else (0, 0)
    big = 0
    for ln in run("pdfimages", "-list", "-f", p, "-l", p, pdf).splitlines()[2:]:
        c = ln.split()
        try:
            w, h, xp, yp = int(c[3]), int(c[4]), float(c[12]), float(c[13])
            if w / xp * 72 > 0.7 * min(pw, ph) and h / yp * 72 > 0.7 * min(pw, ph) and (w / xp * 72) * (h / yp * 72) > 0.5 * pw * ph: big = 1
        except Exception: pass
    txt = run("pdftotext", "-f", p, "-l", p, "-enc", "UTF-8", pdf, "-")
    pres = sum(0xFB50 <= ord(c) <= 0xFEFF for c in txt); arab = sum(0x600 <= ord(c) <= 0x6FF for c in txt)
    az = "\n".join(r["lines"])
    F, P, Rc = f1(words(az), words(txt))
    # reversed-word check: does reversing every word fix the match?
    Frev = f1(words(az), Counter({w[::-1]: c for w, c in words(txt).items()}))[0]
    rec = {"id": f"{doc}_p{p}", "src": r["src"], "fonts": nf, "page_image": big, "layer_chars": len(txt.strip()), "az_chars": len(az),
           "f1": round(F, 3), "prec": round(P, 3), "rec": round(Rc, 3), "f1_reversed": round(Frev, 3), "pres_forms": pres, "arabic": arab, "text": txt}
    out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
