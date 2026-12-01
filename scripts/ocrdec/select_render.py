"""Pick pages for the rotation, blank, verification and script sets and draw them by the crop box, 1024 px long side.
-> out/ocrdec/sets.json, out/ocrdec/img/DOC_pP.jpg"""
import json, random, subprocess
from pathlib import Path
O = Path("/home/yassine/OCRL/out/ocrdec"); (O / "img").mkdir(exist_ok=True)
R = random.Random(0)
idx = [json.loads(l) for l in open(O / "index.jsonl")]
key = lambda r: f"{r['doc']}_p{r['page']}"
by = {key(r): r for r in idx}
sets = {}
# rotation
rot = [r for r in idx if abs(r["angle"]) > 45]
upright = [r for r in idx if abs(r["angle"]) < 5 and r["n"] >= 5 and r["src"] != "judged_docs"]
photo = [k for k in by if (k.startswith("0342-") and k.endswith("_p1")) or k == "7701-001-000-013_p22"]
lowtext = [r for r in idx if abs(r["angle"]) < 5 and 0 < r["n"] <= 6 and r["chars"] > 10]  # pages with little text: often photos/figures
up = photo + [key(r) for r in R.sample(lowtext, 6)] + [key(r) for r in R.sample(upright, 30 - len(photo) - 6)]
sets["rotation"] = [{"id": key(r), "label": 1, "angle": round(r["angle"]), "n": r["n"]} for r in rot] + \
                   [{"id": k, "label": 0, "angle": round(by[k]["angle"]), "n": by[k]["n"]} for k in up]
# blank (label 1 = blank)
zero = [r for r in idx if r["n"] == 0]
trivial = [r for r in idx if 0 < r["n"] <= 2 and r["chars"] <= 4]   # only a page number or a stray mark
fewreal = [r for r in idx if 0 < r["n"] <= 2 and r["chars"] > 4]
normal = R.sample([r for r in idx if r["n"] >= 10], 30)
sets["blank"] = [{"id": key(r), "label": 1, "group": "no_lines", "n": 0} for r in zero] + \
                [{"id": key(r), "label": 1, "group": "trivial_marks", "n": r["n"], "text": " | ".join(r["lines"])} for r in trivial] + \
                [{"id": key(r), "label": 0, "group": "one_two_lines", "n": r["n"], "text": " | ".join(r["lines"])} for r in fewreal] + \
                [{"id": key(r), "label": 0, "group": "normal", "n": r["n"]} for r in normal]
# verification: 40 upright text pages, 15-60 lines, <= 5000 chars
cand = [r for r in idx if abs(r["angle"]) < 5 and 15 <= r["n"] <= 60 and 600 <= r["chars"] <= 5000]
ver = R.sample(cand, 40)
docs_used = set()
sets["verify"] = []
for r in ver:
    L = r["lines"]; n = len(L)
    k = max(2, round(0.2 * n)); s = R.randrange(1, n - k)
    omission = L[:s] + L[s + k:]
    other = R.choice([o for o in cand if o["doc"] != r["doc"]])
    j = R.randrange(0, len(other["lines"]) - k); pos = R.randrange(1, n)
    extra = L[:pos] + other["lines"][j:j + k] + L[pos:]
    rep = max(L, key=len) if False else R.choice([x for x in L if len(x) > 15] or L)
    pos2 = R.randrange(n // 3, n)
    loop = L[:pos2] + [rep] * 25 + L[pos2:]
    sets["verify"].append({"id": key(r), "other": key(other), "variants": {"clean": "\n".join(L), "omission": "\n".join(omission),
                           "extra": "\n".join(extra), "loop": "\n".join(loop)}, "removed": k})
# script / document type: 20 upright Arabic text pages from different documents
ar = [r for r in upright if sum('؀' <= c <= 'ۿ' for c in "".join(r["lines"])) > 0.5 * max(1, r["chars"])]
seen = set(); scr = []
for r in R.sample(ar, len(ar)):
    if r["doc"] in seen: continue
    seen.add(r["doc"]); scr.append({"id": key(r), "n": r["n"]})
    if len(scr) == 20: break
sets["script"] = scr
json.dump(sets, open(O / "sets.json", "w"), ensure_ascii=False, indent=1)
need = {it["id"] for s in ("rotation", "blank", "verify", "script") for it in sets[s]}
print({s: len(v) for s, v in sets.items()}, len(need), "images")
for k in sorted(need):
    if (O / "img" / f"{k}.jpg").exists(): continue
    r = by[k]; pdf = f"/home/yassine/data/{r['src']}/{r['doc']}/{r['doc']}.pdf"
    subprocess.run(["pdftoppm", "-cropbox", "-scale-to", "1024", "-jpeg", "-jpegopt", "quality=90", "-f", str(r["page"]), "-l", str(r["page"]),
                    "-singlefile", pdf, str(O / "img" / k)], check=False, timeout=120)
print(len(list((O / "img").glob("*.jpg"))), "drawn")
