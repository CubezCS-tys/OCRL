"""Label the sampled text layers and pick about 60-70 pages; draw their images. -> out/ocrdec/textlayer.json"""
import json, random, subprocess
from pathlib import Path
O = Path("/home/yassine/OCRL/out/ocrdec"); R = random.Random(2)
def bad(t):
    s = [c for c in t if not c.isspace() and not (0x200E <= ord(c) <= 0x202E)]
    b = sum(0xE000 <= ord(c) <= 0xF8FF or 0xFB50 <= ord(c) <= 0xFEFF or 0x80 <= ord(c) <= 0x24F or c == "�" or ord(c) < 32 for c in s)
    return b / max(1, len(s))
rs = [json.loads(l) for l in open(O / "textlayer_cands.jsonl")]
groups = {"usable": [], "garbled": [], "duplicated": [], "missing": []}
for r in rs:
    r["bad"] = round(bad(r["text"]), 3); r["born"] = int(r["fonts"] > 0 and not r["page_image"])
    if r["layer_chars"] < 20: groups["missing"].append(r)
    elif r["rec"] >= 0.85 and r["prec"] >= 0.8 and r["bad"] < 0.03: groups["usable"].append(r)
    elif r["bad"] >= 0.15 or r["rec"] < 0.6: groups["garbled"].append(r)
    elif r["rec"] >= 0.85 and r["prec"] < 0.65 and r["bad"] < 0.03: groups["duplicated"].append(r)
print({k: len(v) for k, v in groups.items()}, "born among usable:", sum(r["born"] for r in groups["usable"]))
pick = []
u = sorted(groups["usable"], key=lambda r: -r["born"]); bu = [r for r in u if r["born"]]; su = [r for r in u if not r["born"]]
for r in bu + R.sample(su, 20 - len(bu)): pick.append({**r, "label": "usable"})
for r in groups["garbled"]: pick.append({**r, "label": "garbled"})
for r in R.sample(groups["duplicated"], min(15, len(groups["duplicated"]))): pick.append({**r, "label": "duplicated"})
# missing layer: real ones are rare here, so give scanned pages with an empty transcription
for r in R.sample(su, 12): pick.append({**r, "label": "missing", "text": "", "synthetic": 1})
for r in groups["missing"]: pick.append({**r, "label": "missing"})
json.dump(pick, open(O / "textlayer.json", "w"), ensure_ascii=False)
from collections import Counter; print(Counter(p["label"] for p in pick), len(pick))
idx = {}
for l in open(O / "index.jsonl"):
    r = json.loads(l); idx[f"{r['doc']}_p{r['page']}"] = r
for p in pick:
    k = p["id"]
    if (O / "img" / f"{k}.jpg").exists(): continue
    r = idx[k]; pdf = f"/home/yassine/data/{r['src']}/{r['doc']}/{r['doc']}.pdf"
    subprocess.run(["pdftoppm", "-cropbox", "-scale-to", "1024", "-jpeg", "-jpegopt", "quality=90", "-f", str(r["page"]), "-l", str(r["page"]), "-singlefile", pdf, str(O / "img" / k)], timeout=120, stderr=subprocess.DEVNULL)
print(len(list((O / "img").glob("*.jpg"))))
