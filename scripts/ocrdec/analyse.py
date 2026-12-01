"""Accuracy / AUROC tables from out/ocrdec/scores.jsonl -> printed, and out/ocrdec/results.json"""
import json, statistics as st
from collections import Counter, defaultdict
from pathlib import Path
O = Path("/home/yassine/OCRL/out/ocrdec")
S = [json.loads(l) for l in open(O / "scores.jsonl")]
sets = json.load(open(O / "sets.json"))
def arfrac(t): return sum('؀' <= c <= 'ۿ' for c in t) / max(1, sum(c.isalpha() for c in t))
azure = {}
for l in open(O / "index.jsonl"):
    r = json.loads(l); azure[f"{r['doc']}_p{r['page']}"] = "\n".join(r["lines"])
def auroc(pos, neg):
    if not pos or not neg: return None
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))
def evalb(pairs):  # [(score, label, id)]
    pos = [s for s, y, _ in pairs if y]; neg = [s for s, y, _ in pairs if not y]
    acc = lambda t: sum((s >= t) == bool(y) for s, y, _ in pairs) / len(pairs)
    ths = sorted({s for s, _, _ in pairs}); best = max(ths + [1.01], key=acc)
    bal = lambda t: 0.5 * (sum(s >= t for s in pos) / max(1, len(pos)) + sum(s < t for s in neg) / max(1, len(neg)))
    wrong = [(i, round(s, 3), y) for s, y, i in pairs if (s >= 0.5) != bool(y)]
    return {"n": len(pairs), "pos": len(pos), "auroc": None if auroc(pos, neg) is None else round(auroc(pos, neg), 3),
            "acc@0.5": round(acc(0.5), 3), "balacc@0.5": round(bal(0.5), 3), "best_t": round(best, 3), "acc@best": round(acc(best), 3),
            "pos_mean": round(st.mean(pos), 3) if pos else None, "neg_mean": round(st.mean(neg), 3) if neg else None, "wrong@0.5": wrong[:8], "n_wrong": len(wrong)}
R = {}
by = defaultdict(dict)
for r in S: by[(r["set"], r["id"])][r["q"]] = r
# 1 rotation
rot = [(v["rotated"]["yes"], v["rotated"]["meta"]["label"], k[1]) for k, v in by.items() if k[0] == "rotation"]
R["rotation: rotated? yes/no"] = evalb(rot)
ori = [(1 - v["orientation"]["probs"][0], v["orientation"]["meta"]["label"], k[1]) for k, v in by.items() if k[0] == "rotation"]
R["rotation: orientation choice (1-P(upright))"] = evalb(ori)
# direction agreement among true sideways pages that the model calls sideways
d = Counter()
for k, v in by.items():
    if k[0] == "rotation" and v["orientation"]["meta"]["label"]:
        o = v["orientation"]; top = o["names"][max(range(4), key=lambda i: o["probs"][i])]
        d[(int(o["meta"]["angle"] > 0), top)] += 1
R["rotation: orientation argmax by Azure angle sign (1 = positive angle)"] = {f"{a}|{b}": c for (a, b), c in sorted(d.items())}
for name, ids in (("photo/known false-turn pages", [x["id"] for x in sets["rotation"] if x["label"] == 0][:2]),):
    R["rotation: " + name] = {i: (by[("rotation", i)]["rotated"]["yes"], by[("rotation", i)]["orientation"]["probs"]) for i in ids}
# 2 blank
bl = [(1 - v["has_text"]["yes"], v["has_text"]["meta"]["label"], k[1]) for k, v in by.items() if k[0] == "blank"]
R["blank: 1-P(has printed text)"] = evalb(bl)
R["blank: is_blank yes/no"] = evalb([(v["is_blank"]["yes"], v["is_blank"]["meta"]["label"], k[1]) for k, v in by.items() if k[0] == "blank"])
g = defaultdict(list)
for k, v in by.items():
    if k[0] == "blank": g[v["has_text"]["meta"]["group"]].append(round(v["has_text"]["yes"], 2))
R["blank: P(has text) by group (median, min, max)"] = {a: (st.median(b), min(b), max(b), len(b)) for a, b in g.items()}
# 3 text layer
L = {k[1]: v for k, v in by.items() if k[0] == "layer"}
lab = {i: v["garbled"]["meta"]["label"] for i, v in L.items()}
R["layer labels"] = dict(Counter(lab.values()))
def lay(q, posl, negl=("usable",), f=lambda r: r["yes"]):
    return evalb([(f(L[i][q]), lab[i] in posl, i) for i in L if lab[i] in posl or lab[i] in negl])
R["layer: garbled? (garbled vs usable)"] = lay("garbled", ("garbled",))
R["layer: omission? (missing vs usable)"] = lay("omission", ("missing",))
R["layer: omission? (real-empty only vs usable)"] = evalb([(L[i]["omission"]["yes"], lab[i] == "missing", i) for i in L if lab[i] == "usable" or (lab[i] == "missing" and not L[i]["omission"]["meta"]["synthetic"])])
R["layer: extra? (duplicated vs usable)"] = lay("extra", ("duplicated",))
R["layer: garbled? (duplicated vs usable)"] = lay("garbled", ("duplicated",))
R["layer: any problem = max(garbled,omission,extra) (all bad vs usable)"] = lay("garbled", ("garbled", "missing", "duplicated"), f=lambda r: 0) if False else \
    evalb([(max(L[i][q]["yes"] for q in ("garbled", "omission", "extra")), lab[i] != "usable", i) for i in L])
R["layer: 1-P(usable) choice (all bad vs usable)"] = evalb([(1 - L[i]["layer"]["probs"][0], lab[i] != "usable", i) for i in L])
cm = Counter()
for i in L:
    o = L[i]["layer"]; cm[(lab[i], o["names"][max(range(4), key=lambda j: o["probs"][j])])] += 1
R["layer: choice confusion (truth|pred)"] = {f"{a}|{b}": c for (a, b), c in sorted(cm.items())}
R["layer: garbled? on garbled pages, by born-digital"] = None
# 4 verification
V = defaultdict(dict)
for k, v in by.items():
    if k[0].startswith("verify:"): V[k[1]][k[0][7:]] = v
arab = {i for i in V if arfrac(azure[i]) > 0.5}
for sub, ids in (("arabic", arab), ("all", set(V))):
    for q in ("extra", "omission", "loop"):
        R[f"verify[{sub}]: {q} (variant {q} vs clean)"] = evalb([(V[i][var][q]["yes"], var == q, f"{i}:{var}") for i in ids for var in ("clean", q)])
    for q in ("extra", "omission", "loop"):
        R[f"verify[{sub}]: mean P({q}) per variant"] = {var: round(st.mean(V[i][var][q]["yes"] for i in ids), 3) for var in ("clean", "omission", "extra", "loop")}
    R[f"verify[{sub}]: any flag max(extra,omission,loop)>=0.5 on clean"] = round(st.mean(max(V[i]["clean"][q]["yes"] for q in ("extra", "omission", "loop")) >= 0.5 for i in ids), 3)
# 5 script / Arabic
P = {k[1]: v for k, v in by.items() if k[0] == "page"}
truth = {i: arfrac(azure[i]) for i in P}
ia = [(P[i]["is_arabic"]["yes"], truth[i] > 0.5, i) for i in P if truth[i] > 0.5 or (truth[i] < 0.1 and len(azure[i]) > 100)]
R["script: is_arabic yes/no (Azure text >50% Arabic letters vs <10% with >100 chars)"] = evalb(ia)
sc = Counter(); sw = []
for i in P:
    o = P[i]["script"]; top = o["names"][max(range(len(o["names"])), key=lambda j: o["probs"][j])]
    t = "arabic" if truth[i] > 0.5 else ("latin" if truth[i] < 0.1 and len(azure[i]) > 100 else "mixed/none")
    sc[(t, top)] += 1
    if t == "arabic" and top != "arabic": sw.append(i)
R["script choice (truth|pred)"] = {f"{a}|{b}": c for (a, b), c in sorted(sc.items())}
R["script: arabic pages called non-arabic"] = sw[:10]
s20 = [x["id"] for x in sets["script"]]
R["script: the 20 Arabic text pages: is_arabic>=0.5, script argmax=arabic"] = (sum(P[i]["is_arabic"]["yes"] >= 0.5 for i in s20),
    sum(P[i]["script"]["names"][max(range(7), key=lambda j: P[i]["script"]["probs"][j])] == "arabic" for i in s20), len(s20))
dt = Counter()
for i in P:
    o = P[i]["doctype"]; dt[o["names"][max(range(len(o["names"])), key=lambda j: o["probs"][j])]] += 1
R["doctype argmax over all pages (no ground truth; collection is mostly journal articles and theses)"] = dict(dt)
R["page-set has_text on Arabic text pages: share >=0.5"] = round(st.mean(P[i]["has_text"]["yes"] >= 0.5 for i in P if truth[i] > 0.5 and len(azure[i]) > 300), 3)
R["page-set rotated>=0.5 on upright Arabic text pages (false turn rate)"] = round(st.mean(P[i]["rotated"]["yes"] >= 0.5 for i in P if truth[i] > 0.5 and len(azure[i]) > 300 and i not in {x["id"] for x in sets["rotation"] if x["label"]}), 3)
# speed
ms = defaultdict(list)
for r in S: ms["image only" if r["set"] in ("rotation", "blank", "page") else "with transcription"].append(r["ms"])
R["speed ms per question (median, p90), single stream, plain transformers, no kernel extras"] = {k: (st.median(v), sorted(v)[int(.9 * len(v))], len(v)) for k, v in ms.items()}
json.dump(R, open(O / "results.json", "w"), ensure_ascii=False, indent=1)
for k, v in R.items(): print(k, "=>", json.dumps(v, ensure_ascii=False))
