"""Final training labels for the next round, one file per page in out/labeller/next_final/, plus agreement figures.

Weak-kind pages: Opus 5.5's labels. Where Flash refereed the page, each line takes the type at least two of
Haiku, Opus and Flash gave it (Opus's type when all three differ). Blocks come from whichever of Opus or Flash
matches those majority types on more lines (Opus on a tie); a block whose lines then carry more than one type is cut
into consecutive runs of one type. Ordinary pages: Haiku's labels. A page is kept only if its label names every line
id of the page exactly once; when the chosen source fails that, the next source in line is tried, else the page is left
out and listed. Each page file records its source; _sources.json lists them all.

    uv run python scripts/next_final.py
"""
import json
from collections import Counter
from pathlib import Path

L = Path("out/labeller")
H, O, F, OUT = L / "next_haiku", L / "next_opus55", L / "next_flash", L / "next_final"
pages = json.load(open(L / "next_pages.json"))["pages"]


def load(folder, name):
    try:
        return json.load(open(folder / f"{name}.json"))["blocks"]
    except Exception:
        return None


def ok(blocks, ids):
    used = [x for b in blocks for x in b.get("lines", [])] if blocks else None
    return used is not None and len(used) == len(set(used)) and set(used) == ids


def types(blocks):
    return {x: b["type"] for b in blocks for x in b["lines"]} if blocks else {}


def cut(blocks):
    return {frozenset(b["lines"]) for b in blocks if b["lines"]} if blocks else set()


def recut(blocks, maj):
    out = []
    for b in blocks:
        for x in b["lines"]:
            t = maj[x]
            if out and out[-1]["_src"] is b and out[-1]["type"] == t:
                out[-1]["lines"].append(x)
            else:
                out.append({"type": t, "lines": [x], "_src": b})
    return [{"type": b["type"], "lines": b["lines"]} for b in out]


agree = {k: [0, 0, 0, 0] for k in ("haiku-opus", "opus-flash", "haiku-flash")}  # lines same, lines, blocks same, blocks union


def tally(k, A, B, ids):
    ta, tb = types(A), types(B)
    agree[k][0] += sum(ta.get(x) == tb.get(x) for x in ids); agree[k][1] += len(ids)
    ca, cb = cut(A), cut(B); agree[k][2] += len(ca & cb); agree[k][3] += len(ca | cb)


OUT.mkdir(parents=True, exist_ok=True)
sources, dropped, pq = {}, [], Counter()
pq_pages = Counter()
for p in pages:
    name = p["page"]
    ids = {l["id"] for l in json.load(open(L / "next_inputs" / name / "lines.json", encoding="utf-8"))}
    h, o, f = load(H, name), load(O, name), load(F, name)
    weak = p["why"].startswith("weak kind")
    final = src = None
    if weak:
        if h and o: tally("haiku-opus", h, o, ids)
        if f is not None and (F / f"{name}.json").exists():
            if o: tally("opus-flash", o, f, ids)
            if h: tally("haiku-flash", h, f, ids)
            th, to, tf = types(h), types(o), types(f)
            maj = {}
            for x in ids:
                c = Counter(t for t in (th.get(x), to.get(x), tf.get(x)) if t)
                best = c.most_common(1)
                maj[x] = best[0][0] if best and best[0][1] >= 2 else (to.get(x) or tf.get(x) or th.get(x))
            cands = [(s, b) for s, b in (("opus", o), ("flash", f)) if ok(b, ids)]
            cands.sort(key=lambda sb: -sum(types(sb[1]).get(x) == maj[x] for x in ids))  # stable: Opus first on a tie
            if cands:
                s, b = cands[0]; final, src = recut(b, maj), f"vote, blocks from {s}"
        if final is None:
            for s, b in (("opus", o), ("haiku", h)):
                if ok(b, ids): final, src = b, s; break
    else:
        if ok(h, ids): final, src = h, "haiku"
    if final is None:
        dropped.append(name); continue
    assert ok(final, ids)
    (OUT / f"{name}.json").write_text(json.dumps({"page": name, "source": src, "weak": weak, "blocks": final}, ensure_ascii=False), encoding="utf-8")
    sources[name] = src
    n = sum(len(b["lines"]) for b in final if b["type"] == "pull_quote")
    pq[src] += n; pq_pages[src] += n > 0
json.dump({"sources": sources, "dropped": dropped}, open(OUT / "_sources.json", "w"), indent=0)
print(f"{len(sources)} pages written, {len(dropped)} left out: {dropped[:10]}")
print("by source:", dict(Counter(sources.values())))
for k, (a, n, b, u) in agree.items():
    if n: print(f"{k}: line types {a / n:.1%} of {n} lines; blocks cut identically {b / max(u, 1):.1%}")
print("pull_quote lines by source:", dict(pq), "| pages with any:", dict(pq_pages), "| total lines", sum(pq.values()), "pages", sum(pq_pages.values()))
