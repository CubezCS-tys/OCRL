"""A cheap contamination check: Nuqta on fresh Mandumah pages, against Azure's text for the same page.

Documents: /home/yassine/data/recent_docs holds Azure JSON for 254 candidates of scripts/recent_eval.py; the ones that
report did NOT use (not chosen, not labelled, not parsed) are taken here, one per journal, seeded random, and their
PDFs fetched from the project's bucket. One body page each: the first of pages 2-6 with 15-120 Azure lines.

    python3 scripts/nuqta/fresh.py prep  [--n 10]   # laptop: -> out/nuqta/fresh/{pages.json, png/*.png}
    (machine) run_nuqta.py --task fresh --mode as-written ... -> fresh/<name>.jsonl, copied to out/nuqta/runs/fresh/
    python3 scripts/nuqta/fresh.py score            # laptop: chrF / CER per model vs Azure, KITAB ocr normalisation

Azure is not ground truth; it is the ruler the project uses for printed text (Azure itself scores chrF 82.5 against
Misraj's labels in the Baseer paper). The point is the comparison: a model far better on a benchmark than on
comparable fresh pages may have seen the benchmark.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = Path("/home/yassine/data/recent_docs")
OUT = ROOT / "out/nuqta/fresh"
AWS = "/home/yassine/inkscript/.venv/bin/aws"
BUCKET = "mandumah-source-docs"


def unused() -> list[str]:
    ch = json.loads((ROOT / "out/recent/chosen.json").read_text())
    ids = lambda x: {c["id"] if isinstance(c, dict) else c for c in (x or [])}
    used = ids(ch["chosen"]) | ids(ch.get("unseen_journal_chosen")) | ids(ch.get("catalogue_chosen"))
    for f in (ROOT / "out/labeller").glob("recent*"):
        if f.is_dir():
            used |= {p.name.rsplit("_p", 1)[0] for p in f.iterdir()}
    used |= {f.name for f in (ROOT / "out/recent").iterdir() if f.is_dir()}
    return sorted(d.name for d in DOCS.iterdir() if d.name not in used and (d / f"{d.name}.json").exists())


def azure_page_text(js: dict, n: int) -> tuple[str, int]:
    ar = js.get("analyzeResult", js)
    p = next(p for p in ar["pages"] if p["pageNumber"] == n)
    lines = [l["content"] for l in p.get("lines", [])]
    return "\n".join(lines), len(lines)


def prep(n: int):
    (OUT / "png").mkdir(parents=True, exist_ok=True)
    rng = random.Random(2027)
    cands = unused()
    rng.shuffle(cands)
    seen_j, rows = set(), []
    for doc in cands:
        if len(rows) >= n:
            break
        j = doc[:4]
        if j in seen_j:
            continue
        js = json.loads((DOCS / doc / f"{doc}.json").read_text(encoding="utf-8"))
        npages = len(js.get("analyzeResult", js)["pages"])
        page = None
        for k in range(2, min(6, npages) + 1):
            _, nl = azure_page_text(js, k)
            if 15 <= nl <= 120:
                page = k
                break
        if page is None:
            continue
        pdf = DOCS / doc / f"{doc}.pdf"
        if not pdf.exists():
            tmp = DOCS / doc / f".{doc}.pdf.part"
            r = subprocess.run([AWS, "s3", "cp", f"s3://{BUCKET}/{doc}/{doc}.pdf", str(tmp), "--only-show-errors"], timeout=900)
            if r.returncode or not tmp.exists():
                print(doc, "fetch failed")
                continue
            tmp.rename(pdf)
        stem = OUT / "png" / f"{doc}_p{page}"
        # 200 dpi as the nuqta library draws a PDF; crop box (the project's known trap)
        subprocess.run(["pdftoppm", "-cropbox", "-r", "200", "-png", "-singlefile", "-f", str(page), "-l", str(page),
                        str(pdf), str(stem)], check=True)
        text, nl = azure_page_text(js, page)
        rows.append({"doc": doc, "page": page, "png": stem.name + ".png", "azure_lines": nl, "azure_text": text})
        seen_j.add(j)
        print(doc, page, nl, flush=True)
    (OUT / "pages.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


def _norm(t: str) -> str:  # KITAB ocr-eval preprocess (scripts/kitab/score.py _preprocess)
    t = t.replace("\n", " ").replace("\t", " ")
    t = re.sub(r"[ً-ٰٟ]", "", t)
    t = re.sub("[إأٱآا]", "ا", t)
    t = t.replace("ة", "ه").replace("ى", "ي")
    t = re.sub(r"(ـ+)|\s+", lambda m: " " if m.group(0).isspace() else "", t).strip()
    return " ".join(t.split())


def _plain(md: str) -> str:  # markup out, cell text kept
    md = re.sub(r"<[^>]+>", " ", md)
    md = re.sub(r"^[ \t]*#{1,6}[ \t]*|^[ \t]*[-*][ \t]+|\*\*|\|", " ", md, flags=re.M)
    return md


def score():
    import Levenshtein
    from sacrebleu import corpus_chrf, sentence_chrf
    rows = json.loads((OUT / "pages.json").read_text(encoding="utf-8"))
    ref = {r["png"]: _norm(r["azure_text"]) for r in rows}
    out = {}
    for f in sorted((ROOT / "out/nuqta/runs/fresh").glob("nuqta_*.pages.jsonl")):
        name = f.name[: -len(".pages.jsonl")]
        hyp = {}
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            hyp[r["key"]] = _norm(_plain(r["raw"]))
        keys = [k for k in ref if k in hyp]
        G, H = [ref[k] for k in keys], [hyp[k] for k in keys]
        cer = sum(Levenshtein.distance(g, h) for g, h in zip(G, H)) / max(sum(map(len, G)), 1)
        out[name] = {"pages": len(keys), "chrf_vs_azure": round(corpus_chrf(H, [G]).score, 2), "cer_vs_azure": round(cer, 4),
                     "per_page": {k: {"chrf": round(sentence_chrf(hyp[k], [ref[k]]).score, 1),
                                      "len_ratio": round(len(hyp[k]) / max(len(ref[k]), 1), 2)} for k in keys}}
    (OUT / "scores.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "score"])
    ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    prep(a.n) if a.cmd == "prep" else score()
