"""Compact per-page index of Azure results (angle, line count, lines) for the ocr-decision test. -> out/ocrdec/index.jsonl"""
import glob, json
from pathlib import Path
out = open("/home/yassine/OCRL/out/ocrdec/index.jsonl", "w")
for src in ["mandumah_s3", "unseen_docs", "judged_docs"]:
    for f in sorted(glob.glob(f"/home/yassine/data/{src}/*/*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        d = d.get("analyzeResult", d)
        doc = Path(f).parent.name
        for i, p in enumerate(d.get("pages", [])):
            ls = [l["content"] for l in p.get("lines", [])]
            out.write(json.dumps({"src": src, "doc": doc, "page": i + 1, "angle": p.get("angle") or 0, "n": len(ls),
                                  "chars": sum(map(len, ls)), "lines": ls}, ensure_ascii=False) + "\n")
        del d
