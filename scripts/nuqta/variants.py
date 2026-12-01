"""On the rented machine (it loads the nuqta-ocr library's text.py, third-party code): per page, two readings.

  raw  the output cleaned as Nuqta's own benchmarks/run.py does (think block and code fences removed), nothing else:
       what their published benchmark numbers use
  lib  what the nuqta-ocr library returns (nuqta.ocr.OCR._read_images): a looped first reading is replaced by the
       native-size re-read when that one did not loop; a reading that still loops is trimmed with trim_loops

    python variants.py --runs /work/nuqta/runs --nuqta-src /work/nuqta/repo/src/nuqta
writes <task>/<name>.pages.jsonl next to the raw files.
"""
import argparse
import importlib.util
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="/work/nuqta/runs")
ap.add_argument("--nuqta-src", default="/work/nuqta/repo/src/nuqta")
a = ap.parse_args()
spec = importlib.util.spec_from_file_location("nuqta_text", Path(a.nuqta_src) / "text.py")
txt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(txt)


def load(f):
    out = {}
    if f.exists():
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            if not r.get("error") or (r["idx"], r["page"]) not in out:
                out[(r["idx"], r["page"])] = r
    return out


for main_f in sorted(Path(a.runs).glob("*/nuqta_*.jsonl")):
    if main_f.name.endswith((".fallback.jsonl", ".pages.jsonl")):
        continue
    first = load(main_f)
    fb = load(main_f.with_name(main_f.stem + ".fallback.jsonl"))
    stats = {"pages": 0, "errors": 0, "looped": 0, "fallback_used": 0, "still_looped_trimmed": 0, "hit_token_limit": 0}
    with main_f.with_name(main_f.stem + ".pages.jsonl").open("w", encoding="utf-8") as fh:
        for k in sorted(first):
            r = first[k]
            raw = txt.clean(r.get("raw", ""))
            lib, used, trimmed = raw, False, False
            lp = bool(raw) and txt.looped(raw)
            if lp and k in fb and not fb[k].get("error"):
                t = txt.clean(fb[k]["raw"])
                if not txt.looped(t):
                    lib, used = t, True
            if txt.looped(lib):
                lib, trimmed = txt.trim_loops(lib), True
            stats["pages"] += 1
            stats["errors"] += bool(r.get("error"))
            stats["looped"] += lp
            stats["fallback_used"] += used
            stats["still_looped_trimmed"] += trimmed
            stats["hit_token_limit"] += r.get("finish") == "length"
            fh.write(json.dumps({"idx": r["idx"], "key": r["key"], "page": r["page"], "pages": r["pages"], "raw": raw,
                                 "lib": lib, "looped": lp, "fallback_used": used, "trimmed": trimmed,
                                 "finish": r.get("finish"), "out_tokens": r.get("out_tokens"), "secs": r.get("secs"),
                                 "size": r.get("size"), "orig_size": r.get("orig_size"), "error": r.get("error", "")},
                                ensure_ascii=False) + "\n")
    print(main_f.parent.name, main_f.stem, json.dumps(stats))
