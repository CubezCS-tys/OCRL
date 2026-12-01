"""Run a Nuqta OCR model (served by vLLM, OpenAI-compatible endpoint) on the KITAB-Bench / Misraj tasks our parser was
scored on, the way the model card says: Markdown-mode prompt, the library's input rule (nuqta.preprocess.prepare:
page-shaped images enlarged to 2.4 MP, everything capped at 2.4 MP), greedy, thinking off, 8192 new tokens at most,
repetition penalty 1.0. PDFs are drawn page by page as the library draws them (pypdfium2, 200 dpi).

Runs on the rented machine; writes RAW outputs only (one line per page request), conversion and scoring happen on the
laptop with scripts/nuqta/finalize.py against the ground truth of our own results files.

    python run_nuqta.py --task pdfs --name nuqta_4b --data /work/kitab --nuqta-src /work/nuqta/repo/src/nuqta

Then --fallback re-reads, at native size, every page whose first reading looped (the library's loop guard:
nuqta.ocr.OCR._read_images); records go to <task>/<name>.fallback.jsonl. Resumable (done (idx, page) skipped).
"""
from __future__ import annotations

import argparse
import base64
import importlib.util
import io
import json
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def rows(paths, columns=None):
    import pyarrow.parquet as pq
    i = 0
    for p in paths:
        pf = pq.ParquetFile(p)
        for g in range(pf.metadata.num_row_groups):
            for r in pf.read_row_group(g, columns=columns).to_pylist():
                yield i, r
                i += 1


def samples(task: str, data: Path, pre):
    """(idx, key, [PIL RGB images]) per sample, in the same order and with the same idx as scripts/kitab/run.py."""
    if task == "pdfs":
        import pypdfium2 as pdfium
        pdfs = sorted((data / "repo/pdfs-eval/pdfs").glob("*.pdf"), key=lambda p: int(p.stem[3:]))
        for i, pdf in enumerate(pdfs):
            doc = pdfium.PdfDocument(str(pdf))  # as nuqta.ocr._pdf_pages: 200 dpi, RGB
            ims = [doc[k].render(scale=200 / 72).to_pil().convert("RGB") for k in range(len(doc))]
            yield i, pdf.stem, ims
    elif task in ("misraj_kitab", "misraj_dococr"):
        name = {"misraj_kitab": "KITAB_pdf_to_markdown_reviewed", "misraj_dococr": "Misraj-DocOCR"}[task]
        for i, r in rows(sorted((data / "misraj" / name / "data").glob("*.parquet")), ["image", "uuid"]):
            yield i, str(r.get("uuid") or i), [pre.load_image(r["image"]["bytes"])]
    elif task == "tables":
        for i, r in rows(sorted((data / "hf/tables/data").glob("*.parquet")), ["image"]):
            yield i, str(i), [pre.load_image(r["image"]["bytes"])]
    elif task == "fresh":  # scripts/nuqta/fresh.py pages, copied to /work/nuqta/fresh/png
        for i, f in enumerate(sorted(Path("/work/nuqta/fresh/png").glob("*.png"))):
            yield i, f.name, [pre.load_image(f.read_bytes())]
    else:
        raise SystemExit(f"unknown task {task}")


def png_b64(im) -> str:
    b = io.BytesIO()
    im.save(b, format="PNG")
    return base64.b64encode(b.getvalue()).decode()


def ask(url: str, served: str, prompt: str, im, max_tokens: int) -> dict:
    body = {"model": served, "temperature": 0.0, "max_tokens": max_tokens, "repetition_penalty": 1.0,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png_b64(im)}},
                {"type": "text", "text": prompt}]}]}
    req = urllib.request.Request(f"{url}/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    last = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                d = json.loads(r.read())
            c = d["choices"][0]
            return {"raw": c["message"]["content"] or "", "finish": c.get("finish_reason"),
                    "out_tokens": d.get("usage", {}).get("completion_tokens"), "in_tokens": d.get("usage", {}).get("prompt_tokens")}
        except Exception as e:  # retried, then recorded as an error (never silently empty)
            last = f"{type(e).__name__}: {e}"
            time.sleep(2 ** attempt)
    return {"raw": "", "error": last}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["pdfs", "misraj_kitab", "misraj_dococr", "tables", "fresh"])
    ap.add_argument("--name", required=True, help="nuqta_4b or nuqta_0p8b")
    ap.add_argument("--data", default="/work/kitab")
    ap.add_argument("--nuqta-src", default="/work/nuqta/repo/src/nuqta", help="the library's text.py / preprocess.py")
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--served", default="nuqta")
    ap.add_argument("--out", default="/work/nuqta/runs")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mode", default="markdown", choices=["markdown", "as-written"], help="the card's prompt")
    ap.add_argument("--fallback", action="store_true", help="re-read looped pages at native size (library loop guard)")
    a = ap.parse_args()

    src = Path(a.nuqta_src)
    txt = load_mod(src / "text.py", "nuqta_text")
    pre = load_mod(src / "preprocess.py", "nuqta_preprocess")
    prompt = txt.PROMPTS[a.mode]
    tdir = Path(a.out) / a.task
    tdir.mkdir(parents=True, exist_ok=True)
    main_f = tdir / f"{a.name}.jsonl"
    out_f = tdir / (f"{a.name}.fallback.jsonl" if a.fallback else f"{a.name}.jsonl")
    done = set()
    if out_f.exists():
        for line in out_f.open(encoding="utf-8"):
            r = json.loads(line)
            if not r.get("error"):
                done.add((r["idx"], r["page"]))
    redo = None
    if a.fallback:
        redo = set()
        for line in main_f.open(encoding="utf-8"):
            r = json.loads(line)
            if r.get("error"):
                continue
            if txt.looped(txt.clean(r["raw"])) and tuple(r["size"]) != tuple(r["native_size"]):
                redo.add((r["idx"], r["page"]))
        print(f"fallback: {len(redo)} looped pages with a different native size", flush=True)

    jobs = []
    n = 0
    for idx, key, ims in samples(a.task, Path(a.data), pre):
        if a.limit and n >= a.limit:
            break
        n += 1
        for p, im in enumerate(ims):
            if (idx, p) in done or (redo is not None and (idx, p) not in redo):
                continue
            jobs.append((idx, key, p, len(ims), im))
    print(f"{a.task} {a.name}: {n} samples, {len(jobs)} page requests to run, concurrency {a.concurrency}", flush=True)

    lock = threading.Lock()
    fh = out_f.open("a", encoding="utf-8")
    cnt = {"n": 0, "err": 0, "len": 0}
    t0 = time.time()

    def one(job):
        idx, key, p, npages, im = job
        x = pre.plain(im) if a.fallback else pre.prepare(im)
        t = time.time()
        r = ask(a.url, a.served, prompt, x, a.max_tokens)
        rec = {"idx": idx, "key": key, "page": p, "pages": npages, "size": list(x.size),
               "native_size": list(pre.plain(im).size), "orig_size": list(im.size), "secs": round(time.time() - t, 2), **r}
        with lock:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            cnt["n"] += 1
            cnt["err"] += bool(r.get("error"))
            cnt["len"] += r.get("finish") == "length"
            if cnt["n"] % 20 == 0:
                el = time.time() - t0
                print(f"  {cnt['n']}/{len(jobs)} pages, {60 * cnt['n'] / el:.1f} pages/min, {cnt['err']} errors, "
                      f"{cnt['len']} hit the token limit", flush=True)

    with ThreadPoolExecutor(a.concurrency) as ex:
        list(ex.map(one, jobs))
    fh.close()
    el = time.time() - t0
    summary = {"task": a.task, "name": a.name, "fallback": a.fallback, "pages": len(jobs), "wall_secs": round(el, 1),
               "pages_per_min": round(60 * len(jobs) / max(el, 1e-9), 2), "errors": cnt["err"], "hit_token_limit": cnt["len"],
               "concurrency": a.concurrency, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with (Path(a.out) / "timing.jsonl").open("a") as f:
        f.write(json.dumps(summary) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
