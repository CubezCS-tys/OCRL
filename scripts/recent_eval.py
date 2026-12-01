"""Two scores for the GPU page on recent documents: with the owner's Azure JSON and without it.

30 documents chosen at random (seed 2026) from journals that published in 2021-2026, one document a journal, each
document itself from 2021-2026 (year from the Desk database's catalogue records: catalogue_record_documents joined to
catalogue_records.year_int) and 4 to 40 pages long, none used anywhere in this project before. Journals in no training
set come first. Each is parsed twice by the GPU page (scripts/serve.py behind http://127.0.0.1:8090), pages 1 to
min(15, pages), with and without its JSON; the masters are copied back to out/recent/ID/{json,plain}/.
Reference labels (first 8 pages of each): Claude agents looking at the page pictures, in out/labeller/recent_claude/, on out/labeller/recent_inputs (scripts/check_pages.py --set recent);
scored by scripts/e2e_judged.py --set recent.

    uv run python scripts/recent_eval.py choose            # -> out/recent/chosen.json (fetches each candidate's JSON)
    uv run python scripts/recent_eval.py fetchpdf
    uv run python scripts/recent_eval.py pages             # -> out/labeller/recent_pages.json (first 15 pages, census kinds)
    uv run python scripts/recent_eval.py parse             # both modes, one upload at a time -> out/recent/runs.json
    uv run python scripts/recent_eval.py score             # e2e_judged --score-master for each master
    uv run python scripts/recent_eval.py report            # -> out/recent/report.html
"""
import argparse, json, random, re, sqlite3, subprocess, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "out/recent"
LAB = ROOT / "out/labeller"
DOCS = Path("/home/yassine/data/recent_docs")
DESK = "/home/yassine/data/inkscript_labelled/data/desk/releases/R20261104T151029.db"
IDS_MAIN = Path("/home/yassine/inkscript/experiments/44_bucket_map/out/ids_main.txt")
AWS = "/home/yassine/inkscript/.venv/bin/aws"
BUCKET = "mandumah-source-docs"
SEED, N, MAXP, SCORED = 2026, 30, 15, 8
KEYED = {"0073-000-239-002", "0175-000-004-016", "0499-026-119-022", "0013-002-001-005"}
URL = "http://127.0.0.1:8090"


def stems_of(folder: Path) -> set:
    return {p.name.rsplit("_p", 1)[0] for p in folder.iterdir()} if folder.exists() else set()


def used() -> tuple[set, set, dict]:
    """(every id used anywhere, journals in a training set, sizes by source)."""
    S = {}
    for f in sorted(LAB.glob("*_inputs")):
        S[f.name] = stems_of(f)
    for f in (ROOT / "data/reader").glob("*ids*.json"):
        S["reader:" + f.name] = set(json.load(open(f)))
    for f in (ROOT / "data/realink").glob("*_ids.json"):
        S["realink:" + f.name] = set(json.load(open(f)))
    S["locked"] = set(json.load(open(ROOT / "data/locked_exam_ids.json")))
    S["inkscript_v2_testset"] = set(Path("/home/yassine/inkscript_v2/data/testset/ids.txt").read_text().split())
    S["keyed"] = KEYED
    for d in ("check_docs", "unseen_docs", "judged_docs", "user_docs", "mandumah_s3"):
        p = Path("/home/yassine/data") / d
        S[d] = {q.name for q in p.iterdir()} if p.exists() else set()
    db = sqlite3.connect(f"file:{DESK}?mode=ro", uri=True)
    S["desk_db"] = {r[0] for r in db.execute("select distinct stem from versions")} | {r[0] for r in db.execute("select distinct stem from pages")}
    S["census"] = set(np.load(ROOT / "out/census/pages.npz")["stem"].tolist())
    for f in ("check_candidates.json", "unseen_pages.json", "next_pages.json", "user_pages.json"):
        p = LAB / f
        if p.exists():
            j = json.loads(p.read_text())
            S[f] = {c.get("id") or c.get("doc") for c in j.get("candidates", j.get("pages", []))}
    allu = set().union(*S.values())
    train_src = ["bulk_inputs", "desk_inputs", "fresh_inputs", "next_inputs", "next_weak_inputs", "next_referee_inputs", "desk_db",
                 "reader:train_ids.json", "reader:train_ids_v1.json", "realink:train_ids.json"]
    train_j = {s[:4] for k in train_src for s in S.get(k, ())}
    return allu, train_j, {k: len(v) for k, v in S.items()}


def aws(*args, timeout=600):
    return subprocess.run([AWS, *args], capture_output=True, text=True, timeout=timeout)


def fetch(doc: str, what: str) -> str:
    d = DOCS / doc; d.mkdir(parents=True, exist_ok=True); f = d / f"{doc}.{what}"
    if f.exists() and f.stat().st_size:
        return "have"
    tmp = d / f".{doc}.{what}.part"
    r = aws("s3", "cp", f"s3://{BUCKET}/{doc}/{doc}.{what}", str(tmp), "--only-show-errors", timeout=900)
    if r.returncode or not tmp.exists() or not tmp.stat().st_size:
        tmp.unlink(missing_ok=True); return "failed"
    tmp.rename(f); return "fetched"


def choose() -> None:
    allu, train_j, sizes = used()
    ids = {l.strip() for l in open(IDS_MAIN) if l.strip()}
    db = sqlite3.connect(f"file:{DESK}?mode=ro", uri=True)
    rows = db.execute("""select c.stem, r.year_int, r.page_first, r.page_last, r.type, r.journal_code from catalogue_record_documents c
                         join catalogue_records r on r.c999=c.c999 where r.year_int between 2021 and 2026""").fetchall()
    title = {}
    for jid, t, chosen in db.execute("select journal_id, title, is_chosen from journal_titles order by is_chosen"):
        title[jid[1:]] = t
    by_j = defaultdict(list)
    for stem, y, p0, p1, typ, jc in rows:
        if stem not in ids or stem in allu:
            continue
        if p0 and p1 and not (4 <= p1 - p0 + 1 <= 40):
            continue
        by_j[stem[:4]].append({"id": stem, "year": y, "catalogue_pages": (p1 - p0 + 1) if p0 and p1 else None, "type": typ})
    rng = random.Random(SEED)
    js = sorted(by_j); rng.shuffle(js)
    js.sort(key=lambda j: j in train_j)  # journals in no training set first (stable: random within each group)
    chosen, tried = [], []
    for j in js:
        if len(chosen) >= N:
            break
        docs = sorted(by_j[j], key=lambda r: r["id"]); rng.shuffle(docs)
        for c in docs[:3]:
            st = fetch(c["id"], "json")
            note = st
            if st != "failed":
                try:
                    az = json.loads((DOCS / c["id"] / f"{c['id']}.json").read_text(encoding="utf-8")); az = az.get("analyzeResult", az)
                    n = len(az["pages"]); nl = sum(len(p.get("lines", [])) for p in az["pages"][:MAXP])
                    if not 4 <= n <= 40: note = f"{n} pages"
                    elif nl < 20: note = f"only {nl} lines"
                    else:
                        chosen.append({**c, "journal": j, "journal_title": title.get(j, ""), "journal_in_training": j in train_j, "pages": n,
                                       "parse_first": 1, "parse_last": min(n, MAXP)}); note = "chosen"
                except Exception as e:
                    note = f"bad json: {type(e).__name__}"
            tried.append({"id": c["id"], "note": note}); print(c["id"], note, flush=True)
            if note == "chosen":
                break
    out = {"seed": SEED, "made": time.strftime("%Y-%m-%d %H:%M"), "excluded_sources": sizes, "ids_used_total": len(allu),
           "journals_with_candidates": len(by_j), "journals_with_candidates_not_in_training": sum(j not in train_j for j in by_j),
           "training_journals_definition": "first 4 digits of any id in bulk/desk/fresh/next/next_weak/next_referee inputs, the Desk database, "
                                           "data/reader/train_ids*.json, data/realink/train_ids.json",
           "chosen": chosen, "tried": tried}
    (OUT / "chosen.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(chosen)} chosen; {sum(not c['journal_in_training'] for c in chosen)} from journals in no training set; "
          f"{len(by_j)} journals had candidates ({out['journals_with_candidates_not_in_training']} not in training)")


def fetchpdf() -> None:
    for c in json.loads((OUT / "chosen.json").read_text())["chosen"]:
        print(c["id"], fetch(c["id"], "pdf"), flush=True)


def pages() -> None:
    """Every page 1..parse_last with 1-400 Azure lines, with its census kind (as check_pages.page_rows)."""
    import tempfile
    import check_pages as C
    ch = {c["id"]: c for c in json.loads((OUT / "chosen.json").read_text())["chosen"]}
    tmp = Path(tempfile.mkdtemp())  # only the chosen documents (DOCS also holds candidates that were not taken)
    for d in ch:
        (tmp / d).symlink_to(DOCS / d)
    C.DOCS = tmp
    rows = [r for r in C.page_rows() if r["doc"] in ch and r["number"] <= min(SCORED, ch[r["doc"]]["parse_last"]) and 1 <= r["lines"] <= 400]
    for r in rows:
        r["page"] = f"{r['doc']}_p{r['number']}"
    out = {"seed": SEED, "made": time.strftime("%Y-%m-%d %H:%M"), "note": "recent documents (2021-2026), first 8 pages scored; reference by Claude agents looking at the pages",
           "documents": len({r["doc"] for r in rows}), "pages": sorted(rows, key=lambda r: (r["doc"], r["number"]))}
    (LAB / "recent_pages.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(rows)} pages from {out['documents']} documents")


def box():
    env = dict(l.strip().split("=", 1) for l in open(ROOT / "out/gpu/box.env") if "=" in l)
    return env["HOST"], env["PORT"]


def scp_back(job: str, dest: Path) -> bool:
    host, port = box(); dest.mkdir(parents=True, exist_ok=True)
    ok = True
    for f in ("master.json", "view.html"):
        r = subprocess.run(["scp", "-q", "-i", str(Path.home() / ".ssh/id_ed25519_vast"), "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=20",
                            "-P", port, f"root@{host}:/work/out/uploads/{job}/{f}", str(dest / f)], capture_output=True, timeout=300)
        ok &= r.returncode == 0
    return ok


def upload(doc: str, first: int, last: int, with_json: bool) -> dict:
    import urllib.request, urllib.parse
    pdf = (DOCS / doc / f"{doc}.pdf").read_bytes()
    q = {"name": f"{doc}.pdf", "first": first, "last": last}
    body = pdf
    if with_json:
        q["pdf_size"] = len(pdf); body = pdf + (DOCS / doc / f"{doc}.json").read_bytes()
    req = urllib.request.Request(f"{URL}/upload?{urllib.parse.urlencode(q)}", data=body, method="POST", headers={"Content-Type": "application/octet-stream"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            j = json.loads(r.read())
    except urllib.error.HTTPError as e:
        return {"state": "refused", "error": e.read().decode(errors="replace")[:300], "wall": time.time() - t0}
    jid = j["id"]
    while True:
        time.sleep(3)
        try:
            with urllib.request.urlopen(f"{URL}/status/{jid}", timeout=60) as r:
                s = json.loads(r.read())
        except Exception as e:
            if time.time() - t0 > 3600: return {"id": jid, "state": "timeout", "error": str(e)}
            continue
        if s["state"] in ("done", "failed"):
            s = {k: s.get(k) for k in ("state", "error", "seconds", "parse_seconds", "blocks", "pages", "first", "last", "azure", "draw_pace", "read_pace")}
            s.update(id=jid, wall=round(time.time() - t0, 1)); return s
        if time.time() - t0 > 3600:
            return {"id": jid, "state": "timeout", "wall": time.time() - t0}


def parse() -> None:
    f = OUT / "runs.json"
    runs = json.loads(f.read_text()) if f.exists() else {}
    for c in json.loads((OUT / "chosen.json").read_text())["chosen"]:
        for mode in ("json", "plain"):
            key = f"{c['id']}/{mode}"
            if runs.get(key, {}).get("state") == "done" and (OUT / key / "master.json").exists():
                continue
            s = upload(c["id"], c["parse_first"], c["parse_last"], mode == "json")
            if s["state"] == "done":
                s["copied"] = scp_back(s["id"], OUT / key)
                n = s.get("pages") or (c["parse_last"] - c["parse_first"] + 1)
                s["sec_page"] = round(s["seconds"] / n, 2) if s.get("seconds") else None
            runs[key] = s
            f.write_text(json.dumps(runs, indent=1))
            print(key, s["state"], s.get("seconds"), "s", s.get("sec_page"), "s/page", s.get("error") or "", flush=True)


def score() -> None:
    """Both modes against the same labels: out/e2e/recent_json.json and recent_plain.json (e2e_judged's format, so --show and
    --compare work), every scored page of every document; a document whose parse failed counts as all lost."""
    import e2e_judged as E
    E.use_set("recent")
    refs = E.load_reference()
    refs = {pg: r for pg, r in refs.items() if (LAB / "recent_claude" / f"{pg}.json").exists()}
    runs = json.loads((OUT / "runs.json").read_text())
    for mode in ("json", "plain"):
        res = {"name": f"recent_{mode}", "set": "recent", "config": {"typer": "GPU page (Qwen structure)", "reader": "Azure's lines" if mode == "json" else "our lines"},
               "when": time.strftime("%Y-%m-%d %H:%M"), "pages": {}, "errors": []}
        masters = {}
        for pg, ref in sorted(refs.items()):
            d = ref["doc"]
            if d not in masters:
                f = OUT / d / mode / "master.json"
                masters[d] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
            m = masters[d]
            if m is None:
                res["errors"].append(pg)
            s = E.score_page(m, ref)
            r = runs.get(f"{d}/{mode}", {}); n = r.get("pages") or 1
            s["c"].update(pages=1, s_draw=0.0, s_read=(r.get("seconds") or 0) / n, s_structure=0.0)
            res["pages"][pg] = {"kind": ref["kind"], **s}
        E.save(res)
        print(E.summary(res)); print()


YEAR = re.compile(r"(?<![0-9٠-٩])((?:19|20)[0-9]{2}|(?:١٩|٢٠)[٠-٩]{2}|14[0-9]{2}|١٤[٠-٩]{2})(?![0-9٠-٩])")


def year_from_azure(az: dict) -> tuple[int | None, list]:
    """A lower bound on the publication year from Azure's text of the first two pages: the latest Gregorian year printed
    there (Hijri 14xx converted, -579/-578), ignoring anything after 2026. A paper cannot print a year after it appeared,
    so a latest year of 2021 or later means it appeared in 2021 or later."""
    ys = []
    for pg in az["pages"][:2]:
        for l in pg.get("lines", []):
            for m in YEAR.findall(l["content"]):
                y = int(m.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")))
                if 1400 <= y <= 1450: y += 579
                if 1900 <= y <= 2026: ys.append(y)
    return (max(ys) if ys else None), sorted(set(ys))


def choose_unseen() -> None:
    """Journals in no training set have no catalogue year here: take the latest issue (highest volume and issue in the id)
    of each, in a seeded random order, and keep a document whose first two pages print a year in 2021-2026. These come
    first in out/recent/chosen.json; the catalogue-dated documents fill the rest."""
    allu, train_j, sizes = used()
    by = defaultdict(list)
    for i in (l.strip() for l in open(IDS_MAIN)):
        if i and i[:4] not in train_j and i not in allu:
            by[i[:4]].append(i)
    rng = random.Random(SEED + 1)
    js = sorted(by); rng.shuffle(js)
    got, tried = [], []
    for j in js[:120]:
        if len(got) >= N:
            break
        latest = max(i.split("-")[1:3] for i in by[j])
        docs = sorted(i for i in by[j] if i.split("-")[1:3] == latest); rng.shuffle(docs)
        for d in docs[:2]:
            note = fetch(d, "json")
            if note != "failed":
                try:
                    az = json.loads((DOCS / d / f"{d}.json").read_text(encoding="utf-8")); az = az.get("analyzeResult", az)
                    n = len(az["pages"]); nl = sum(len(p.get("lines", [])) for p in az["pages"][:MAXP]); y, ys = year_from_azure(az)
                    if not 4 <= n <= 40: note = f"{n} pages"
                    elif nl < 20: note = f"only {nl} lines"
                    elif not y or y < 2021: note = f"year {y}"
                    else:
                        got.append({"id": d, "year": y, "year_source": "latest year printed on pages 1-2 (Azure text): " + ",".join(map(str, ys[-4:])),
                                    "type": "", "journal": j, "journal_title": "", "journal_in_training": False, "pages": n,
                                    "parse_first": 1, "parse_last": min(n, MAXP)}); note = "chosen"
                except Exception as e:
                    note = f"bad json: {type(e).__name__}"
            tried.append({"id": d, "note": note}); print(d, note, flush=True)
            if note == "chosen":
                break
    f = OUT / "chosen.json"; old = json.loads(f.read_text())
    if "catalogue_chosen" not in old:
        old["catalogue_chosen"] = old["chosen"]
    cat = [dict(c, year_source="catalogue record (Desk database)") for c in old["catalogue_chosen"]]
    old["unseen_journal_chosen"] = got; old["unseen_tried"] = tried
    old["chosen"] = got + cat[:N - len(got)]
    old["note"] = (f"{len(got)} documents from journals in no training set (year read from the first pages), the rest from the catalogue-dated "
                   "list (every journal with a catalogue year is in a training set)")
    f.write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(got)} from unseen journals ({len(js)} such journals); {len(old['chosen'])} chosen in all")


# Judgement calls the labellers flagged (reported apart, not silently counted as parser errors): a lenient type score
# accepts these (reference -> ours) pairs, and block scores are also given without the pages whose paragraph breaks
# had to be guessed (no indentation).
CAPS = {"table_caption", "figure_caption", "other", "footnote"}
LENIENT = {("list_item", "paragraph"), ("paragraph", "list_item"), ("paragraph", "heading"), ("paragraph", "pull_quote"),
           ("figure", "running_head"), ("running_head", "figure")} | {(x, y) for x in CAPS for y in CAPS}
GUESSED = {"1817-000-059-015_p3", "1817-000-059-015_p4", "1817-000-059-015_p6", "2210-016-001-016_p5", "1698-013-002-013_p5",
           "1698-013-002-013_p8", "2537-010-018-011_p8", "1371-000-080-025_p2", "2154-005-001-002_p2", "2328-016-002-003_p3"}
GUESSED_DOCS = {"2299-034-005-007"}  # named without a page: all its scored pages


def guessed(pg: str) -> bool:
    return pg in GUESSED or pg.rsplit("_p", 1)[0] in GUESSED_DOCS


def lenient_right(p: dict) -> int:
    return p["c"].get("maj_right", 0) + sum((w["ref"], w["ours"]) in LENIENT for w in p["wrong"])


def report() -> None:
    """out/recent/report.html: the two scores at the top, every measure, per kind of page, per document, biggest differences."""
    import html as H
    import e2e_judged as E
    E.use_set("recent")
    ch = json.loads((OUT / "chosen.json").read_text())["chosen"]
    runs = json.loads((OUT / "runs.json").read_text())
    R = {m: E.load(f"recent_{m}") for m in ("json", "plain")}
    notes = json.loads((OUT / "notes.json").read_text()) if (OUT / "notes.json").exists() else {}
    f = lambda v, d=1: "—" if v != v else f"{v:.{d}f}"
    M = {}
    for m, res in R.items():
        tot, kinds = E.aggregate(res)
        tot = __import__('collections').Counter(tot)
        docs = defaultdict(lambda: __import__("collections").Counter())
        for pg, p in res["pages"].items():
            docs[pg.rsplit("_p", 1)[0]].update(p["c"])
        M[m] = {"all": E.metrics(tot), "kinds": {k: E.metrics(c) for k, c in kinds.items()}, "docs": {d: E.metrics(c) for d, c in docs.items()}, "tot": tot}
        ng = __import__("collections").Counter()
        for pg, p in res["pages"].items():
            if not guessed(pg): ng.update(p["c"])
        M[m]["all"]["types_lenient"] = E.pct(sum(lenient_right(p) for p in res["pages"].values()), tot["maj_lines"])
        q = E.metrics(ng)
        M[m]["all"].update(blocks_exact_noguess=q["blocks_exact"], blocks_split_noguess=q["blocks_split"], blocks_merged_noguess=q["blocks_merged"], pages_noguess=q["pages"])
        M[m]["all"]["types_noguess"] = q["types"]
        for d in M[m]["docs"]:
            ps = [p for pg, p in res["pages"].items() if pg.rsplit("_p", 1)[0] == d]
            M[m]["docs"][d]["types_lenient"] = E.pct(sum(map(lenient_right, ps)), sum(p["c"].get("maj_lines", 0) for p in ps))
    rows = [("Line types right", "types", 1, "higher"), ("Line types right, lenient on flagged calls", "types_lenient", 1, "higher"),
            ("Blocks exact", "blocks_exact", 1, "higher"), ("Blocks exact, without guessed-break pages", "blocks_exact_noguess", 1, "higher"), ("Lines lost", "lost", 1, "lower"),
            ("Blocks split", "blocks_split", 1, "lower"), ("Blocks merged", "blocks_merged", 1, "lower"), ("Reading order in a block", "order_in", 1, "higher"),
            ("Reading order across blocks", "order_across", 1, "higher"), ("Reading order in tables", "order_table", 1, "higher"),
            ("Text differing from Azure (chars)", "text_vs_azure", 2, "lower"), ("Seconds a page (whole job)", "sec_page", 2, "lower")]
    a, b = M["json"]["all"], M["plain"]["all"]
    T = []
    T.append(f"<div class=tiles><div class=tile><h2>With the Azure JSON</h2><div class=big>{f(a['types'])}%</div><div>line types right</div><div class=big>{f(a['blocks_exact'])}%</div><div>blocks exact</div></div>"
             f"<div class=tile><h2>Without it (our own lines)</h2><div class=big>{f(b['types'])}%</div><div>line types right</div><div class=big>{f(b['blocks_exact'])}%</div><div>blocks exact</div></div></div>")
    T.append(f"<p>Lenient (accepting the labellers' flagged judgement calls): line types {f(a['types_lenient'])}% with the JSON, {f(b['types_lenient'])}% without. "
             f"Blocks exact without the {a['pages'] - a['pages_noguess']} pages whose paragraph breaks the labellers had to guess: {f(a['blocks_exact_noguess'])}% with, {f(b['blocks_exact_noguess'])}% without.</p>")
    T.append(f"<p class=muted>{a['pages']} pages ({a['lines']} lines) from {len(M['json']['docs'])} documents, first 8 pages of each; the reference is one set of labels by Claude agents looking at each page, "
             "and Azure's lines are the ruler for both modes. Years: catalogue year for journals in a training set; for the 16 journals in no training set, the latest year printed on the first two pages (a lower bound, marked &ge;).  Caution: the labels were made by Claude agents, and the parser's structure model was trained partly on Claude labels, which may flatter it.  Text difference is agreement with Azure, not accuracy (with the JSON our text <i>is</i> Azure's).</p>")
    T.append("<h2>Every measure</h2><div class=wrap><table><tr><th>measure</th><th>with JSON</th><th>without</th><th></th></tr>" + "".join(
        f"<tr><td>{n}</td><td class=n>{f(a[k], d)}</td><td class=n>{f(b[k], d)}</td><td class=muted>{w} is better</td></tr>" for n, k, d, w in rows) + "</table></div>")
    T.append("<h2>By kind of page</h2><div class=wrap><table><tr><th>kind</th><th>pages</th><th>types (JSON)</th><th>types (no JSON)</th><th>blocks exact (JSON)</th><th>blocks exact (no JSON)</th><th>lost (no JSON)</th></tr>" + "".join(
        f"<tr><td>{H.escape(k)}</td><td class=n>{q['pages']}</td><td class=n>{f(q['types'])}</td><td class=n>{f(M['plain']['kinds'][k]['types'])}</td><td class=n>{f(q['blocks_exact'])}</td>"
        f"<td class=n>{f(M['plain']['kinds'][k]['blocks_exact'])}</td><td class=n>{f(M['plain']['kinds'][k]['lost'])}</td></tr>" for k, q in sorted(M["json"]["kinds"].items(), key=lambda kv: -kv[1]["pages"])) + "</table></div>")
    diff = lambda d: abs(M["json"]["docs"][d]["types"] - M["plain"]["docs"][d]["types"]) + abs(M["json"]["docs"][d]["blocks_exact"] - M["plain"]["docs"][d]["blocks_exact"]) / 2
    ds = [c for c in ch if c["id"] in M["json"]["docs"]]
    top = sorted(ds, key=lambda c: -diff(c["id"]))[:10]
    T.append("<h2>The ten documents where the two modes differ most</h2><ol>" + "".join(
        f"<li><b>{c['id']}</b> types {f(M['json']['docs'][c['id']]['types'])} vs {f(M['plain']['docs'][c['id']]['types'])}, blocks {f(M['json']['docs'][c['id']]['blocks_exact'])} vs {f(M['plain']['docs'][c['id']]['blocks_exact'])}, "
        f"lost (no JSON) {f(M['plain']['docs'][c['id']]['lost'])}%" + (f"<br><span class=muted>{H.escape(notes[c['id']])}</span>" if c["id"] in notes else "") + "</li>" for c in top) + "</ol>")
    T.append("<h2>Per document</h2><div class=wrap><table><tr><th>document</th><th>journal</th><th>year</th><th>pages parsed</th><th>scored</th><th>types JSON</th><th>types no JSON</th><th>lenient JSON / no</th><th>blocks JSON</th><th>blocks no JSON</th>"
             "<th>lost no JSON</th><th>order across JSON / no</th><th>s/page JSON / no</th><th>viewers</th></tr>")
    for c in ds:
        d = c["id"]; x, y = M["json"]["docs"][d], M["plain"]["docs"][d]
        rj, rp = runs.get(f"{d}/json", {}), runs.get(f"{d}/plain", {})
        v = " ".join(f'<a href="{d}/{m}/view.html">{lab}</a>' if (OUT / d / m / "view.html").exists() else f"{lab}: failed" for m, lab in (("json", "with JSON"), ("plain", "without")))
        T.append(f"<tr><td>{d}</td><td dir=rtl>{H.escape(c.get('journal_title') or c['journal'])}{'' if c['journal_in_training'] else ' <span class=tag>no training</span>'}</td><td class=n>{'' if c['journal_in_training'] else '&ge;'}{c['year']}</td>"
                 f"<td class=n>{c['parse_first']}-{c['parse_last']} of {c['pages']}</td><td class=n>{x['pages']}</td><td class=n>{f(x['types'])}</td><td class=n>{f(y['types'])}</td><td class=n>{f(x['types_lenient'])} / {f(y['types_lenient'])}</td>"
                 f"<td class=n>{f(x['blocks_exact'])}</td><td class=n>{f(y['blocks_exact'])}</td><td class=n>{f(y['lost'])}</td><td class=n>{f(x['order_across'])} / {f(y['order_across'])}</td>"
                 f"<td class=n>{rj.get('sec_page') or '—'} / {rp.get('sec_page') or '—'}</td><td>{v}</td></tr>")
    T.append("</table></div>")
    fails = {k: v for k, v in runs.items() if v.get("state") != "done"}
    if fails:
        T.append("<h2>Failures</h2><ul>" + "".join(f"<li>{k}: {H.escape(str(v.get('error') or v.get('state')))}</li>" for k, v in fails.items()) + "</ul>")
    css = """:root{--bg:#fbfaf7;--fg:#1d1d1b;--mut:#6b6a65;--line:#dedbd3;--acc:#1f5f8b;--tile:#fff}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe6;--mut:#a09e97;--line:#3a3935;--acc:#7fb6dc;--tile:#1f1f1d}}
html,body{overflow-x:hidden}body{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1150px;padding:16px}
h1{font-size:24px}h2{font-size:18px;margin-top:28px}.muted{color:var(--mut)}table{border-collapse:collapse;font-size:13px}
td,th{border-bottom:1px solid var(--line);padding:4px 8px;text-align:left;vertical-align:top}.n{text-align:right;font-variant-numeric:tabular-nums}
.tiles{display:flex;gap:16px;flex-wrap:wrap}.tile{background:var(--tile);border:1px solid var(--line);border-radius:8px;padding:12px 20px;flex:1;min-width:240px}
.big{font-size:34px;font-weight:600;color:var(--acc);font-variant-numeric:tabular-nums}.wrap{overflow-x:auto}a{color:var(--acc)}
.tag{font-size:11px;border:1px solid var(--acc);border-radius:4px;padding:0 4px;color:var(--acc)}"""
    page = (f"<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>Recent documents: two scores</title>"
            f"<style>{css}</style></head><body><h1>The GPU parser on 30 recent documents, with and without Azure's JSON</h1>" + "".join(T) + "</body></html>")
    (OUT / "report.html").write_text(page, encoding="utf-8")
    print(OUT / "report.html")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["choose", "choose_unseen", "fetchpdf", "pages", "parse", "score", "report"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    globals()[a.cmd]()
