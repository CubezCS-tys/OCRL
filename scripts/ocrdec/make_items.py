"""Turn sets.json + textlayer.json into one question list for the GPU scorer. -> out/ocrdec/items.jsonl"""
import json
from pathlib import Path
O = Path("/home/yassine/OCRL/out/ocrdec")
s = json.load(open(O / "sets.json")); tl = json.load(open(O / "textlayer.json"))
YN = None
ORIENT = [("upright", "text reads normally, top of the page at the top"), ("rotated_90_clockwise", "the page is turned a quarter turn clockwise"),
          ("upside_down", "the page is turned 180 degrees"), ("rotated_90_counterclockwise", "the page is turned a quarter turn counterclockwise")]
SCRIPT = [("latin", "Latin alphabet"), ("arabic", "Arabic script"), ("cyrillic", "Cyrillic"), ("cjk", "Chinese, Japanese or Korean"),
          ("greek", "Greek"), ("hebrew", "Hebrew"), ("other", "another script")]
DOCTYPE = [("book", "a page from a printed book"), ("journal_article", "a page of a journal or academic article"), ("newspaper", "a newspaper or magazine page"),
           ("letter", "a letter or correspondence"), ("form", "a form or administrative document"), ("thesis", "a thesis or dissertation page"),
           ("other", "something else")]
LAYER = [("usable", "the text layer matches the page"), ("missing", "the text layer is empty or nearly empty"),
         ("garbled", "the text layer is broken: wrong characters, mojibake or wrong encoding"), ("partial", "only part of the page text is present")]
Q = {
 "has_text": ("Is there printed text on this page?", YN, False),
 "is_blank": ("Is this page blank, with no text or content?", YN, False),
 "rotated": ("Is this page rotated, so that its text is sideways or upside down?", YN, False),
 "orientation": ("What is the orientation of this page?", ORIENT, False),
 "is_arabic": ("Is the main text on this page written in Arabic script?", YN, False),
 "script": ("Which writing script is the main text of this page in?", SCRIPT, False),
 "doctype": ("What type of document is this page from?", DOCTYPE, False),
 "extra": ("Does this transcription contain text that is not printed on the page?", YN, True),
 "omission": ("Is a block of printed text on this page missing from the transcription?", YN, True),
 "loop": ("Is this transcription stuck in a loop, repeating a pattern again and again instead of reading new text?", YN, True),
 "garbled": ("Is this transcription garbled, with wrong or broken characters (mojibake) instead of the text printed on the page?", YN, True),
 "layer": ("Is this embedded PDF text layer usable for this page?", LAYER, True),
}
out = open(O / "items.jsonl", "w")
def put(st, i, qs, text=None, meta=None):
    for q in qs:
        ins, opts, nt = Q[q]
        out.write(json.dumps({"set": st, "id": i, "q": q, "ins": ins, "opts": opts, "text": text if nt else None, "meta": meta or {}}, ensure_ascii=False) + "\n")
allimg = set()
for r in s["rotation"]: put("rotation", r["id"], ["rotated", "orientation"], meta=r); allimg.add(r["id"])
for r in s["blank"]: put("blank", r["id"], ["has_text", "is_blank"], meta={k: v for k, v in r.items() if k != "text"}); allimg.add(r["id"])
for r in s["verify"]:
    for v, t in r["variants"].items(): put("verify:" + v, r["id"], ["extra", "omission", "loop"], text=t, meta={"variant": v, "other": r["other"]})
    allimg.add(r["id"])
for r in tl:
    put("layer", r["id"], ["garbled", "omission", "extra", "loop", "layer"], text=r["text"], meta={k: r[k] for k in ("label", "born", "f1", "prec", "rec", "bad") if k in r} | {"synthetic": r.get("synthetic", 0)}); allimg.add(r["id"])
for r in s["script"]: allimg.add(r["id"])
for i in sorted(allimg): put("page", i, ["is_arabic", "script", "doctype", "has_text", "rotated"])
print(len(allimg), "pages")
