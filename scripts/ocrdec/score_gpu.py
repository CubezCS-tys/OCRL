"""Score every question in items.jsonl with davanstrien/ocr-decision-0.8b (plain transformers, card's prompt format).
usage: python score_gpu.py ITEMS IMGDIR OUT"""
import json, sys, time, torch
from collections import defaultdict
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
items, imgdir, outp = sys.argv[1:4]
MID = "davanstrien/ocr-decision-0.8b"
proc = AutoProcessor.from_pretrained(MID)
model = AutoModelForImageTextToText.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda").eval()
L = "ABCDEFGHIJ"
ids = [proc.tokenizer.encode(c, add_special_tokens=False)[0] for c in L]
SYS = ("Apply the question to the state. Choose exactly one of the listed options. "
       "Respond with only its uppercase letter, with no explanation or reasoning.")
def prompt(it):
    tail = (f'",\n  "ocr_transcription": {json.dumps(it["text"][:8000], ensure_ascii=False)}\n}}\n</state>' if it["text"] is not None else '"\n}\n</state>')
    if it["opts"] is None:
        opts = ["yes: the statement is true / the answer is yes", "no: the statement is false / the answer is no"]
    else:
        opts = [f"{n}: {d}" for n, d in it["opts"]]
    letters = L[:len(opts)]
    body = (f"{tail}\n\nQuestion: {it['ins']}\n\nOptions:\n" + "\n".join(f"{a}. {o}" for a, o in zip(letters, opts))
            + f"\n\nAnswer with one letter: {', '.join(letters)}.")
    msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": [{"type": "text", "text": '<state>\n{\n  "page": "'}, {"type": "image"}, {"type": "text", "text": body}]}]
    return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False), len(opts)
its = [json.loads(l) for l in open(items)]
import os
done = set()
if os.path.exists(outp):
    for l in open(outp):
        try: r = json.loads(l); done.add((r["set"], r["id"], r["q"]))
        except Exception: pass
out = open(outp, "a"); cache = {}
t_all = time.time(); n = 0
for it in its:
    k = it["id"]
    if (it["set"], k, it["q"]) in done: continue
    if k not in cache:
        cache.clear(); im = Image.open(f"{imgdir}/{k}.jpg").convert("RGB"); im.thumbnail((1024, 1024)); cache[k] = im
    p, no = prompt(it)
    torch.cuda.synchronize(); t0 = time.time()
    inp = proc(text=[p], images=[cache[k]], return_tensors="pt").to("cuda")
    with torch.inference_mode():
        lg = model(**inp, logits_to_keep=1).logits[0, -1, ids[:no]].float()
    T = 2.5 if it["opts"] is None else 1.0
    pr = torch.softmax(lg / T, -1).tolist()
    torch.cuda.synchronize(); dt = time.time() - t0
    rec = {k2: it[k2] for k2 in ("set", "id", "q", "meta")}
    rec.update(probs=[round(x, 4) for x in pr], ms=round(dt * 1000, 1), ntok=int(inp["input_ids"].shape[1]))
    if it["opts"] is None: rec["yes"] = rec["probs"][0]
    else: rec["names"] = [o[0] for o in it["opts"]]
    out.write(json.dumps(rec, ensure_ascii=False) + "\n"); n += 1
    if n % 200 == 0: out.flush(); print(n, round(time.time() - t_all, 1), "s", flush=True)
print("done", n, round(time.time() - t_all, 1), "s", torch.cuda.max_memory_allocated() / 1e9, "GB")
