"""Train the tiny writer on the CPU, saving snapshots at fixed minutes. Usage: train.py <total_minutes> [snap minutes...]"""
import json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F

torch.set_num_threads(4)
sys.path.insert(0, str(Path(__file__).parent))
from model import Writer, encode_text  # noqa: E402

OUT = Path("/home/yassine/OCRL/out/writer")
TOTAL = float(sys.argv[1]) if len(sys.argv) > 1 else 45
SNAPS = [float(x) for x in sys.argv[2:]] or [1, 5, 15, 30]
torch.manual_seed(0); np.random.seed(0)

d = np.load(OUT / "words.npz")
texts = d["texts"]
held = set(json.loads((OUT / "test_words.json").read_text())["held_out"])
keep = np.array([t not in held for t in texts])
X = torch.from_numpy(d["images"][keep]).unsqueeze(1)  # uint8, converted per batch
T = encode_text(list(texts[keep]))
print(f"training on {len(X)} images ({len(set(texts[keep]))} different words); held out {(~keep).sum()} images of {len(held)} words", flush=True)

net = Writer()
import os
OFFSET = 0.0
if os.environ.get("RESUME"):  # continue from a snapshot; OFFSET = minutes of training it already had
    net.load_state_dict(torch.load(OUT / os.environ["RESUME"])); OFFSET = float(os.environ["OFFSET"])
print("weights:", sum(p.numel() for p in net.parameters()), flush=True)
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
B, step, t0, snaps, log = 64, int(os.environ.get("STEP", 0)), time.time(), list(SNAPS), []
if os.environ.get("RESUME"): log = json.loads((OUT / "train_log.json").read_text())["log"]
while True:
    el = OFFSET + (time.time() - t0) / 60
    if snaps and el >= snaps[0]:
        torch.save(net.state_dict(), OUT / f"snap_{int(snaps.pop(0)):02d}min.pt")
    if el >= TOTAL:
        break
    idx = torch.randint(0, len(X), (B,))
    x, t = X[idx].float().div(255), T[idx]
    logits, mu, lv = net(x, t)
    rec = F.binary_cross_entropy_with_logits(logits, x, reduction="sum") / B
    kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp())).mean(0).clamp(min=0.25).sum()  # small free-bits floor per style dimension
    beta = min(1.0, step / 3000)
    loss = rec + beta * kl
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    step += 1
    if step % 200 == 0:
        log.append({"step": step, "min": round(el, 2), "rec": round(rec.item(), 1), "kl": round(kl.item(), 2)})
        print(log[-1], flush=True)
torch.save(net.state_dict(), OUT / "snap_final.pt")
(OUT / "train_log.json").write_text(json.dumps({"steps": step, "minutes": TOTAL, "images": len(X), "log": log}))
print("done", step, "steps")
