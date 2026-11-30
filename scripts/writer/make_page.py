"""Build out/writer/index.html from the saved snapshots: plain HTML/CSS, images inlined."""
import base64, json, sys
from pathlib import Path
import cv2, numpy as np, torch

torch.set_num_threads(4)
sys.path.insert(0, str(Path(__file__).parent))
from model import Writer, ZDIM  # noqa: E402

OUT = Path("/home/yassine/OCRL/out/writer")
tw = json.loads((OUT / "test_words.json").read_text())
log = json.loads((OUT / "train_log.json").read_text())
d = np.load(OUT / "words.npz"); texts = d["texts"]; imgs = d["images"]
SNAPS = [(f, lab) for f, lab in [("snap_01min.pt", "1 min"), ("snap_05min.pt", "5 min"), ("snap_15min.pt", "15 min"),
                                 ("snap_30min.pt", "30 min"), ("snap_final.pt", f"end ({int(log['minutes'])} min)")] if (OUT / f).exists()]
TEMP = 0.7


def png(ink):  # ink in 0..1, 32x128 -> dark ink on white paper, shown 2x
    a = (255 - np.clip(ink, 0, 1) * 255).astype(np.uint8)
    ok, b = cv2.imencode(".png", a)
    return f'<img src="data:image/png;base64,{base64.b64encode(b).decode()}" alt="">'


def load(f):
    n = Writer(); n.load_state_dict(torch.load(OUT / f)); n.eval(); return n


def real(w):
    i = np.where(texts == w)[0]
    if len(i):  # prefer an example whose first letter is not cut by Azure's tight box (least ink on the right edge)
        i = sorted(i, key=lambda k: imgs[k][:, -2:].mean())
    return png(imgs[i[0]] / 255.0) if len(i) else '<span class="none">none in the scans</span>'


g = torch.Generator().manual_seed(7)
words = [(w, "held out") for w in tw["held_out"]] + [(w, "common") for w in tw["common"]]
zfix = torch.randn(len(words), ZDIM, generator=g) * TEMP
nets = [(load(f), lab) for f, lab in SNAPS]
final = nets[-1][0]

rows = []
for i, (w, kind) in enumerate(words):
    cells = "".join(f"<td>{png(n.write([w], zfix[i:i+1])[0, 0].numpy())}</td>" for n, _ in nets)
    rows.append(f'<tr><th><span class="w">{w}</span><span class="k {kind.split()[0]}">{kind}</span></th><td class="real">{real(w)}</td>{cells}</tr>')
grid = (f'<table><tr><th>word</th><th>real, from a scan</th>' + "".join(f"<th>{lab}</th>" for _, lab in nets) + "</tr>" + "".join(rows) + "</table>")

zs = torch.randn(8, ZDIM, generator=g) * TEMP
styles = "".join(f'<div class="srow"><span class="w">{w}</span>' + "".join(png(x[0].numpy()) for x in final.write([w] * 8, zs)) + "</div>"
                 for w in tw["styles"])
z3 = torch.randn(4, ZDIM, generator=g) * TEMP
novel = "".join(f'<div class="srow"><span class="w">{w}</span>' + "".join(png(x[0].numpy()) for x in final.write([w] * 4, z3)) + "</div>"
                for w in tw["novel"])

html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tiny Arabic Writer</title><style>
:root{{--bg:#f6f4ef;--fg:#1d1c1a;--mute:#6b675f;--card:#fff;--line:#ddd8cc;--acc:#8a4b14}}
@media (prefers-color-scheme:dark){{:root{{--bg:#17171a;--fg:#ecebe6;--mute:#a19d94;--card:#232327;--line:#3a3a40;--acc:#e0a060}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:16px/1.5 system-ui,sans-serif}}
main{{max-width:1150px;margin:0 auto;padding:24px 16px 60px}}
h1{{margin:0 0 4px}} h2{{margin:40px 0 8px;border-bottom:1px solid var(--line);padding-bottom:4px}}
p.cap{{color:var(--mute);max-width:760px;margin:10px 0}}
.scroll{{overflow-x:auto}} table{{border-collapse:collapse;background:var(--card)}}
td,th{{border:1px solid var(--line);padding:4px 6px;text-align:center;font-weight:500;font-size:13px}}
img{{width:152px;height:38px;image-rendering:auto;background:#fff;border-radius:3px;display:block}}
td.real img{{outline:2px solid var(--acc)}}
.w{{font-size:22px;display:block;direction:rtl;font-family:'Noto Naskh Arabic','Amiri',serif}}
.k{{font-size:11px;color:var(--mute)}} .k.held{{color:var(--acc)}}
.none{{font-size:12px;color:var(--mute)}}
.srow{{display:grid;grid-template-columns:110px repeat(4,152px);gap:6px;align-items:center;margin:6px 0;background:var(--card);padding:6px;border:1px solid var(--line)}}
.srow .w{{text-align:center;grid-row:span 2}}
@media (max-width:760px){{.srow{{grid-template-columns:repeat(2,152px)}} .srow .w{{grid-column:1/-1;grid-row:auto}}}}
</style></head><body><main>
<h1>A tiny network learning to write Arabic</h1>
<p class="cap">A network of {sum(p.numel() for p in final.parameters()):,} weights, trained for {int(log['minutes'])} minutes on this laptop's processor
({log['steps']:,} small steps of 64 words; the laptop went to sleep at minute 26 and training was resumed from there) on {log['images']:,} word images cut from the journal scans where Azure was more than 95% sure of the word.
It is given only the letters of a word and a random "style" number, and has to draw the word.</p>

<h2>1. Watching it learn</h2>
<div class="scroll">{grid}</div>
<p class="cap">Each row is one word, each column the same network at a later moment in training, always with the same style number, so
the only thing changing is what the network has learned. The outlined image is a real example cut from a scan. Words marked
<b>held out</b> were removed from training entirely: the network never saw a picture of them, only of other words using the same letters.
Words marked <b>common</b> it saw many times.</p>

<h2>2. One word, many styles</h2>
{styles}
<p class="cap">The same letters, with eight different random style numbers. The style number is how the network was taught to store
whatever the letters do not decide: thickness, darkness, width, the typeface of the journal.</p>

<h2>3. Words that do not exist</h2>
{novel}
<p class="cap">Made-up letter strings that occur nowhere in the scans. If the network has learned letters and how they join, rather than
memorising whole words, it can still write these.</p>
</main></body></html>"""
(OUT / "index.html").write_text(html, encoding="utf-8")
print("wrote", OUT / "index.html")
