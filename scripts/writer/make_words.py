"""Cut confident Arabic word images (2-7 letters) from Azure-OCR'd journal scans into out/writer/words.npz.

Each image: 32 px high, ink = bright (0..255), right-aligned in a 128 px wide canvas. Pages drawn by the crop box.
"""
import json, random, re, subprocess, sys, tempfile
from pathlib import Path
import cv2, numpy as np

DOCS = Path("/home/yassine/data/mandumah_s3")
OUT = Path("/home/yassine/OCRL/out/writer/words.npz")
H, W, DPI = 32, 128, 150
N_DOCS, MAX_PAGES = int(sys.argv[1]) if len(sys.argv) > 1 else 60, 12
LETTERS = "ءآأؤإئابةتثجحخدذرزسشصضطظعغفقكلمنهوىي"
OK = re.compile(f"^[{LETTERS}]{{2,7}}$")


def cut(page_img, poly, sx, sy):
    x0, y0, x1, y1 = min(poly[0::2]) * sx, min(poly[1::2]) * sy, max(poly[0::2]) * sx, max(poly[1::2]) * sy
    h = y1 - y0
    if h < 12:
        return None
    pad = 0.06 * h
    x0, x1 = int(max(0, x0 - pad)), int(min(page_img.shape[1], x1 + pad))
    y0, y1 = int(max(0, y0 - pad)), int(min(page_img.shape[0], y1 + pad))
    c = page_img[y0:y1, x0:x1]
    if c.size == 0:
        return None
    ink = 255.0 - c.astype(np.float32)
    lo, hi = np.percentile(ink, 50), np.percentile(ink, 99.5)
    if hi - lo < 60:
        return None
    ink = np.clip((ink - lo) / (hi - lo), 0, 1)
    w = int(round(c.shape[1] * H / c.shape[0]))
    if w < 8 or w > W:
        return None
    ink = cv2.resize(ink, (w, H), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((H, W), np.float32)
    canvas[:, W - w:] = ink  # right-aligned, as Arabic is written
    return (canvas * 255).astype(np.uint8)


def main():
    random.seed(0)
    docs = sorted(p.name for p in DOCS.iterdir() if (p / f"{p.name}.json").exists() and (p / f"{p.name}.pdf").exists())
    random.shuffle(docs)
    imgs, texts, srcs = [], [], []
    for di, doc in enumerate(docs[:N_DOCS]):
        az = json.loads((DOCS / doc / f"{doc}.json").read_text(encoding="utf-8")); az = az.get("analyzeResult", az)
        pages = az["pages"][:MAX_PAGES]
        with tempfile.TemporaryDirectory() as tmp:
            try:
                subprocess.run(["pdftoppm", "-cropbox", "-r", str(DPI), "-gray", "-png", "-f", "1", "-l", str(len(pages)),
                                str(DOCS / doc / f"{doc}.pdf"), f"{tmp}/p"], check=True, stderr=subprocess.DEVNULL, timeout=300)
            except Exception as e:
                print("skip", doc, e); continue
            files = sorted(Path(tmp).glob("p-*.png"), key=lambda f: int(f.stem.split("-")[-1]))
            for pg, f in zip(pages, files):
                if pg.get("unit") != "inch":
                    continue
                img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
                sx, sy = img.shape[1] / pg["width"], img.shape[0] / pg["height"]
                for wd in pg.get("words", []):
                    t = wd["content"]
                    if wd.get("confidence", 0) <= 0.95 or not OK.match(t):
                        continue
                    a = cut(img, wd["polygon"], sx, sy)
                    if a is not None:
                        imgs.append(a); texts.append(t); srcs.append(f"{doc}:{pg['pageNumber']}")
        print(f"{di+1} docs, {len(imgs)} words", flush=True)
    np.savez_compressed(OUT, images=np.stack(imgs), texts=np.array(texts), srcs=np.array(srcs))
    print("saved", OUT, len(imgs), "unique words", len(set(texts)))


if __name__ == "__main__":
    main()
