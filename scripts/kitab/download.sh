#!/usr/bin/env bash
# Fetch the KITAB-Bench pieces this parser is scored on, plus Misraj's corrected PDF-to-Markdown set and
# Misraj-DocOCR, into $DEST (default /home/yassine/data/kitab; never inside the git repo). Resumable (curl -C -).
# On a GPU machine, run it there (Hugging Face is faster than copying from the laptop):
#     DEST=/work/kitab bash scripts/kitab/download.sh
# Sizes: tables 29 MB, ourslines 95 MB, bcelayout 683 MB, printed OCR subsets ~50 MB, Misraj 68 + 537 MB.
# Licences: the KITAB repo is MIT; the KITAB Hugging Face sets state none (khatt says MIT) and are drawn from
# older datasets with their own terms -> evaluation only, never training, never redistributed. Misraj: Apache-2.0.
set -u
DEST=${DEST:-/home/yassine/data/kitab}
mkdir -p "$DEST/hf" "$DEST/misraj"
[ -d "$DEST/repo" ] || git clone --depth 1 https://github.com/mbzuai-oryx/KITAB-Bench.git "$DEST/repo"

get() {  # repo-id file out
  mkdir -p "$(dirname "$3")"
  curl -sL -C - --retry 5 -o "$3" "https://huggingface.co/datasets/$1/resolve/main/$2" || echo "FAILED $1 $2"
}
SETS=${SETS:-"tables ourslines bcelayout hindawi patsocr synthesizear historicalbooks arabicocr isippt"}
for d in $SETS; do
  for f in $(curl -s "https://huggingface.co/api/datasets/ahmedheakl/arocrbench_$d" | python3 -c "import json,sys; print(' '.join(s['rfilename'] for s in json.load(sys.stdin)['siblings'] if s['rfilename'].endswith(('.parquet','README.md'))))"); do
    get "ahmedheakl/arocrbench_$d" "$f" "$DEST/hf/$d/$f"
  done
done
for n in KITAB_pdf_to_markdown_reviewed Misraj-DocOCR; do
  for f in $(curl -s "https://huggingface.co/api/datasets/Misraj/$n" | python3 -c "import json,sys; print(' '.join(s['rfilename'] for s in json.load(sys.stdin)['siblings'] if s['rfilename'].endswith(('.parquet','README.md'))))"); do
    get "Misraj/$n" "$f" "$DEST/misraj/$n/$f"
  done
done
du -sh "$DEST"/hf/* "$DEST"/misraj/*
