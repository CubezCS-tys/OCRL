#!/bin/bash
# On the rented machine: own venv with vLLM (the version Nuqta's numbers were made with), the nuqta-ocr repo (for its
# text/preprocess helpers and its scorer), both models, and the benchmark data. Run from /work/nuqta.
set -u
cd /work/nuqta
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
pip install -q uv 2>&1 | tail -1
[ -d venv ] || uv venv -q -p 3.12 venv
uv pip install -q -p venv/bin/python "vllm==0.19.1" pyarrow pypdfium2 pillow huggingface_hub hf_transfer 2>&1 | tail -3
# a separate small venv for Nuqta's own scorer (third-party code: runs here only)
[ -d svenv ] || uv venv -q -p 3.12 svenv
uv pip install -q -p svenv/bin/python levenshtein "sacrebleu==2.6.0" apted distance lxml beautifulsoup4 2>&1 | tail -1
[ -d repo ] || git clone -q https://github.com/SalahAlHaismawi/nuqta-ocr.git repo
(cd repo && git checkout -q 7993ea46e6c849e1c52a4ba36a7db35818c65d18 && git log -1 --format='nuqta-ocr repo at %H')
export HF_HUB_ENABLE_HF_TRANSFER=1
for m in Nuqta-Arabic-OCR-4B Nuqta-Arabic-OCR-0.8B; do
  venv/bin/hf download SalahALHaismawi/$m --local-dir models/$m --exclude "examples/*" "*.png" 2>&1 | tail -1
done
du -sh models/*
DEST=/work/kitab SETS="tables" bash /work/nuqta/download.sh
venv/bin/python -c "import vllm, transformers; print('vllm', vllm.__version__, 'transformers', transformers.__version__)"
