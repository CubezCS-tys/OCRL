#!/bin/bash
# On the rented machine, after box_setup.sh: for each model, serve it with vLLM, run the four tasks in the agreed order,
# then the loop-guard re-reads, then stop the server. MODELS="4B 0.8B" (default) or one of them; TASKS likewise.
set -u
cd /work/nuqta
MODELS=${MODELS:-"4B 0.8B"}
TASKS=${TASKS:-"pdfs misraj_kitab misraj_dococr tables"}
CONC=${CONC:-32}
for M in $MODELS; do
  NAME=nuqta_$(echo $M | tr 'B.' 'bp')   # nuqta_4b / nuqta_0p8b
  venv/bin/vllm serve models/Nuqta-Arabic-OCR-$M --served-model-name nuqta --max-model-len 16384 \
      --limit-mm-per-prompt '{"image": 1}' --gpu-memory-utilization 0.90 --port 8000 > logs_vllm_$NAME.log 2>&1 &
  VP=$!
  for i in $(seq 120); do curl -s localhost:8000/v1/models > /dev/null && break; sleep 5; done
  curl -s localhost:8000/v1/models | head -c 300; echo
  # the 10 fresh Mandumah pages, as-written prompt; also warms vLLM up (Triton compiles on the first requests)
  venv/bin/python run_nuqta.py --task fresh --mode as-written --name $NAME --concurrency $CONC
  for T in $TASKS; do
    venv/bin/python run_nuqta.py --task $T --name $NAME --concurrency $CONC
  done
  for T in $TASKS; do
    venv/bin/python run_nuqta.py --task $T --name $NAME --concurrency $CONC --fallback
  done
  kill $VP; wait $VP 2>/dev/null; sleep 5
done
echo ALL DONE
