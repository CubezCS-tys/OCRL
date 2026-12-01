#!/bin/bash
# Score every Nuqta results file under out/nuqta/runs with OUR scorer (scripts/kitab/score.py), one at a time
# (laptop: 15 GB, light). Output: out/nuqta/scores/<task>__<model>.json. Skips files already scored.
cd /home/yassine/OCRL
PY=/home/yassine/data/kitab/venv/bin/python
mkdir -p out/nuqta/scores
for task in ${TASKS:-pdfs misraj_kitab misraj_dococr tables}; do
  for f in out/nuqta/runs/$task/results/nuqta_*.json; do
    [ -e "$f" ] || continue
    m=$(basename $f .json); [ $task = tables ] && { case $m in *_csv) continue;; esac; m=${m%_html}; }
    o=out/nuqta/scores/${task}__$m.json
    [ -s $o ] && continue
    echo "== $task $m"
    nice $PY -I scripts/kitab/score.py --task $task --model $m --results out/nuqta/runs/$task/results --jobs ${JOBS:-2} > $o.tmp && mv $o.tmp $o && cat $o
  done
done
