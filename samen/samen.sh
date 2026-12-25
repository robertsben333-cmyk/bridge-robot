#!/bin/bash
# samen.sh play PART | count: the whole robot (bidding and card play) against BEN, settings in samen.json.
# Rules, nets and auctions come from the private repository. Played boards leave the machine encrypted only; the log shows numbers.
set -euo pipefail
export OMP_NUM_THREADS=1 ATEN_CPU_CAPABILITY=avx2 BEN_HOME=$HOME/ben BR=$PWD/br; R=$PWD; PY=$HOME/venv/bin/python; U="https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git"
get() { python3 -c "import json; print(json.load(open('$R/samen/samen.json')).get('$1', ''))"; }
B=$(get branch); git clone -q --filter=blob:none --single-branch -b "$B" "$U" ~/data; REF=$(get ref); mkdir -p ~/code; git -C ~/data archive "${REF:-HEAD}" | tar x -C ~/code; S=~/code/tafel/samen.py
OLD=$(get old); if [ -n "$OLD" ]; then mkdir -p ~/oud; zcat ~/data/$OLD/boards.jsonl.gz > ~/oud/old.jsonl; export OUD=$HOME/oud NASPEEL=$(get replay); fi      # only tables with another auction (replay 1: or card) than in the stored match
if [ "$1" = play ]; then
  $PY -W ignore $S speel ~/data/$(get auctions) $(get from) $(get to) ~/uit 4 $(get variants) $2/20 2> ~/fout.txt || { echo failed; grep -hoE '^[A-Za-z]+Error' ~/fout.txt || true; }
  grep -hoE '^[A-Za-z]+Error' ~/uit/*.log | sort | uniq -c || true
  cd ~/uit; tar cz *.jsonl | openssl enc -aes-256-cbc -pbkdf2 -pass env:DATA_TOKEN -out $R/part$2.enc
else
  mkdir -p ~/uit; cd ~/uit; for f in $R/part*.enc; do openssl enc -d -aes-256-cbc -pbkdf2 -pass env:DATA_TOKEN -in $f | tar xz; done
  $PY -W ignore $S tel ~/uit 2>/dev/null | tee report.txt; [ "$1" = peek ] && exit 0; { echo '```'; cat report.txt; echo '```'; } >> $GITHUB_STEP_SUMMARY
  cd ~/data; mkdir -p samen/$GITHUB_RUN_NUMBER; cat ~/uit/*.jsonl | gzip > samen/$GITHUB_RUN_NUMBER/boards.jsonl.gz; cp ~/uit/report.txt $R/samen/samen.json samen/$GITHUB_RUN_NUMBER/; git config user.name bot; git config user.email bot@users.noreply.github.com
  git add samen; git commit -qm "whole-robot match $GITHUB_RUN_NUMBER"; for i in 1 2 3; do git pull -q --rebase origin "$B" && git push -q origin "$B" && break; sleep 5; done
fi
