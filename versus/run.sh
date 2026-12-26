#!/bin/bash
# run.sh play PART | count: a match of the bidding robot against itself. What is played stands in the private repository (versus/match.json); so do rules, nets and results.
# Auctions leave the machine encrypted only, the log shows numbers.
set -euo pipefail
export OMP_NUM_THREADS=1 PATH=$HOME/venv/bin:$PATH; R=$PWD; BR=$GITHUB_REF_NAME
git clone -q --filter=blob:none --single-branch -b "$BR" "https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git" ~/data; cd ~/data
get() { python -c "import json; print(json.load(open('versus/match.json'))['$1'])"; }
A=$(get from); B=$(get to); mkdir -p ~/uit; K=$((PARTS*4))
if [ "$1" = play ]; then
  for w in 0 1 2 3; do k=$(($2*4+w)); python -W ignore robot/versus.py play $((A+(B-A)*k/K)) $((A+(B-A)*(k+1)/K)) ~/uit/$(printf %03d $k).pt "$(get one)" "$(get two)" "$(get call)" > ~/uit/$k.log 2>&1 & done; wait
  for f in ~/uit/*.log; do tail -n 1 $f | grep -oE '^[0-9]+ [0-9]+ [0-9]+ s, failed [0-9]+$' || { echo "part failed"; grep -hoE '^[A-Za-z]+Error' $f || true; }; done
  cd ~/uit; tar cz *.pt *.log | openssl enc -aes-256-cbc -pbkdf2 -pass env:DATA_TOKEN -out $R/part$2.enc
else
  cd ~/uit; for f in $R/part*.enc; do openssl enc -d -aes-256-cbc -pbkdf2 -pass env:DATA_TOKEN -in $f | tar xz; done
  cd ~/data; O=versus/$(get name); mkdir -p $O; python -W ignore robot/versus.py report "$HOME/uit/*.pt" > $O/report.txt; cp versus/match.json $O/; (cd ~/uit; grep -hE 'Error|skipped' *.log | sort | uniq -c > ~/data/$O/errors.txt || true; tar cJf ~/data/$O/boards.tar.xz *.pt); ls ~/uit/*.pt | wc -l
  git config user.name bot; git config user.email bot@users.noreply.github.com; git add versus; git commit -qm "match $GITHUB_RUN_NUMBER"
  for i in 1 2 3; do git pull -q --rebase origin "$BR" && git push -q origin "$BR" && break; sleep 5; done
fi
