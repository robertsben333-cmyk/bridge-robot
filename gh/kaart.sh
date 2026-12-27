#!/bin/bash
# kaart.sh speel DEEL AANTAL | bewaar: een meting uit bench op bewaarde spellen (kaart.json: wat, from, to, branch). Spellen verlaten de machine alleen
# versleuteld; het verslag toont getallen. Zonder BEN: de spellen zijn al gespeeld.
set -euo pipefail
export OMP_NUM_THREADS=1 ATEN_CPU_CAPABILITY=avx2; R=$PWD; U="https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git"
get() { python3 -c "import json; print(json.load(open('$R/kaart.json'))['$1'])"; }
if [ "$1" = speel ]; then
  SDS=2b1084821b1e0d460d333316af88f4b66712676d; mkdir ~/sds; cd ~/sds; git init -q; git remote add origin "$U"; git sparse-checkout set --no-cone /rdd/data/ '/weights/*v10_3*' /weights/model_vkaart_v4.pt /weights/vkaart.json; git fetch -q --depth 1 --filter=blob:none origin $SDS; git checkout -q FETCH_HEAD
  cd "$R"; git clone -q --depth 1 "$U" prive; M=robot/motor; mkdir -p $M/rdd/data $M/weights ~/m; cp -r ~/sds/rdd/data/. $M/rdd/data/; cp ~/sds/weights/* $M/weights/; cp -r prive/overlay/. .; cp prive/models.json $M/weights/models.json; cp prive/spellen/gh/bod.jsonl prive/spellen/gh/n4.jsonl ~/m/
  cd robot; for w in 0 1 2 3; do LICHT=1 ~/venv/bin/python -W ignore -m bench.$(get wat) maak $(get from) $(get to) ~/m $(($3*4)) $(($2*4+w)) > ~/m/log$w 2>&1 & done; wait
  cat ~/m/log* | grep -hoE '^[A-Za-z]+Error' || true; ls -l ~/m/uit | awk '{print $5}'; tar cz -C ~/m uit | openssl enc -aes-256-cbc -pbkdf2 -pass env:DATA_TOKEN -out "$R/deel$2.enc"
else
  mkdir -p ~/m; for f in "$R"/deel*.enc; do openssl enc -d -aes-256-cbc -pbkdf2 -pass env:DATA_TOKEN -in $f | tar xz -C ~/m; done
  B=$(get branch); git clone -q --depth 1 -b "$B" "$U" prive; cd prive; mkdir -p kaartspel/$(get wat); cat ~/m/uit/w*.pkl | gzip > kaartspel/$(get wat)/$GITHUB_RUN_NUMBER.pkl.gz; ls -l kaartspel/$(get wat) | awk '{print $5}'
  git config user.name bot; git config user.email bot@users.noreply.github.com; git add kaartspel; git commit -qm "card play, count of IMPs, run $GITHUB_RUN_NUMBER"; for i in 1 2 3; do git pull -q --rebase origin "$B" && git push -q origin "$B" && break; sleep 5; done
fi
