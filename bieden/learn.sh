#!/bin/bash
# learn.sh : collects the encrypted results of earlier runs (learn.json: runs) and learns from them (nets: name -> options of study.py), four at a time.
# keep = 1: the material itself goes to the private repository too (small sets only). Nets and reports are stored there under proef/l<run>
set -euo pipefail
export PATH=$HOME/venv/bin:$PATH; J=$PWD/bieden/learn.json; BR=claude/project-thread-sq2q9b; get() { python -c "import json; j=json.load(open('$J')); print($1)"; }
git clone -q --filter=blob:none --no-checkout "https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git" ~/data; cd ~/data; mkdir -p ~/v ~/uit; git archive "$(get "j['ref']")" robot proef | tar x -C ~/v; git show origin/$BR:proef/key.txt > ~/key
for r in $(get "' '.join(map(str, j['runs']))"); do
  mkdir -p ~/m/$r ~/a/$r; gh run download $r -R $GITHUB_REPOSITORY -D ~/a/$r; for f in $(find ~/a/$r -name '*.enc'); do openssl enc -d -aes-256-cbc -pbkdf2 -pass file:$HOME/key -in $f | tar x -C ~/m/$r; done; echo "$r: $(ls ~/m/$r | wc -l) files"
done
F="$HOME/m/*/*.pt.xz $HOME/m/*/*.pt $(get "' '.join(j.get('more', []))")"; cd ~/v
if ls ~/m/*/*.real >/dev/null 2>&1; then python -W ignore robot/realscore.py ~/m/*/*.real | tee ~/uit/score.txt; fi
get "'\n'.join(f'{k} {v}' for k, v in j.get('nets', {}).items())" > ~/nets; while read n o; do [ -n "$n" ] || continue; (OMP_NUM_THREADS=1 python -W ignore robot/study.py ~/uit/$n.pt "$o,thr=1" $F > ~/uit/$n.txt 2>&1 || true) & while [ $(jobs -r | wc -l) -ge "$(get "j.get('at_once', 4)")" ]; do sleep 3; done; done < ~/nets; wait
tail -qn 1 ~/uit/*.txt | cut -c1-330 || true
cd ~/data; git checkout -q $BR; O=proef/l$GITHUB_RUN_NUMBER; mkdir -p $O; cp $J ~/uit/* $O/ 2>/dev/null || true; for r in ~/m/*; do mkdir -p $O/$(basename $r); cp $r/*.log $r/*.txt $r/*.real $O/$(basename $r)/ 2>/dev/null || true; [ "$(get "j.get('keep', 0)")" = 0 ] || cp $r/*.pt* $O/$(basename $r)/; done
git config user.name bot; git config user.email bot@users.noreply.github.com; git add $O; git commit -qm "learned $GITHUB_RUN_NUMBER"; for i in 1 2 3 4 5; do git pull -q --rebase origin $BR && git push -q origin $BR && exit 0; sleep 5; done; exit 1
