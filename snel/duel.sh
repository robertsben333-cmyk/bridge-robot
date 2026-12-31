#!/bin/bash
# duel.sh PART: four processes of a match between the full robot and the fast bidder. The public log shows numbers only; results go to the private repository
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PATH=$HOME/venv/bin:$PATH; J=$PWD/snel/duel.json; U="https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git"; BR=claude/project-thread-x82wwr
get() { python3 -c "import json; print(json.load(open('$J'))['$1'])"; }
opt() { python3 -c "import json; print(json.load(open('$J')).get('$1', '$2'))"; }
mkdir -p ~/v ~/s ~/out; git init -q ~/d; cd ~/d; git remote add origin "$U"; git config remote.origin.promisor true; git config remote.origin.partialclonefilter blob:none
git fetch -q --depth 1 --filter=blob:none origin "$(get code)"; git archive FETCH_HEAD student | tar x -C ~/s
git fetch -q --depth 1 --filter=blob:none origin "$(get robot)"; git archive FETCH_HEAD robot nets posttrain/m8 models.json systems | tar x -C ~/v
S=$HOME/s/student; export ROBOT=$HOME/v/robot HELPAT=$(get help) SECOND=$S/second.txt THIRD=$S/third.txt FOURTH=$S/$(opt fourth fourth.txt) FOURM=$(opt fourm .15) ASK3=$S/$(opt ask ask4.txt) ONLYHELP=$(python3 -c "import json; print(json.load(open('$J')).get('only',''))"); cd ~/s/student; F=0
for k in 0 1 2 3; do python -W ignore versus3.py $(($(get seed) + 4 * $1 + k)) $(get boards) ~/out/p$1.$k.json $(get designs) > ~/out/p$1.$k.log 2>&1 & done; wait
for k in 0 1 2 3; do tail -n 3 ~/out/p$1.$k.log | grep -E '^(design|help)' || { F=1; grep -hoE '^[A-Za-z]+Error' ~/out/p$1.$k.log || true; }; done
D=student/uit/$(get job); cd ~/d
for i in 1 2 3 4 5 6 7 8; do
  git fetch -q --depth 1 --filter=blob:none origin $BR; git read-tree FETCH_HEAD; for f in ~/out/*.json; do git update-index --add --cacheinfo "100644,$(git hash-object -w "$f"),$D/$(basename "$f")"; done
  C=$(git -c user.name=robot -c user.email=robot@users.noreply.github.com commit-tree "$(git write-tree)" -p FETCH_HEAD -m "Match of the fast bidder, part $1"); git push -q origin "$C:refs/heads/$BR" 2>/dev/null && { echo stored; exit $F; }; sleep $((RANDOM % 20 + 3))
done; echo "not stored"; exit 1
