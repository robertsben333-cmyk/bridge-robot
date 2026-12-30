#!/bin/bash
# again.sh: bids stored places of the private repository again (again.json: commit, machines in all, folder). Results go to the private branch; the public log shows numbers only
set -euo pipefail
export OMP_NUM_THREADS=1 PATH=$HOME/venv/bin:$PATH; J=$PWD/bieden/again.json; get() { python3 -c "import json; print(json.load(open('$J'))['$1'])"; }
C=$(get commit); O=$(get out); N=$(get parts); B=claude/project-thread-ieth67; U="https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git"
git init -q ~/d; cd ~/d; git remote add origin "$U"; git fetch -q --depth 1 --filter=blob:none origin "$C"; mkdir ~/v ~/out; git archive FETCH_HEAD robot main pull models.json posttrain/m8 nets/51510287151 systems skeleton | tar x -C ~/v
cp ~/v/pull/runs.txt ~/runs; cd ~/v; bad=0      # runs.txt (private): "name list SWITCH=value kind part parts", one process each; machine PART of the N takes every N-th
one() { read -r name list split kind p n <<< "$1"; f=$name.$kind.$p; env "$split" python -W ignore pull/replay.py "$HOME/v/pull/$list.json" ~/out/$f.json "$kind" $p $n > ~/out/$f.log 2>&1 || { echo "a run failed: $name"; grep -hoE "^[A-Za-z]+Error" ~/out/$f.log || true; }; }
export -f one; awk "NR % $N == $PART" ~/runs | xargs -P 4 -d '\n' -I{} bash -c 'one "$1"' _ {} || bad=1
tail -q -n 1 ~/out/*.log | grep -oE '[0-9]+ tables [0-9]+ s, start as stored [0-9]+' || true
cd ~/d; git config user.name robot; git config user.email robot@users.noreply.github.com
for i in $(seq 12); do
  git fetch -q --depth 1 --filter=blob:none origin $B; git sparse-checkout set --no-cone "/$O/"; git checkout -q -B res FETCH_HEAD; mkdir -p "$O"; cp ~/out/*.json "$O/"; git add --sparse "$O"; git commit -q -m "places bid again, part $PART"; git push -q origin res:$B 2>/dev/null && { echo stored; exit $bad; }; sleep $((RANDOM % 20 + 5)); done
echo "not stored"; exit 1
