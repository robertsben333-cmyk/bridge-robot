#!/bin/bash
# replay.sh: bids stored tables of the private repository again from one decision on (replay.json: commit, list, tasks per machine). Results go to the private branch; the public log shows numbers only
set -euo pipefail
export OMP_NUM_THREADS=1 PATH=$HOME/venv/bin:$PATH; J=$PWD/bieden/replay.json; get() { python3 -c "import json; print(json.load(open('$J'))['$1'])"; }
C=$(get commit); L=$(get list); O=$(get out); B=claude/project-thread-arc74d; U="https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git"
git init -q ~/d; cd ~/d; git remote add origin "$U"; git fetch -q --depth 1 --filter=blob:none origin "$C"; mkdir ~/v ~/out; git archive FETCH_HEAD robot main learn models.json posttrain/m8 nets/51510287151 systems skeleton | tar x -C ~/v
cd ~/v; export L; bad=0; TASKS=$(python3 -c "import json; print(json.load(open('learn/tasks.json'))[$PART])")
tr ';' '\n' <<< "$TASKS" | xargs -P 4 -L 1 bash -c 'python -W ignore learn/replay.py "$L" ~/out/$0.$1.json "$0" $1 $2 > ~/out/$0.$1.log 2>&1 || { echo "one task failed"; grep -hoE "^[A-Za-z]+Error" ~/out/$0.$1.log || true; exit 1; }' || bad=1
tail -q -n 1 ~/out/*.log | grep -E 'tables' | sed -E 's/^[^ ]+ /part /' || true
cd ~/d; git config user.name robot; git config user.email robot@users.noreply.github.com
for i in 1 2 3 4 5 6 7 8; do
  git fetch -q --depth 1 --filter=blob:none origin $B; git sparse-checkout set --no-cone "/$O/"; git checkout -q -B res FETCH_HEAD; mkdir -p "$O"; cp ~/out/*.json "$O/"; git add --sparse "$O"; git commit -q -m "replay results, part $PART"; git push -q origin res:$B 2>/dev/null && { echo stored; exit $bad; }; sleep $((RANDOM % 20 + 5)); done
echo "not stored"; exit 1
