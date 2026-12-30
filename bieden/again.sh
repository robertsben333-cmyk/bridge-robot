#!/bin/bash
# again.sh: bids stored places of the private repository again (again.json: commit, processes in all, runs). Results go to the private branch; the public log shows numbers only
set -euo pipefail
export OMP_NUM_THREADS=1 PATH=$HOME/venv/bin:$PATH; J=$PWD/bieden/again.json; get() { python3 -c "import json; print(json.load(open('$J'))['$1'])"; }
C=$(get commit); O=$(get out); N=$(get parts); B=claude/project-thread-ieth67; U="https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git"
python3 -c "import json; [print(x) for x in json.load(open('$J'))['runs']]" > ~/runs; export N
git init -q ~/d; cd ~/d; git remote add origin "$U"; git fetch -q --depth 1 --filter=blob:none origin "$C"; mkdir ~/v ~/out; git archive FETCH_HEAD robot main pull models.json posttrain/m8 nets/51510287151 systems skeleton | tar x -C ~/v
cd ~/v; bad=0
one() { p=$1; while read -r name list split kind; do SPLIT=$split python -W ignore pull/replay.py "$HOME/v/pull/$list.json" ~/out/$name.$kind.$p.json "$kind" $p $N > ~/out/$name.$kind.$p.log 2>&1 || { echo "a run failed: $name"; grep -hoE "^[A-Za-z]+Error" ~/out/$name.$kind.$p.log || true; }; done < ~/runs; }
export -f one; seq $((PART * 4)) $((PART * 4 + 3)) | xargs -P 4 -I{} bash -c 'one {}' || bad=1
tail -q -n 1 ~/out/*.log | grep -oE '[0-9]+ tables [0-9]+ s, start as stored [0-9]+' || true
cd ~/d; git config user.name robot; git config user.email robot@users.noreply.github.com
for i in $(seq 12); do
  git fetch -q --depth 1 --filter=blob:none origin $B; git sparse-checkout set --no-cone "/$O/"; git checkout -q -B res FETCH_HEAD; mkdir -p "$O"; cp ~/out/*.json "$O/"; git add --sparse "$O"; git commit -q -m "places bid again, part $PART"; git push -q origin res:$B 2>/dev/null && { echo stored; exit $bad; }; sleep $((RANDOM % 20 + 5)); done
echo "not stored"; exit 1
