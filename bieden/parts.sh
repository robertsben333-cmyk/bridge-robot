#!/bin/bash
# parts.sh: four processes of a job that lives in the private repository (parts.json: commit, script, parts in all, folder for the results). The public log shows counts only
set -euo pipefail
export TRIES=1 OMP_NUM_THREADS=1 PATH=$HOME/venv/bin:$PATH; J=$PWD/bieden/parts.json; get() { python3 -c "import json; print(json.load(open('$J'))['$1'])"; }
C=$(get commit); O=$(get out); export SCRIPT="$(get script)" N=$(get parts); B=claude/project-thread-93ze92; U="https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git"
git init -q ~/d; cd ~/d; git remote add origin "$U"; mkdir ~/v ~/out
# with "base" in parts.json the robot comes from that commit and only "paths" from "commit" (a search that runs another branch's robot)
R0=$(python3 -c "import json; print(json.load(open('$J')).get('base', ''))")
if [ -n "$R0" ]; then git fetch -q --depth 1 --filter=blob:none origin "$R0"; git archive FETCH_HEAD robot main pull mass posttrain/m8 models.json nets/51510287151 systems skeleton | tar x -C ~/v; git fetch -q --depth 1 --filter=blob:none origin "$C"; git archive FETCH_HEAD $(get paths) | tar x -C ~/v
else git fetch -q --depth 1 --filter=blob:none origin "$C"; git archive FETCH_HEAD robot main v3a pull posttrain/m8 models.json nets/51510287151 systems skeleton | tar x -C ~/v; fi
cd ~/v; bad=0
one() { k=$(( PART * 4 + $1 )); mkdir -p ~/log; bash "$SCRIPT" $k $N ~/out > ~/log/$k.log 2>&1 || { echo "a run failed"; grep -hoE "^(OSError.*|[A-Za-z.]+Error)" ~/log/$k.log || true; return 1; }; }
export -f one; seq 0 3 | xargs -P 4 -I{} bash -c 'one {}' || bad=1
ls ~/out | wc -l; cd ~/d; git config user.name robot; git config user.email robot@users.noreply.github.com
for i in $(seq 12); do
  git fetch -q --depth 1 --filter=blob:none origin $B; git sparse-checkout set --no-cone "/$O/"; git checkout -q -B res FETCH_HEAD; mkdir -p "$O"; cp ~/out/* "$O/"; git add --sparse "$O"; git commit -q -m "job in parts, part $PART"; git push -q origin res:$B 2>/dev/null && { echo stored; exit $bad; }; sleep $((RANDOM % 20 + 5)); done
echo "not stored"; exit 1
