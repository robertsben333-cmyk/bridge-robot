#!/bin/bash
# ways.sh: several settings of the thinking ahead on the same decisions, only what changes is bid out (ways.json: commit, seconds, first board, settings). Results go to the private branch; the public log shows counts only
set -euo pipefail
export OMP_NUM_THREADS=1 PATH=$HOME/venv/bin:$PATH; J=$PWD/bieden/ways.json; get() { python3 -c "import json; print(json.load(open('$J'))['$1'])"; }
C=$(get commit); O=$(get out); FROM=$(get from); SEC=$(get seconds); export WAYS="$(get ways)"; for s in $(get env); do export "$s"; done; B=claude/project-thread-93ze92; U="https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git"
git init -q ~/d; cd ~/d; git remote add origin "$U"; git fetch -q --depth 1 --filter=blob:none origin "$C"; mkdir ~/v ~/out; git archive FETCH_HEAD robot main v3a posttrain/m8 models.json nets/51510287151 systems skeleton | tar x -C ~/v; cd ~/v; bad=0
one() { k=$(( PART * 4 + $1 )); L=(ben sa two acol nl prec jeugd own); o=${L[$(( k % 8 ))]}; a=$(( FROM + k * 1000 )); if [ $o = own ]; then export SELF=1; else export OPP=$o; fi
  timeout $(( SEC + 200 )) python -W ignore v3a/many.py ~/out/$k.pkl $SEC nets/51510287151/0.pt $a $((a + 1000)) ~/out/$k.pt > ~/$k.log 2>&1 || { echo "a run failed"; grep -hoE "^[A-Za-z.]+Error" ~/$k.log || true; return 1; }; }
export -f one; export FROM SEC; seq 0 3 | xargs -P 4 -I{} bash -c 'one {}' || bad=1
ls ~/out/*.pkl | wc -l; rm -f ~/out/*.pt
cd ~/d; git config user.name robot; git config user.email robot@users.noreply.github.com
for i in $(seq 12); do
  git fetch -q --depth 1 --filter=blob:none origin $B; git sparse-checkout set --no-cone "/$O/"; git checkout -q -B res FETCH_HEAD; mkdir -p "$O"; cp ~/out/*.pkl "$O/"; git add --sparse "$O"; git commit -q -m "ways of thinking, part $PART"; git push -q origin res:$B 2>/dev/null && { echo stored; exit $bad; }; sleep $((RANDOM % 20 + 5)); done
echo "not stored"; exit 1
