#!/bin/bash
# other.sh: at stored places of the private repository another call is made and bid out, beside the robot's own (other.json). Results go to the private branch; the public log shows numbers only
set -euo pipefail
export OMP_NUM_THREADS=1 PATH=$HOME/venv/bin:$PATH; J=$PWD/bieden/other.json; get() { python3 -c "import json; print(json.load(open('$J'))['$1'])"; }
C=$(get robot); L=$(get list); O=$(get out); N=$(get parts); B=claude/project-thread-wf8jgz; U="https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git"
git init -q ~/d; cd ~/d; git remote add origin "$U"; git fetch -q --depth 1 --filter=blob:none origin "$C"; mkdir -p ~/v ~/out; git archive FETCH_HEAD robot main pull picture models.json posttrain/m8 nets/51510287151 systems skeleton | tar x -C ~/v
git fetch -q --depth 1 --filter=blob:none origin $B; git archive FETCH_HEAD hidden | tar x -C ~/v; cd ~/v; bad=0
MORE=$(python3 -c "import json; print(json.dumps(json.load(open('$J')).get('more', {})))"); export MORE; SCRIPT=$(python3 -c "import json; print(json.load(open('$J')).get('script', 'alt_run.py'))"); export SCRIPT; PT=$(python3 -c "import json; print(json.load(open('$J')).get('patch', ''))"); [ -z "$PT" ] || git -C ~/v apply --no-index "$HOME/v/hidden/$PT" 2>/dev/null || patch -s -p1 -d ~/v < ~/v/hidden/$PT
# machine PART of the N takes the N-th share, cut in four processes; a process does its kinds of opponents one after the other
one() { timeout 3300 python -W ignore hidden/$SCRIPT "hidden/$2" ~/out "$1" "$3" > ~/out/log.$1 2>&1 || { echo "a run failed"; grep -hoE "^[A-Za-z]+Error" ~/out/log.$1 | tail -1 || true; return 1; }; }
export -f one; seq $((PART * 4)) $((PART * 4 + 3)) | xargs -P 4 -I{} bash -c 'one "$@"' _ {} "$L" $((N * 4)) || bad=1
cat ~/out/log.* | grep -oE '[0-9]+ places [0-9]+ other call' | awk '{a+=$1; b+=$3} END {print a, "places", b, "other call"}' || true
cd ~/d; git config user.name robot; git config user.email robot@users.noreply.github.com; mkdir -p ~/res; python3 - "$PART" <<'P'
import glob, json, os, sys; h = os.path.expanduser('~'); json.dump([x for f in glob.glob(h + '/out/*.json') for x in json.load(open(f))], open(f'{h}/res/{sys.argv[1]}.json', 'w'))
P
for i in $(seq 12); do
  git fetch -q --depth 1 --filter=blob:none origin $B; git sparse-checkout set --no-cone "/$O/"; git checkout -q -B res FETCH_HEAD; mkdir -p "$O"; cp ~/res/*.json "$O/"; git add --sparse "$O"; git commit -q -m "other calls bid out, part $PART"; git push -q origin res:$B 2>/dev/null && { echo stored; exit $bad; }; sleep $((RANDOM % 20 + 5)); done
echo "not stored"; exit 1
