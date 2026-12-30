#!/bin/bash
# Four processes of the card robot over stored whole boards. Boards, robot and results are in the private repository; this log shows counts only
set -euo pipefail
J=$PWD/gh/heel.json; get() { python3 -c "import json; print(json.load(open('$J'))['$1'])"; }
B=claude/project-thread-8vqa4k; N=$(( $(get parts) * 4 ))
git config --global url."https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data".insteadOf "https://github.com/robertsben333-cmyk/bridge-robot-data"
git init -q ~/d; cd ~/d; git remote add origin https://github.com/robertsben333-cmyk/bridge-robot-data; mkdir ~/v ~/out ~/log
git fetch -q --depth 1 --filter=blob:none origin "$(get robot)"; git archive FETCH_HEAD tafel overlay models.json | tar x -C ~/v
git fetch -q --depth 1 --filter=blob:none origin "$(get app)"; git archive FETCH_HEAD combi/py/speelkeus.npz combi/py/leerzaam.txt | tar x -C ~/v
git fetch -q --depth 1 --filter=blob:none origin "$(get script)"; git archive FETCH_HEAD heelspel/play.py | tar x -C ~/v
cd ~/v; bash tafel/klaarzetten.sh > ~/log/setup 2>&1 || { echo "setup failed"; tail -3 ~/log/setup; exit 1; }
bad=0; P=()
for i in 0 1 2 3; do MINUTES=45 tafel/werk/venv/bin/python heelspel/play.py tafel/werk/br combi/py/speelkeus.npz combi/py/leerzaam.txt ~/out/r $((PART * 4 + i)) $N > ~/log/$i 2>&1 & P+=($!); done
for p in "${P[@]}"; do wait $p || bad=1; done
[ $bad = 0 ] || { echo "a process failed"; grep -hoE "^[A-Za-z.]+Error" ~/log/[0-3] || true; }
cat ~/out/* | wc -l; cd ~/d; git config user.name robot; git config user.email robot@users.noreply.github.com
for i in $(seq 12); do
  git fetch -q --depth 1 --filter=blob:none origin $B; git sparse-checkout set --no-cone "/heelspel/robot/"; git checkout -q -B res FETCH_HEAD; mkdir -p heelspel/robot; cp ~/out/* heelspel/robot/; git add --sparse heelspel/robot; git commit -q -m "whole boards by the robot, part $PART [skip ci]"; git push -q origin res:$B 2>/dev/null && { echo stored; exit $bad; }; sleep $((RANDOM % 20 + 5)); done
echo "not stored"; exit 1
