#!/bin/bash
# Four processes that work out chances along stored whole boards. Boards, robot and results are in the private repository; this log shows counts only
set -euo pipefail
J=$PWD/gh/chance.json; get() { python3 -c "import json; print(json.load(open('$J'))['$1'])"; }
B=claude/project-thread-95j8jk; N=$(( $(get parts) * 4 ))
git config --global url."https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data".insteadOf "https://github.com/robertsben333-cmyk/bridge-robot-data"
git init -q ~/d; cd ~/d; git remote add origin https://github.com/robertsben333-cmyk/bridge-robot-data; mkdir ~/v ~/out ~/log
git fetch -q --depth 1 --filter=blob:none origin "$(get robot)"; git archive FETCH_HEAD tafel overlay models.json | tar x -C ~/v
git fetch -q --depth 1 --filter=blob:none origin "$(get app)"; git archive FETCH_HEAD combi/py/speelkeus.npz | tar x -C ~/v
git fetch -q --depth 1 --filter=blob:none origin "$(get script)"; git archive FETCH_HEAD situaties/spannend/walk.py situaties/spannend/candidates.txt | tar x -C ~/v
git fetch -q --depth 1 --filter=blob:none origin claude/project-thread-8vqa4k; git archive FETCH_HEAD heelspel/robot | tar x -C ~/v
cd ~/v; bash tafel/klaarzetten.sh > ~/log/setup 2>&1 || { echo "setup failed"; tail -3 ~/log/setup; exit 1; }
bad=0; P=()
for i in 0 1 2 3; do MINUTES=45 BR=$PWD/tafel/werk/br tafel/werk/venv/bin/python situaties/spannend/walk.py combi/py/speelkeus.npz situaties/spannend/candidates.txt ~/v/heelspel/robot ~/out/c $((PART * 4 + i)) $N > ~/log/$i 2>&1 & P+=($!); done
for p in "${P[@]}"; do wait $p || bad=1; done
[ $bad = 0 ] || { echo "a process failed"; grep -hoE "^[A-Za-z.]+Error" ~/log/[0-3] || true; }
cat ~/out/* | wc -l; cd ~/d; git config user.name robot; git config user.email robot@users.noreply.github.com
for i in $(seq 12); do
  git fetch -q --depth 1 --filter=blob:none origin $B; git sparse-checkout set --no-cone "/situaties/spannend/chance/"; git checkout -q -B res FETCH_HEAD; mkdir -p situaties/spannend/chance; cp ~/out/* situaties/spannend/chance/; git add --sparse situaties/spannend/chance; git commit -q -m "chances in whole boards, part $PART [skip ci]"; git push -q origin res:$B 2>/dev/null && { echo stored; exit $bad; }; sleep $((RANDOM % 20 + 5)); done
echo "not stored"; exit 1
