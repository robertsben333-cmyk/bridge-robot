#!/bin/bash
# Four processes over real tables. Tables, robot and results are in the private repository; this log shows counts only
set -euo pipefail
J=$PWD/gh/gok.json; get() { python3 -c "import json; print(json.load(open('$J'))['$1'])"; }
B=claude/project-thread-rq1a40; N=$(( $(get parts) * 4 )); O=$(get out)
git config --global url."https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data".insteadOf "https://github.com/robertsben333-cmyk/bridge-robot-data"
git init -q ~/d; cd ~/d; git remote add origin https://github.com/robertsben333-cmyk/bridge-robot-data; mkdir -p ~/out ~/log ~/s
git fetch -q --depth 1 --filter=blob:none origin "$(get script)"; git archive FETCH_HEAD combi | tar x -C ~/s
bash ~/s/combi/tools/fresh.sh ~/a > ~/log/setup 2>&1 || { echo "setup failed"; grep -oE "^[A-Za-z.]+Error" ~/log/setup || true; exit 1; }
echo "setup done"; PY=~/a/venv/bin/python; export APPDIR=~/a/app OPENPART=~/a/open OMP_NUM_THREADS=1; G=~/s/combi/build/gok
if grep -q '"explain"' $J; then     # the causes and explanation for the questions of the search parts that ran on this machine
  git fetch -q --depth 1 --filter=blob:none origin $B; git sparse-checkout set --no-cone "/$O/"; git checkout -q FETCH_HEAD; M=$(get explain); W=$(get parts); mkdir ~/in ~/k; n=0
  for ((p = PART; p < W; p += M)); do for i in 0 1 2 3; do f=$O/p$((p * 4 + i)).jl.xz; [ -f $f ] && xz -dc $f > ~/in/p$((p * 4 + i)).jl && n=$((n + 1)) || true; done; done; echo "$n files"
  $PY $G/pak.py --keep ~/k/all.jl ~/in/*.jl | grep -oE "[0-9]+ questions"; split -n r/4 -d -a 1 ~/k/all.jl ~/k/s; P=(); bad=0
  for i in 0 1 2 3; do (timeout 4500 $PY $G/why.py ~/k/w$i.jl 0 1 ~/k/s$i; $PY $G/cause.py ~/out/e$((PART * 4 + i)).jl 0 1 ~/k/w$i.jl) > ~/log/$i 2>&1 & P+=($!); done
  for p in "${P[@]}"; do wait $p || bad=1; done; grep -h "^[0-9]* positions" ~/log/[0-3] || true; [ $bad = 0 ] || { grep -hoE "^[A-Za-z.]+Error" ~/log/[0-3] || true; }; O=$O-why
else
$PY $G/boards.py ~/boards.jl "$(get boards)" "$(get seed)" > ~/log/boards 2>&1 || { echo "boards failed"; exit 1; }
bad=0; P=()
for i in 0 1 2 3; do $PY $G/gok.py ~/boards.jl $((PART * 4 + i)) $N "$(get seconds)" ~/out/p$((PART * 4 + i)).jl > ~/log/$i 2>&1 & P+=($!); done
for p in "${P[@]}"; do wait $p || bad=1; done
grep -h "^boards" ~/log/[0-3] || true
[ $bad = 0 ] || { echo "a process failed"; grep -hoE "^[A-Za-z.]+Error" ~/log/[0-3] || true; }
cat ~/out/* | wc -l; mkdir ~/two; mv ~/out/*.jl ~/two/; P=()          # every position a second time with fresh deals
for i in 0 1 2 3; do $PY $G/again.py ~/out/p$((PART * 4 + i)).jl 0 1 ~/two/p$((PART * 4 + i)).jl > ~/log/a$i 2>&1 & P+=($!); done
for p in "${P[@]}"; do wait $p || bad=1; done; grep -h "^[0-9]* positions" ~/log/a[0-3] || true
fi
xz -9 ~/out/*.jl; cd ~/d; git config user.name robot; git config user.email robot@users.noreply.github.com
for i in $(seq 12); do
  git fetch -q --depth 1 --filter=blob:none origin $B; git sparse-checkout set --no-cone "/$O/"; git checkout -q -B res FETCH_HEAD; mkdir -p $O; cp ~/out/* $O/; git add --sparse $O; git commit -q -m "guess the card, part $PART [skip ci]"; git push -q origin res:$B 2>/dev/null && { echo stored; exit $bad; }; sleep $((RANDOM % 20 + 5)); done
echo "not stored"; exit 1
