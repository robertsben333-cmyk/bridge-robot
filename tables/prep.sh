#!/bin/bash
# One job: code and data come from the private repository and the result goes back there; this log shows only the exit code. prep.sh NAME
set -uo pipefail
B=claude/project-thread-dy0yxl; N=$1; W=$RUNNER_TEMP/w; mkdir -p "$W"; U="https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git"
git clone -q --depth 1 --filter=blob:none --no-checkout -b $B "$U" "$W/p" >/dev/null 2>&1 || { echo clone failed; exit 1; }
cd "$W/p"; case $N in dd*) F="prep/in/in${N#dd}.xz";; hs*) F="prep/in/$N.xz";; *) F="prep/in/prepkist.bin prep/in/pairs.npz";; esac
git sparse-checkout set --no-cone '/prep/*' '!/prep/in/*' '!/prep/out/*' $(for f in $F; do echo "/$f"; done) >/dev/null 2>&1; git checkout -q >/dev/null 2>&1; mkdir -p prep/out
case $N in call|lead) pip install -q numpy torch --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple;; *) pip install -q numpy endplay;; esac > "$W/pip.txt" 2>&1
bash prep/job.sh $N > "$W/log.txt" 2>&1; rc=$?; { tail -c 1500 "$W/pip.txt"; tail -c 20000 "$W/log.txt"; } > prep/out/$N.log
git config user.name bot; git config user.email bot@users.noreply.github.com; git add --sparse prep/out; git commit -qm "Prepare: $N [skip ci]" >/dev/null 2>&1
for i in 1 2 3 4 5 6 7 8 9 10 11 12; do git pull -q --rebase origin $B && git push -q origin HEAD:$B && ok=1 && break; sleep $((RANDOM % 12 + 3)); done >/dev/null 2>&1
echo "exit $rc pushed ${ok:-0}"; exit $rc
