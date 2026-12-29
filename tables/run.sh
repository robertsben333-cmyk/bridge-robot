#!/bin/bash
# All output goes to a file that is pushed to the private repository; this log shows only the exit code.
set -uo pipefail
B=claude/project-thread-adj8dt; W=$RUNNER_TEMP/w; mkdir -p "$W" ~/.kaggle
python3 - <<'P'
import json, os, re
t = os.environ['KAGGLE_API_TOKEN'].strip(); m = re.search(r'KGAT_[0-9A-Za-z]+', t); h = os.path.expanduser('~/.kaggle/')
open(h + ('access_token' if m else 'kaggle.json'), 'w').write(m[0] if m else t)
P
unset KAGGLE_API_TOKEN; chmod 600 ~/.kaggle/*
git clone -q --depth 1 --filter=blob:none -b $B "https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git" "$W/prive" >/dev/null 2>&1 || { echo clone failed; exit 1; }
export PRIVE=$W/prive W; mkdir -p "$PRIVE/tafels"
(pip install -q kaggle numpy pandas && timeout 16000 python3 tables/$(cat tables/step).py) > "$W/log.txt" 2>&1; rc=$?
cd "$PRIVE"; mkdir -p tafels; tail -c 200000 "$W/log.txt" > "tafels/log-$(cat "$GITHUB_WORKSPACE/tables/step").txt"
git config user.name bot; git config user.email bot@users.noreply.github.com
git add -A tafels; git commit -qm "Tables: run $GITHUB_RUN_ID"; for i in 1 2 3 4; do git pull -q --rebase origin $B && git push -q origin $B && break; sleep 10; done >/dev/null 2>&1
echo "exit $rc"; exit $rc
