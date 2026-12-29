#!/bin/bash
# All output goes to the private repository; this log shows only the exit code.
set -uo pipefail
B=claude/project-thread-dy0yxl; W=$RUNNER_TEMP/w; mkdir -p "$W" ~/.kaggle
python3 - <<'P'
import os, re
t = os.environ['KAGGLE_API_TOKEN'].strip(); m = re.search(r'KGAT_[0-9A-Za-z]+', t); h = os.path.expanduser('~/.kaggle/')
open(h + ('access_token' if m else 'kaggle.json'), 'w').write(m[0] if m else t)
P
unset KAGGLE_API_TOKEN; chmod 600 ~/.kaggle/*
git clone -q --depth 1 --filter=blob:none --no-checkout -b $B "https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git" "$W/prive" >/dev/null 2>&1 || { echo clone failed; exit 1; }
(cd "$W/prive" && git sparse-checkout set plays && git checkout -q) >/dev/null 2>&1
export W; mkdir -p "$W/prive/plays"
(pip install -q kaggle numpy pandas && timeout 6000 python3 tables/plays.py) > "$W/log.txt" 2>&1; rc=$?
cd "$W/prive"; tail -c 100000 "$W/log.txt" > plays/log.txt
git config user.name bot; git config user.email bot@users.noreply.github.com
git add plays; git commit -qm "Plays: run $GITHUB_RUN_ID [skip ci]" >/dev/null 2>&1; for i in 1 2 3 4; do git pull -q --rebase origin $B && git push -q origin $B && break; sleep 10; done >/dev/null 2>&1
echo "exit $rc"; exit $rc
