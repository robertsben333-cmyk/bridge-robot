#!/bin/bash
# All output goes to the private repository; this log shows only the exit code.
set -uo pipefail
B=claude/project-thread-dy0yxl; export W=$RUNNER_TEMP/w; mkdir -p "$W" ~/.kaggle
python3 - <<'P'
import os, re
t = os.environ['KAGGLE_API_TOKEN'].strip(); m = re.search(r'KGAT_[0-9A-Za-z]+', t); h = os.path.expanduser('~/.kaggle/')
open(h + ('access_token' if m else 'kaggle.json'), 'w').write(m[0] if m else t)
P
unset KAGGLE_API_TOKEN; chmod 600 ~/.kaggle/*
git clone -q --depth 1 -b $B "https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git" "$W/prive" >/dev/null 2>&1 || { echo clone failed; exit 1; }
mkdir -p "$W/prive/names"; export OUT="$W/prive/names"
(pip install -q kaggle pandas && timeout 3000 python3 names/step.py) > "$OUT/log.txt" 2>&1; rc=$?
cd "$W/prive"; git config user.name bot; git config user.email bot@users.noreply.github.com
git add -A names; git commit -qm "Names: run $GITHUB_RUN_ID"; git push -q origin $B >/dev/null 2>&1 || { echo push failed; rc=9; }
echo "exit $rc"; exit $rc
