#!/bin/bash
# tune.sh PART: one part of a search over the settings of the bidding robot. Job file tune.json: {"parts", "ref": private commit with code and plan, "plan": path of the plan there, "out": folder for the results, "minutes": stop starting new blocks after}
# Every part pushes its own result files to the private branch; the log shows block numbers and seconds only.
set -euo pipefail
export OMP_NUM_THREADS=1 PATH=$HOME/venv/bin:$PATH; J=$PWD/bieden/tune.json; U="https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git"; BR=claude/project-thread-j1w7mi
get() { python -c "import json; print(json.load(open('$J'))['$1'])"; }
git clone -q --filter=blob:none --single-branch -b "$BR" --no-checkout "$U" ~/data; cd ~/data; git sparse-checkout set --no-cone /robot/ /sim/ /tune/ /nets/51510287151/ /posttrain/m8/; git checkout -q "$(get ref)"
N=$(( $(get parts) * 4 )); for w in 0 1 2 3; do python tune/screen.py "$(get plan)" ~/uit $(($1*4+w)) $N $(( $(get minutes) * 60 )) 2>/dev/null & done; wait
ls ~/uit | wc -l; O=$(get out); git checkout -q -B "$BR" "origin/$BR"; mkdir -p "$O"; cat ~/uit/*.json | gzip > "$O/part$1.gz"; git config user.name bot; git config user.email bot@users.noreply.github.com; git add --sparse "$O/part$1.gz"; git commit -qm "tune: part $1"
for i in 1 2 3 4 5 6 7 8; do git pull -q --rebase origin "$BR" && git push -q origin "$BR" && exit 0; sleep $((RANDOM % 20 + 3)); done; exit 1
