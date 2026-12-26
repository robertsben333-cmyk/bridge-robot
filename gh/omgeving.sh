#!/bin/bash
# Python-pakketten, BEN (GPL-3.0, van zijn eigen GitHub) en de modellen van Single Dummy Solver.
# De modellen komen uit de kopie in bridge-robot-data (tak claude/project-thread-l01lnb, zelfde commits), met DATA_TOKEN.
set -euo pipefail
[ -n "${DATA_TOKEN:-}" ] || { echo "::error::De sleutel DATA_TOKEN ontbreekt bij de secrets van deze repository."; exit 1; }
BEN=64dffac1187713d30896dc3a6d43a6e7986e5b32
SDS=2b1084821b1e0d460d333316af88f4b66712676d
rm -rf ~/venv ~/ben ~/sds
haal() { mkdir -p "$1"; git -C "$1" init -q; git -C "$1" remote add origin "$2"; git -C "$1" sparse-checkout set --no-cone "${@:4}"; git -C "$1" fetch -q --depth 1 --filter=blob:none origin "$3"; git -C "$1" checkout -q FETCH_HEAD; }
haal ~/ben https://github.com/lorserker/ben.git $BEN '/*' '!/Boards/' &
haal ~/sds "https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git" $SDS /rdd/data/ '/weights/*v10_3*' /weights/model_vkaart_v4.pt /weights/vkaart.json &
python3.12 -m venv ~/venv
~/venv/bin/pip install -q -r requirements.txt
~/venv/bin/pip install -q torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
wait %1; wait %2
rm -rf ~/sds/.git ~/sds/rdd/data/engine ~/sds/rdd/data/dds; find ~/ben/.git/objects -name '*.pack' -size +1M -delete
test -f ~/ben/src/botbidder.py; test -f ~/sds/weights/model_v10_3.pt; du -sh ~/venv ~/ben ~/sds
