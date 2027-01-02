#!/bin/bash
# run.sh names | KIND PART: practice questions worked out again. Settings in run.json; results go to a folder of the private branch, the public log shows numbers only
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PATH=$HOME/venv/bin:$PATH; J=$PWD/herreken/run.json; P=robertsben333-cmyk/bridge-robot-data; U="https://x-access-token:${DATA_TOKEN}@github.com/$P.git"
get() { python3 -c "import json; j=json.load(open('$J')); print($1)"; }
BR=claude/project-thread-b2c8yn; OUT=herreken-uit          # results: a file per part on the private branch of the same name
names() { local d; d=$(mktemp -d); git init -q "$d"; git -C "$d" fetch -q --depth 1 --filter=blob:none "$U" "$BR" && git -C "$d" ls-tree --name-only FETCH_HEAD "$OUT/" | sed 's#.*/##'; }
part() { git init -q "$2"; git -C "$2" fetch -q --depth 1 --filter=blob:none "$U" "$1"; git -C "$2" remote add origin "$U"; git -C "$2" config remote.origin.promisor true; git -C "$2" config remote.origin.partialclonefilter blob:none; git -C "$2" checkout -q FETCH_HEAD; }
# when the hourly API limit of the token is used up GitHub answers 403 for up to an hour: wait, don't throw the work away
if [ "$1" = names ]; then for i in $(seq 1 30); do names && exit 0; sleep 120; done; exit 1; fi
K=$1; N=$2; NAME=$K-$N.tar.xz; mkdir -p ~/uit
if python3 herreken/voor.py "${SLOT:-}"; then echo "gives way to another run"; exit 0; fi
part "$(get "j['tools']")" ~/data; . ~/data/combi/build/versie.env; part "$ROBOT" ~/hoofd; part "$SDS" ~/sds
(cd ~/data && bash combi/build/klaarzetten.sh ~/hoofd ~/sds ~/appmap) > ~/uit/set.log 2>&1 || { echo "setting up failed"; grep -hoE '^[A-Za-z]+Error.{0,60}' ~/uit/set.log || true; exit 1; }
export APPDIR=$HOME/appmap S=$(get "j['$K']['secs']") T=$((4*$(get "j['$K']['parts']"))) DATA=$HOME/data
for w in 0 1 2 3; do USERDIR=$HOME/ud$w bash ~/data/combi/build/herreken.sh "$K" $((N*4+w)) "$T" "$S" ~/uit/$((N*4+w)).jl > ~/uit/$((N*4+w)).log 2>&1 & done; wait || true
grep -hE '^(boards|sieve|checked) ' ~/uit/*.log | cut -c1-500 || true; grep -hoE '^[A-Za-z.]+Error' ~/uit/*.log | sort | uniq -c || true
cd ~/uit; [ "$(cat *.jl | wc -l)" -gt 0 ] || { echo "nothing made"; exit 1; }; echo "rows $(cat *.jl | wc -l)"; tar cJf ~/$NAME $(ls | grep -E '(jl|log|npz)$')
git init -q ~/put; cd ~/put; git config user.name bridge-robot; git config user.email actions@users.noreply.github.com; git remote add origin "$U"; git config remote.origin.promisor true; git config remote.origin.partialclonefilter blob:none
for i in $(seq 1 40); do          # other parts push at the same time: always on top of the newest state
  if git fetch -q --depth 1 --filter=blob:none origin "$BR" 2>/dev/null; then
    H=$(git rev-parse FETCH_HEAD); export GIT_INDEX_FILE=$PWD/.git/idx; rm -f "$GIT_INDEX_FILE"; git read-tree "$H"; X=$(git hash-object -w ~/$NAME); git update-index --add --cacheinfo "100644,$X,$OUT/$NAME"
    C=$(git commit-tree "$(git write-tree --missing-ok)" -p "$H" -m "Practice questions again: $K $N [skip ci]"); git push -q origin "$C:refs/heads/$BR" 2>/dev/null && { echo stored; exit 0; }
  fi; sleep $((RANDOM % 20 + 5)); done; echo "not stored"; exit 1
