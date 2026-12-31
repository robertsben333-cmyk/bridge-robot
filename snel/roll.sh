#!/bin/bash
# roll.sh PART: four processes in which the quick robot makes another call and bids on, to learn what it brings (roll.json). The public log shows numbers only; results go to the private repository
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PATH=$HOME/venv/bin:$PATH; J=$PWD/snel/roll.json; U="https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git"; BR=claude/project-thread-x82wwr
get() { python3 -c "import json; print(json.load(open('$J'))['$1'])"; }
W=$HOME/roll; mkdir -p $W/v $W/s $W/m $W/p $W/out; git init -q $W/d; cd $W/d; git remote add origin "$U"; git config remote.origin.promisor true; git config remote.origin.partialclonefilter blob:none
take() { git fetch -q --depth 1 --filter=blob:none origin "$1"; git archive FETCH_HEAD $3 | tar x -C $2; }
take "$(get code)" $W/s student; take "$(get robot)" $W/v "robot nets/51510287151 posttrain/m8 models.json systems"; take "$(get judge)" $W/p pull; take "$(get main)" $W/m "robot main nets/51510287151 posttrain/m8 models.json overlay systems"
B=$W/m/tafel/werk/br; M=$B/robot/motor; mkdir -p $B; git init -q $W/br; git -C $W/br remote add origin https://github.com/robertsben333-cmyk/bridge-robot.git; git -C $W/br fetch -q origin claude/project-thread-h1jyg7; git -C $W/br archive 1fc7214 | tar x -C $B
git init -q $W/sd; git -C $W/sd remote add origin "$U"; git -C $W/sd sparse-checkout set --no-cone /rdd/data/ '/weights/*v10_3*' /weights/model_vkaart_v4.pt /weights/vkaart.json; git -C $W/sd fetch -q --depth 1 --filter=blob:none origin 2b1084821b1e0d460d333316af88f4b66712676d; git -C $W/sd checkout -q FETCH_HEAD
mkdir -p $M/rdd/data $M/weights; cp -r $W/sd/rdd/data/. $M/rdd/data/; cp $W/sd/weights/* $M/weights/; cp -r $W/m/overlay/. $B/; cp $W/m/models.json $M/weights/models.json; sed -i "s#/home/user/main#$W/m#" $W/p/pull/v11.py $W/p/pull/place.py
export ROBOT=$W/v/robot PULL=$W/p/pull THIRD=$W/s/student/$(get model) FOURTH=$W/s/student/$(get fourth) FOURM=$(get fourm) FOCUS=$(get focus); cd $W/s/student; F=0
if [ "$(python3 -c "import json; print(json.load(open('$J')).get('script', ''))")" = answer ]; then export SECOND=$W/s/student/second.txt ASK3=$W/s/student/ask4.txt FOURTH=$W/s/student/fourth.txt
  for k in ${PROCS:-0 1 2 3}; do (timeout $(get limit)m python -W ignore $PWD/answer.py $(($(get seed) + 4 * $1 + k)) ${QUEST:-20} $W/out/a$1.$k.json $(get hands) > $W/out/r$1.$k.log 2>&1 || true) & done; wait
elif [ "$(python3 -c "import json; print(json.load(open('$J')).get('script', ''))")" = auctions ]; then S=$W/s/student          # the auctions of the earlier rounds, seed after seed
  for k in ${PROCS:-0 1 2 3}; do n=$((4 * $1 + k)); (export ONLY=1; timeout 25m python -W ignore rollout.py $((200 + n)) 5000 $W/out/a$((200 + n)).json 4 && FOURTH=$S/fourth1.txt FOURM=.15 timeout 25m python -W ignore rollout.py $((100 + n)) 5000 $W/out/a$((100 + n)).json 4 && FOURTH= FOCUS= timeout 25m python -W ignore rollout.py $n 2400 $W/out/a$n.json 4 && echo "1 boards done") > $W/out/r$1.$k.log 2>&1 & done; wait
elif [ "$(python3 -c "import json; print(json.load(open('$J')).get('script', ''))")" = refeat ]; then S=$W/s/student; P=$1; mkdir -p $W/v0; take 6dfe4c956370b35cb94308bfb404ffdc8700e280 $W/v0 "robot nets/51510287151 posttrain/m8 models.json systems"          # the outcomes of the earlier rounds with the numbers of the new reading
  for k in ${PROCS:-0 1 2 3}; do n=$((4 * $1 + k)); (for q in "$((200 + n)) 5000 $S/fourth2.txt .05 2" "$((100 + n)) 5000 $S/fourth1.txt .15 1" "$n 2400"; do set -- $q; ROBOT=$W/v0/robot ONLY=1 FOURTH=${3:-} FOURM=${4:-.15} FOCUS=${5:-} timeout 25m python -W ignore rollout.py $1 $2 $W/a$1.json 4; done; set -- $P; for q in "3 200" "2 100" "1 0"; do set -- $q $1; s=$(($2 + n)); timeout 30m python -W ignore refeat.py $W/a$s.json uit/roll$1/r$3.$k.npz $s $W/out/f$s.npz; shift 2; done; echo "1 boards done") > $W/out/r$P.$k.log 2>&1 & done; wait
else
for k in ${PROCS:-0 1 2 3}; do timeout 55m python -W ignore rollout.py $(($(get seed) + 4 * $1 + k)) ${BOARDS:-$(get boards)} $W/out/r$1.$k.npz 4 > $W/out/r$1.$k.log 2>&1 & done; wait
fi
for k in ${PROCS:-0 1 2 3}; do tail -n 1 $W/out/r$1.$k.log | grep -oE '^[0-9]+ (boards|questions).*' || { F=1; grep -hoE "^[A-Za-z]+Error|[A-Za-z0-9_.-]+'$" $W/out/r$1.$k.log || true; }; done
[ -z "${NOSTORE:-}" ] || exit $F
D=student/uit/$(get job); cd $W/d
for i in 1 2 3 4 5 6 7 8; do
  git fetch -q --depth 1 --filter=blob:none origin $BR; git read-tree FETCH_HEAD; for f in $(ls $W/out/*.npz $W/out/*.json 2>/dev/null); do git update-index --add --cacheinfo "100644,$(git hash-object -w "$f"),$D/$(basename "$f")"; done
  C=$(git -c user.name=robot -c user.email=robot@users.noreply.github.com commit-tree "$(git write-tree --missing-ok)" -p FETCH_HEAD -m "Quick robot, real outcomes, part $1"); git push -q origin "$C:refs/heads/$BR" 2>/dev/null && { echo stored; exit $F; }; sleep $((RANDOM % 20 + 3))
done; echo "not stored"; exit 1
