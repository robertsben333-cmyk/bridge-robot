#!/bin/bash
# run.sh names | KIND PART: questions for practice, made beforehand by the full robot. Settings in run.json; results go to a release of the private repository, the public log shows numbers only
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PATH=$HOME/venv/bin:$PATH; R=$PWD; J=$R/oefen/run.json; P=robertsben333-cmyk/bridge-robot-data; API=https://api.github.com/repos/$P; U="https://x-access-token:${DATA_TOKEN}@github.com/$P.git"
get() { python3 -c "import json; j=json.load(open('$J')); print($1)"; }
api() { curl -sS --fail-with-body -H "Authorization: Bearer $DATA_TOKEN" -H "Accept: application/vnd.github+json" "$@"; }
TAG=$(get "j['release']"); rid() { api "$API/releases/tags/$TAG" 2>/dev/null | python3 -c "import json,sys; print(json.load(sys.stdin)['id'])" 2>/dev/null; }
names() { local I; I=$(rid); for p in 1 2 3; do api "$API/releases/$I/assets?per_page=100&page=$p" | python3 -c "import json,sys; [print(a['name']) for a in json.load(sys.stdin) if a['state']=='uploaded']"; done; }
part() { git init -q "$2"; git -C "$2" fetch -q --depth 1 --filter=blob:none "$U" "$1"; git -C "$2" remote add origin "$U"; git -C "$2" config remote.origin.promisor true; git -C "$2" config remote.origin.partialclonefilter blob:none; git -C "$2" checkout -q FETCH_HEAD; }
# the data token shares one hourly API limit with everything else of the account: when it is used up GitHub answers 403 for up to an hour, so wait instead of throwing the work away
if [ "$1" = names ]; then
  for i in $(seq 1 40); do I=$(rid) && [ -n "$I" ] && break; sleep 120; done
  names; exit 0
fi
K=$1; N=$2; NAME=$K-$N.tar.xz; mkdir -p ~/uit; get_() { get "j['$K']$1"; }
if names | grep -qx "$NAME"; then echo "stored already"; exit 0; fi
if python3 oefen/voor.py "${SLOT:-}"; then echo "gives way to another run"; exit 0; fi
part "$(get "j['tools']")" ~/data; . ~/data/combi/build/versie.env; part "$ROBOT" ~/hoofd; S=$(get_ "['secs']")
if [ "$K" = spel ]; then
  Z=$(get_ "['size']"); Q=$((Z/4)); cd ~/hoofd; for w in 0 1 2 3; do ROBOT=$HOME/hoofd timeout $S python -W ignore ~/data/oefenspellen/rebid/bid.py ~/data/oefenspellen/rebid/boards.npz $((N*Z+w*Q)) $((N*Z+(w+1)*Q)) ~/uit/$w.json > ~/uit/$w.log 2>&1 & done; wait || true
  grep -hE '^[0-9]+ boards' ~/uit/?.log || true; grep -hoE '^[A-Za-z.]+Error' ~/uit/?.log | sort | uniq -c || true; echo "$(cat ~/uit/?.json | wc -l) of $Z"; [ "$(cat ~/uit/?.json | wc -l)" -gt 0 ] || exit 1; cd ~/uit; tar cJf ~/$NAME *
elif [ "$K" != slem ]; then
  part "$SDS" ~/sds; (cd ~/data && bash combi/build/klaarzetten.sh ~/hoofd ~/sds ~/appmap) > ~/uit/set.log 2>&1 || { echo "setting up failed"; grep -hoE '^[A-Za-z]+Error.{0,60}' ~/uit/set.log || true; exit 1; }
  export APPDIR=$HOME/appmap; [ "$K" = weer ] || xz -dc ~/data/beslis-uit/$(get_ "['pool']").jl.xz > ~/spellen.jl; T=$((4*$(get_ "['parts']")))
  export KEYSECONDS=60 SKIP=$(get "j['$K'].get('skip',0)"); if [ "$K" = weer ]; then for w in 0 1 2 3; do k=$((N*4+w)); USERDIR=$HOME/ud$w python ~/data/combi/build/beslis.py again ~/data/combi/py/beslis.npz $k $T $S ~/uit/$k.jl > ~/uit/$k.log 2>&1 & done; wait; else
  for w in 0 1 2 3; do k=$((N*4+w)); USERDIR=$HOME/ud$w python ~/data/combi/build/beslis.py both ~/spellen.jl $k $T $S ~/uit/$k.jl $(get_ "['boards']") > ~/uit/$k.log 2>&1 & done; wait; fi
  grep -hE '^(sieve|decisions|again) ' ~/uit/*.log || true; grep -hoE '^[A-Za-z.]+Error' ~/uit/*.log | sort | uniq -c || true
  cd ~/uit; [ "$(cat *.jl | wc -l)" -gt 0 ] || { echo "nothing made"; exit 1; }; tar cJf ~/$NAME $(ls | grep -E '(jl|ins|log)$')
else
  sudo mkdir -p /home/user; sudo chown "$(id -un)" /home/user; ln -s ~/hoofd /home/user/main-robot; mkdir -p /home/user/mil2 /home/user/bridge-robot-data/v3b/oefen; part "$(get "j['v3b']")" ~/slam; ln -s ~/slam/v3b /home/user/v3b; V=/home/user/v3b; mkdir -p $V/wis; cp $V/wissel/*.py $V/wis/; cp ~/data/oefenspellen/slem/*.py $V/; cd $V
  DATA_TOKEN=$DATA_TOKEN python blokken.py $N $(get_ "['parts']") /home/user/mil2; python schuif.py
  for w in 0 1 2 3; do python -W ignore oefen2.py $w 4 $S $V/oq$w.pkl > ~/uit/oq$w.log 2>&1 & done; wait; grep -hE '^slam ' ~/uit/oq*.log || { echo "failed"; grep -hoE '^[A-Za-z]+Error' ~/uit/*.log; exit 1; }
  python schuif.py ids; for w in 0 1 2 3; do (cd $V/wis; python -W ignore maak.py $w 4 > ~/uit/w$w.log 2>&1; python -W ignore meer.py $w 4 > ~/uit/p$w.log 2>&1) & done; wait; tail -qn 1 ~/uit/w?.log | grep -E '^[0-9 ]+$' || true; grep -hoE '^[A-Za-z.]+Error' ~/uit/*.log | sort | uniq -c || true
  ls $V/wis/w[0-3].pkl $V/wis/p[0-3].pkl > /dev/null; cp $V/oq?.pkl $V/wis/w[0-3].pkl $V/wis/p[0-3].pkl ~/uit/; cd ~/uit; tar cJf ~/$NAME *
fi
for i in $(seq 1 40); do I=$(rid) && api -X POST -H "Content-Type: application/x-xz" --data-binary @$HOME/$NAME "https://uploads.github.com/repos/$P/releases/$I/assets?name=$NAME" >/dev/null 2>&1 && { echo stored; exit 0; }; echo "cannot store yet"; sleep 120; done; echo "not stored"; exit 1
