#!/bin/bash
# run.sh work PART | store: bidding decisions worked out beforehand, settings in run.json. What comes out leaves the machine encrypted; the log shows numbers only.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PATH=$HOME/venv/bin:$PATH; R=$PWD; J=$R/beslis/run.json; U="https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git"
get() { python3 -c "import json; j=json.load(open('$J')); print($1)"; }
if [ "$1" = work ]; then
  part() { git init -q "$2"; git -C "$2" fetch -q --depth 1 "$U" "$1"; git -C "$2" checkout -q FETCH_HEAD; }
  part "$(get "j['ref']")" ~/data; . ~/data/combi/build/versie.env; part "$ROBOT" ~/hoofd; part "$SDS" ~/sds
  mkdir -p ~/uit; (cd ~/data && bash combi/build/klaarzetten.sh ~/hoofd ~/sds ~/appmap) > ~/uit/set.log 2>&1 || { echo "setting up failed"; grep -hoE '^[A-Za-z]+Error.{0,80}' ~/uit/set.log || true; exit 1; }
  export APPDIR=$HOME/appmap; P=$(get "j['procs']"); N=$((P*$(get "j['parts']"))); lscpu | grep 'Model name'; grep -cm1 bf16 /proc/cpuinfo || true
  xz -dc ~/data/beslis-uit/$(get "j.get('pool', 'spellen')").jl.xz > ~/spellen.jl; O=$(get "j.get('first', 0)"); T=$(get "j.get('total', 0)"); [ "$T" != 0 ] || T=$N          # total, first: a later run goes on with other boards
  for w in $(seq 0 $((P-1))); do k=$((O+$2*P+w)); USERDIR=$HOME/ud$w python ~/data/combi/build/beslis.py both ~/spellen.jl $k $T $(get "j['secs']") ~/uit/$k.jl $(get "j.get('boards', 600)") > ~/uit/$k.log 2>&1 & done; wait
  grep -hE '^(sieve|decisions) ' ~/uit/*.log || true; grep -hoE '^[A-Za-z.]+Error.{0,60}' ~/uit/*.log | sort | uniq -c || true
  cd ~/uit; tar c $(ls | grep -E 'jl$|npz$|log$') | xz -T0 | openssl enc -aes-256-cbc -pbkdf2 -pass env:DATA_TOKEN -out $R/part$2.enc; ls -la $R/part$2.enc
else
  BR=$(get "j['branch']"); OUT=$(get "j['out']")
  git clone -q --filter=blob:none --no-checkout --depth 1 --single-branch -b "$BR" "$U" ~/data; cd ~/data; git sparse-checkout set --no-cone "/$OUT/"; git checkout -q "$BR"; D=$OUT/$GITHUB_RUN_NUMBER; mkdir -p $D
  for f in $R/part*.enc; do openssl enc -d -aes-256-cbc -pbkdf2 -pass env:DATA_TOKEN -in $f > $D/$(basename $f .enc).tar.xz; done
  cp $J $D/; git config user.name bot; git config user.email bot@users.noreply.github.com; git add --sparse $D; git commit -qm "decisions $GITHUB_RUN_NUMBER [skip ci]"; for i in 1 2 3 4; do git push -q origin "HEAD:$BR" && break; sleep 5; git pull -q --rebase origin "$BR"; done; du -sh $D
fi
