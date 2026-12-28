#!/bin/bash
# run.sh play PART | store: ways of bidding compared on the same deals, settings in run.json. What comes out leaves the machine encrypted; the log shows numbers only.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PATH=$HOME/venv/bin:$PATH; R=$PWD; J=$R/meer/run.json; U="https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git"
get() { python3 -c "import json; j=json.load(open('$J')); print($1)"; }
BR=$(get "j['branch']"); OUT=$(get "j['out']")
if [ "$1" = play ]; then
  git clone -q --filter=blob:none --no-checkout --single-branch -b "$BR" "$U" ~/data; REF=$(get "j['ref']"); git -C ~/data fetch -q origin "$REF"; mkdir -p ~/r ~/t ~/uit
  git -C ~/data archive "$REF" robot nets/51510287151/0.pt nets/worth nets/pair posttrain/m8 | tar x -C ~/r; git -C ~/data archive HEAD combi/py keuzes-testen/meer | tar x -C ~/t; cp -r ~/t/combi/py ~/r/tafel; cp ~/t/keuzes-testen/meer/*.py ~/r/tafel/
  export APPDIR=~/r SOLO=1 SECS=$(get "j['secs']") N=$(get "j['n']") $(get "' '.join(f'{a}={b}' for a,b in j['env'].items()) or 'X_=1'")
  P=$(get "j['procs']")
  if [ "$(get "j.get('job', 'meet')")" = groot ]; then N_=$((P*$(get "j['parts']"))); for w in $(seq 0 $((P-1))); do k=$(($2*P+w)); (cd ~/r/tafel; ACC=$(get "j['acc']") python groot.py $(get "j['specs']") $k $N_ ~/uit/g$k.jl > ~/uit/$k.log 2>&1) & done; wait
  else for w in $(seq 0 $((P-1))); do k=$(($2*P+w)); a=$(( $(get "j['k0']") + k*1000 )); python ~/r/tafel/meet.py "$(get "j['ways']")" "$(get "j['specs']")" $a $((a+1000)) ~/uit/m$k.jl > ~/uit/$k.log 2>&1 & done; wait; fi
  grep -h '^groot' ~/uit/*.log | awk '{n[$2]+=$4; s[$2]+=$4*$5} END {for (w in n) print w, n[w], "deals", s[w]/n[w], "s"}' || true
  grep -hE '^(oud|nieuw|vol|tafel)' ~/uit/*.log | awk '{n[$1]+=$4; s[$1]+=$4*$5; f+=$7} END {for (w in n) print w, n[w], "deals", s[w]/n[w], "s"}' || true; grep -hoE '^[A-Za-z]+Error.{0,60}' ~/uit/*.log | sort | uniq -c || true
  cd ~/uit; tar c *.jl *.log | xz -T0 | openssl enc -aes-256-cbc -pbkdf2 -pass env:DATA_TOKEN -out $R/part$2.enc; ls -la $R/part$2.enc
else
  git clone -q --filter=blob:none --no-checkout --depth 1 --single-branch -b "$BR" "$U" ~/data; cd ~/data; git sparse-checkout set --no-cone "/$OUT/"; git checkout -q "$BR"; D=$OUT/$GITHUB_RUN_NUMBER; mkdir -p $D
  for f in $R/part*.enc; do openssl enc -d -aes-256-cbc -pbkdf2 -pass env:DATA_TOKEN -in $f > $D/$(basename $f .enc).tar.xz; done
  cp $J $D/; git config user.name bot; git config user.email bot@users.noreply.github.com; git add --sparse $D; git commit -qm "meer $GITHUB_RUN_NUMBER [skip ci]"; for i in 1 2 3 4; do git push -q origin "HEAD:$BR" && break; sleep 5; git pull -q --rebase origin "$BR"; done; du -sh $D
fi
