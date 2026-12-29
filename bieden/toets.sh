#!/bin/bash
# toets.sh play PART | count: variants of the bidding robot against BEN, settings in toets.json:
#   {"branch": .., "net": .., "from": .., "boards": .., "variants": [{"name": .., "ref": full commit (any branch) or "", "env": {..}}]}
# Rules and nets come from the private repository. Auctions leave the machine encrypted only; the log shows numbers.
set -euo pipefail
export OMP_NUM_THREADS=1 PATH=$HOME/venv/bin:$PATH; R=$PWD; J=$R/bieden/toets.json; U="https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git"
get() { python -c "import json; j=json.load(open('$J')); print($1)"; }
BR=$(get "j['branch']"); git clone -q --filter=blob:none --single-branch -b "$BR" "$U" ~/data; N=$(get "len(j['variants'])"); A=$(get "j['from']"); B=$(get "j['boards']"); mkdir -p ~/uit; Q=$(( ${PARTS:-20} * 4 ))
if [ "$1" = play ]; then
  for v in $(seq 0 $((N-1))); do
    NAME=$(get "j['variants'][$v]['name']"); REF=$(get "j['variants'][$v].get('ref') or 'HEAD'"); E=$(get "' '.join(f'{a}={b}' for a,b in j['variants'][$v].get('env',{}).items())"); W=~/v$v; mkdir -p $W; [ "$REF" = HEAD ] || git -C ~/data cat-file -e "$REF^{commit}" 2>/dev/null || git -C ~/data fetch -q origin "$REF"; git -C ~/data archive "$REF" robot $(git -C ~/data ls-tree -d --name-only "$REF" posttrain/m7 posttrain/m8 systems) | tar x -C $W
    # pieces of about 40 boards, each in its own process: against other systems the memory grows. Every piece must be there, else the part fails
    P=$(( (B/Q + 39) / 40 )); for w in 0 1 2 3; do k=$(($2*4+w)); (for p in $(seq 0 $((P-1))); do a=$((A+B*k/Q+40*p)); b=$((a+40)); e=$((A+B*(k+1)/Q)); [ $b -gt $e ] && b=$e; f=~/uit/$NAME.$(printf %03d.%d $k $p); env $E python $W/robot/toets.py ~/data/$(get "j['net']") $a $b $f.pt > $f.log 2>&1 || echo $p > ~/bad.$v.$k; done) & done; wait
    tail -qn 1 ~/uit/$NAME.*.log | grep -E '^[0-9]+ [0-9]+ [0-9]+ s$' || true
    if ls ~/bad.$v.* >/dev/null 2>&1; then echo "$NAME failed"; grep -hoE '^[A-Za-z]+Error' ~/uit/$NAME.*.log | sort | uniq -c || true; exit 1; fi
  done
  cd ~/uit; tar cz * | openssl enc -aes-256-cbc -pbkdf2 -pass env:DATA_TOKEN -out $R/part$2.enc
else
  cd ~/uit; for f in $R/part*.enc; do openssl enc -d -aes-256-cbc -pbkdf2 -pass env:DATA_TOKEN -in $f | tar xz; done
  python ~/data/robot/duel.py -d ~/uit $(get "' '.join(v['name'] for v in j['variants'])") 2>&1 | tee report.txt; { echo '```'; cat report.txt; echo '```'; } >> $GITHUB_STEP_SUMMARY; cat *.log | grep -v ' s$' > errors.txt || true; rm -f *.log
  cd ~/data; git checkout -q "$BR"; mkdir -p toets/$GITHUB_RUN_NUMBER; cp ~/uit/* $J toets/$GITHUB_RUN_NUMBER/; git config user.name bot; git config user.email bot@users.noreply.github.com
  git add toets; git commit -qm "test $GITHUB_RUN_NUMBER"; for i in 1 2 3; do git pull -q --rebase origin "$BR" && git push -q origin "$BR" && break; sleep 5; done
fi
