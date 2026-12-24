#!/bin/bash
# grow.sh PART : positions to learn from (do = gather) or a test on numbered boards (do = test). Settings in grow.json. Rules and nets come from the private
# repository; the results leave the machine encrypted only, the log shows numbers
set -euo pipefail
export OMP_NUM_THREADS=1 PATH=$HOME/venv/bin:$PATH; R=$PWD; J=$R/bieden/grow.json; P=$1; U="https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git"
get() { python -c "import json; j=json.load(open('$J')); print($1)"; }
git clone -q --filter=blob:none --no-checkout "$U" ~/data; mkdir -p ~/v ~/uit; cd ~/data; git archive "$(get "j['ref']")" robot "$(get "j['net']")" $(get "' '.join(j.get('files', []))") | tar x -C ~/v; cd ~/v
E=$(get "' '.join(f'{a}={b}' for a,b in j['env'].items())"); NET=$(get "j['net']"); DO=$(get "j['do']"); A=$(get "j['from']"); N=$(get "j['boards']"); PARTS=$(get "j['parts']"); T=$GITHUB_RUN_NUMBER
for w in 0 1 2 3; do k=$((P*4+w))
  if [ "$DO" = gather ]; then a=$((A+k*N)); (env $E python -W ignore robot/gather.py $NET new $a $((a+N)) ~/uit/$k.pt > ~/uit/$k.log 2>&1 || true) &
  else (env $E python -W ignore robot/sectest.py $NET $((A+N*k/(PARTS*4))) $((A+N*(k+1)/(PARTS*4))) ~/uit/$k.pt $(get "' '.join(j['versions'])") > ~/uit/$k.log 2>&1; python -W ignore robot/realscore.py ~/uit/$k.pt >> ~/uit/$k.log 2>&1 || true) & fi
done; wait
grep -hoE '^[0-9]+ deals, [0-9]+ decisions, [0-9.]+ decisions/s' ~/uit/*.log | sort -n | tail -n 4 || true; grep -hoE '^[A-Za-z]+Error' ~/uit/*.log || true; ls ~/uit/*.pt > /dev/null; xz -9 ~/uit/*.pt; ls -l ~/uit | awk '{print $5}'
cd ~/data; git show "$(get "j['ref']")":proef/key.txt > ~/key; tar c -C ~/uit . | openssl enc -aes-256-cbc -pbkdf2 -pass file:$HOME/key -out $R/grow$P.enc
