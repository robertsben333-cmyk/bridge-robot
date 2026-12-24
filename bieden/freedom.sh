#!/bin/bash
# freedom.sh play PART | count     what is there to win by leaving the system call? (freedom.py), settings in freedom.json
set -euo pipefail
export SDS=$PWD/robot/motor PATH=$HOME/venv/bin:$PATH OMP_NUM_THREADS=1; R=$PWD
git clone -q --depth 1 -b bied "https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git" ~/boxes
cp ~/boxes/*.py ~/boxes/pair.pt robot/robot/bieding.py robot/robot/biednet_ben.npz bieden/; cd bieden; mkdir -p uit
get() { python3 -c "import json; j=json.load(open('freedom.json')); print($1)"; }
if [ "$1" = play ]; then
  cp ~/boxes/$(get "j['net']") net.pt; F=$(get "j['from']"); B=$(get "j['boards']"); T=$(get "j['seconds']")
  for w in 0 1 2 3; do k=$(($2*4+w)); timeout $T python3 freedom.py net.pt $((F+B*k/80)) $((F+B*(k+1)/80)) uit/$(printf %02d $k).pkl > uit/$k.log 2>&1 & done; wait || true
  test "$(ls uit/*.pkl | wc -l)" -ge 1 || { grep -h Error uit/*.log; exit 1; }
  tar cz uit/*.pkl | openssl enc -aes-256-cbc -pbkdf2 -pass env:DATA_TOKEN -out $R/part$2.enc
else
  for f in $R/part*.enc; do openssl enc -d -aes-256-cbc -pbkdf2 -pass env:DATA_TOKEN -in $f | tar xz; done
  cd ~/boxes; mkdir -p runs; tar cJf runs/$GITHUB_RUN_ID.tar.xz -C $R/bieden uit; git config user.name bot; git config user.email bot@users.noreply.github.com
  git add runs; git commit -qm "freedom $GITHUB_RUN_ID"; git pull -q --rebase --depth 50 origin bied; git push -q origin bied
fi
