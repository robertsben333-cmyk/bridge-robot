#!/bin/bash
# gh.sh play PART | count     one part of the match on a GitHub machine, or the report. Auctions leave the machine encrypted only.
set -euo pipefail
export SDS=$PWD/robot/motor PATH=$HOME/venv/bin:$PATH OMP_NUM_THREADS=1 RDD_MSOLVER_THREADS=1; R=$PWD
git clone -q --depth 1 -b bied "https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git" ~/boxes
cp ~/boxes/*.py ~/boxes/pair.pt robot/robot/bieding.py robot/robot/biednet_ben.npz bieden/; cd bieden; mkdir -p uit
get() { python3 -c "import json; j=json.load(open('job.json')); print($1)"; }
N=$(get "len(j['variants'])"); FROM=$(get "j['from']"); B=$(get "j['boards']")
KIND=$(get "j.get('kind','match')"); RUN="python3 match.py play"; [ $KIND = effort ] && RUN="python3 effort.py make"; [ $KIND = search ] && { cp ~/boxes/$(get "j['net']") net.pt; RUN="python3 zoek.py net.pt"; }
if [ "$1" = play ]; then
  for v in $(seq 0 $((N-1))); do
    O=$(get "j['variants'][$v]")
    for w in 0 1 2 3; do k=$(($2*4+w)); $RUN $((FROM+B*k/80)) $((FROM+B*(k+1)/80)) uit/v$v.$(printf %02d $k).pkl "$O" > uit/v$v.$k.log 2>&1 & done; wait
  done
  test "$(ls uit/*.pkl | wc -l)" = $((4*N)) || { grep -h Error uit/*.log; exit 1; }
  tar cz uit/*.pkl | openssl enc -aes-256-cbc -pbkdf2 -pass env:DATA_TOKEN -out $R/part$2.enc
else
  for f in $R/part*.enc; do openssl enc -d -aes-256-cbc -pbkdf2 -pass env:DATA_TOKEN -in $f | tar xz; done
  if [ $KIND = effort ]; then ~/venv/bin/pip install -q scikit-learn; python3 effort.py fit uit/*.pkl | tee report.txt; else
  { for v in $(seq 0 $((N-1))); do echo "variant '$(get "j['variants'][$v]")'"; python3 match.py score uit/v$v.*.pkl; [ $v = 0 ] || python3 match.py compare uit/v0.*.pkl -- uit/v$v.*.pkl; done; } | tee report.txt; fi
  { echo '```'; cat report.txt; echo '```'; } >> $GITHUB_STEP_SUMMARY
  cd ~/boxes; mkdir -p runs; tar cJf runs/$GITHUB_RUN_ID.tar.xz -C $R/bieden uit report.txt; git config user.name bot; git config user.email bot@users.noreply.github.com
  git add runs; git commit -qm "run $GITHUB_RUN_ID"; git pull -q --rebase --depth 50 origin bied; git push -q origin bied
fi
