#!/bin/bash
# leer.sh V    trains variant V of leer.json, tests it single dummy, and stores the net in the private repository
set -euo pipefail
export SDS=$PWD/robot/motor PATH=$HOME/venv/bin:$PATH RDD_MSOLVER_THREADS=4; V=$1
git clone -q --depth 1 -b bied "https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git" ~/boxes
cp ~/boxes/*.py ~/boxes/pair.pt robot/robot/bieding.py robot/robot/biednet_ben.npz bieden/; cd bieden
get() { python3 -c "import json; j=json.load(open('leer.json')); print($1)"; }
D=~/boxes/nets/$GITHUB_RUN_ID; mkdir -p $D; O=$(get "j['variants'][$V]")
[ -z "$(get "j.get('init','')")" ] || O="$O,init=$HOME/boxes/$(get "j.get('init','')")"
python3 -u rl.py train $(get "j['minutes']*60") net.pt "$O" 2>&1 | tee $D/$V.txt
python3 rl.py play net.pt $(get "*j['test']") out.pkl 2>&1 | tee -a $D/$V.txt
python3 -c "import torch; z=torch.load('net.pt'); z['net']={k: v.half() for k, v in z['net'].items()}; torch.save(z, '$D/$V.pt')"; xz -c out.pkl > $D/$V.pkl.xz
{ echo '```'; cat $D/$V.txt; echo '```'; } >> $GITHUB_STEP_SUMMARY
cd ~/boxes; git config user.name bot; git config user.email bot@users.noreply.github.com; git add nets; git commit -qm "learned $GITHUB_RUN_ID $V"
for i in $(seq 12); do git pull -q --rebase origin bied && git push -q origin bied && exit 0; sleep $((RANDOM % 15)); done; exit 1
