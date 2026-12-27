#!/bin/bash
# pidgin.sh play PART PARTS | store: our bidding robot against another one (github.com/hsperr/pidgin), settings in pidgin.json: branch (private, for the results), ref (full commit), from, boards, parts.
# The other program runs as another user, without network and unable to read this user's files; it is handed cards and calls through a pipe.
# Auctions leave the machine encrypted only; the log shows numbers
set -euo pipefail
export OMP_NUM_THREADS=1 PATH=$HOME/venv/bin:$PATH; R=$PWD; J=$R/bieden/pidgin.json; U="https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git"
get() { python3 -c "import json; print(json.load(open('$J'))['$1'])"; }
BR=$(get branch); mkdir -p ~/uit
if [ "$1" = play ]; then
  chmod 700 ~; REF=$(get ref); A=$(get from); B=$(get boards); Q=$(($3*4)); W=~/v; mkdir -p $W
  git clone -q --filter=blob:none --no-checkout "$U" ~/data; git -C ~/data fetch -q origin "$REF"; git -C ~/data archive "$REF" robot pidgin posttrain/m8 nets/51510287151/0.pt handover/files/bidding-robot/lezen/pidgin/g2.pt | tar x -C $W
  sudo install -m 644 $W/pidgin/pidserve.py /opt/other/serve.py
  export PIDGIN=/opt/other/pidgin PIDPY=/opt/other/venv/bin/python PIDSERVE=/opt/other/serve.py PIDWALL="sudo -n unshare -n setpriv --reuid=65534 --regid=65534 --clear-groups --no-new-privs env -i PATH=/usr/bin:/bin HOME=/tmp OMP_NUM_THREADS=1"
  # the wall is tested before the match: no files of ours, no network
  $PIDWALL ls "$HOME" >/dev/null 2>&1 && { echo "wall: files open"; exit 1; }; $PIDWALL $PIDPY -c "import socket; socket.create_connection(('1.1.1.1', 443), 3)" >/dev/null 2>&1 && { echo "wall: network open"; exit 1; }; $PIDWALL $PIDPY -c "print('wall holds')"
  T=$DATA_TOKEN; unset DATA_TOKEN; cd $W
  if [ "$2" = 0 ]; then python -W ignore pidgin/ask.py handover/files/bidding-robot/lezen/pidgin/g2.pt 500 2> ~/uit/check.err | grep -E '^same call [0-9]+ of [0-9]+$' || { echo "check failed"; grep -hoE '^[A-Za-z]+Error' ~/uit/check.err || true; }; python -W ignore pidgin/play.py ben pidgin $A $((A+B)) ~/uit/ben.000.pt > ~/uit/ben.log 2>&1 || echo "ben failed"; fi
  for w in 0 1 2 3; do k=$(($2*4+w)); python -W ignore pidgin/play.py v20 pidgin $((A+B*k/Q)) $((A+B*(k+1)/Q)) ~/uit/v20.$(printf %03d $k).pt > ~/uit/v20.$k.log 2>&1 & done; wait
  tail -qn 1 ~/uit/*.log | grep -E '^[0-9]+ [0-9]+ [0-9]+ s$' || echo failed; grep -hoE '^[A-Za-z]+Error' ~/uit/*.log | sort | uniq -c || true
  cd ~/uit; export DATA_TOKEN=$T; tar cz * | openssl enc -aes-256-cbc -pbkdf2 -pass env:DATA_TOKEN -out $R/part$2.enc
else
  cd ~/uit; for f in $R/part*.enc; do openssl enc -d -aes-256-cbc -pbkdf2 -pass env:DATA_TOKEN -in $f | tar xz; done
  git clone -q --filter=blob:none --single-branch -b "$BR" "$U" ~/data; cd ~/data; O=pidgin/run$GITHUB_RUN_NUMBER; mkdir -p $O; cp ~/uit/*.pt $J $O/; cat ~/uit/*.log | grep -v ' s$' > $O/errors.txt || true
  git config user.name bot; git config user.email bot@users.noreply.github.com; git add pidgin; git commit -qm "Match $GITHUB_RUN_NUMBER"; for i in 1 2 3; do git pull -q --rebase origin "$BR" && git push -q origin "$BR" && break; sleep 5; done; echo "$(ls $O/*.pt | wc -l) files stored"
fi
