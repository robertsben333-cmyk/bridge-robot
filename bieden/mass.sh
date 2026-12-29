#!/bin/bash
# mass.sh prepare | list | play BLOCK SEED: bids blocks of boards and keeps them in releases of the private repository. Settings in mass.json; the public log shows numbers only
set -euo pipefail
export OMP_NUM_THREADS=1 PATH=$HOME/venv/bin:$PATH; R=$PWD; J=$R/bieden/mass.json; API=https://api.github.com/repos/robertsben333-cmyk/bridge-robot-data
get() { python3 -c "import json; j=json.load(open('$J')); print($1)"; }
api() { curl -sS --fail-with-body -H "Authorization: Bearer $DATA_TOKEN" -H "Accept: application/vnd.github+json" "$@"; }
TAGS=$(get "' '.join(sorted({f'v2.2-boards-{n // 100}' for n in j['blocks']}))"); rid() { api "$API/releases/tags/$TAG" 2>/dev/null | python3 -c "import json,sys; print(json.load(sys.stdin)['id'])" 2>/dev/null; }
if [ "$1" = prepare ]; then      # the release that the files go to, once
  for TAG in $TAGS; do
    rid >/dev/null || api -X POST "$API/releases" -d "{\"tag_name\": \"$TAG\", \"target_commitish\": \"$(get "j['commit']")\", \"name\": \"$TAG\", \"body\": \"Boards bid by v2.2bidding, see mass/README.md on claude/project-thread-aafezi\", \"prerelease\": true, \"make_latest\": \"false\"}" >/dev/null || { echo "no release"; exit 1; }
  done; echo "releases ready"
elif [ "$1" = list ]; then      # blocks and seeds that are not stored yet
  for TAG in $TAGS; do I=$(rid); for p in 1 2; do api "$API/releases/$I/assets?per_page=100&page=$p"; done; done | python3 -c "
import json,sys; s=sys.stdin.read(); d=json.JSONDecoder(); have=set(); i=0
while i<len(s.rstrip()):
    x,i=d.raw_decode(s,i); have|={a['name'] for a in x if a['state']=='uploaded'}
    while i<len(s) and s[i].isspace(): i+=1
j=json.load(open('$J')); B=j['blocks']; W=[(n,0) for n in B]+[(n,1) for n in B if n%100==50]
L=set(j.get('long',[])); print(json.dumps([[n,q,55 if n in L else 28] for n,q in W if f'b{n}'+('-seed1' if q else '')+'.jsonl.gz' not in have]))"
else
  N=$2; S=$3; TAG=v2.2-boards-$((N/100)); NAME=b$N$([ "$S" = 0 ] || echo "-seed$S").jsonl.gz; C=$(get "j['commit']"); BOT=$(get "j['robot']"); U="https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git"
  I=$(rid); for p in 1 2; do api "$API/releases/$I/assets?per_page=100&page=$p" | grep -c "\"name\": *\"$NAME\"" >/dev/null && { echo "stored already"; exit 0; }; done
  git init -q ~/d; cd ~/d; git remote add origin "$U"; git fetch -q --depth 1 --filter=blob:none origin "$C"; mkdir ~/v ~/out; git archive FETCH_HEAD robot main mass models.json posttrain/m8 nets/51510287151 systems | tar x -C ~/v
  T=$(git rev-parse FETCH_HEAD:robot FETCH_HEAD:posttrain/m8); git fetch -q --depth 1 --filter=blob:none origin "$BOT"; [ "$T" = "$(git rev-parse FETCH_HEAD:robot FETCH_HEAD:posttrain/m8)" ] || { echo "not the released robot"; exit 1; }
  M=~/m; git init -q ~/br; git -C ~/br remote add origin https://github.com/robertsben333-cmyk/bridge-robot.git; git -C ~/br fetch -q origin claude/project-thread-h1jyg7; mkdir $M; git -C ~/br archive 1fc7214 robot/motor | tar x -C $M --strip-components=2
  git init -q ~/s; git -C ~/s remote add origin "$U"; git -C ~/s sparse-checkout set --no-cone /rdd/data/ '/weights/*v10_3*' /weights/model_vkaart_v4.pt /weights/vkaart.json; git -C ~/s fetch -q --depth 1 --filter=blob:none origin 2b1084821b1e0d460d333316af88f4b66712676d; git -C ~/s checkout -q FETCH_HEAD
  mkdir -p $M/rdd/data $M/weights; cp -r ~/s/rdd/data/. $M/rdd/data/; cp ~/s/weights/* $M/weights/; cp ~/v/models.json $M/weights/
  A=$(get "j['from'] + j['size'] * $N"); K=$(get "j.get('boards', j['size'])"); OPP=$(python3 ~/v/mass/kind.py $N)
  echo "{\"a\": $A, \"b\": $((A+K)), \"block\": $N, \"held\": $([ $((N%10)) = 9 ] && echo true || echo false), \"commit\": \"$BOT\", \"tools\": \"$C\"}" > ~/out/meta.json; cd ~/v
  Z=$([ $OPP = ben ] || [ $OPP = own ] && echo 4 || echo 20); export A K Z OPP S; bad=0      # against other systems in short pieces: there the memory grows
  seq 0 $((Z-1)) | xargs -P 4 -I{} bash -c 'w={}; python -W ignore mass/bid.py $((A+K*w/Z)) $((A+K*(w+1)/Z)) ~/out/$w.pkl $OPP $S > ~/out/$w.log 2>&1' || bad=1
  [ $bad = 0 ] || { echo "bidding failed"; grep -hoE '^[A-Za-z]+Error' ~/out/*.log || true; exit 1; }
  python -W ignore mass/post.py $M ~/out/$NAME ~/out/meta.json ~/out/*.pkl > ~/out/post.log 2>&1 || { echo "results failed"; grep -hoE '^[A-Za-z]+Error' ~/out/post.log || true; exit 1; }
  echo "$OPP $(tail -n 1 ~/out/post.log | grep -E '^[0-9]+ boards')"; I=$(rid)
  for i in 1 2 3 4 5; do api -X POST -H "Content-Type: application/gzip" --data-binary @$HOME/out/$NAME "https://uploads.github.com/repos/robertsben333-cmyk/bridge-robot-data/releases/$I/assets?name=$NAME" >/dev/null 2>&1 && { echo stored; exit 0; }; sleep $((20 * i)); done; echo "not stored"; exit 1
fi
