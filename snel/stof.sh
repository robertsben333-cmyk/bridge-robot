#!/bin/bash
# stof.sh prepare | play PART: works stored blocks out to learning material and keeps it in a release of the private repository. Settings in stof.json; the public log shows numbers only
set -euo pipefail
export OMP_NUM_THREADS=1 PATH=$HOME/venv/bin:$PATH; J=$PWD/snel/stof.json; API=https://api.github.com/repos/robertsben333-cmyk/bridge-robot-data; U="https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git"
get() { python3 -c "import json; j=json.load(open('$J')); print($1)"; }
api() { curl -sS --fail-with-body -H "Authorization: Bearer $DATA_TOKEN" "$@"; }
rid() { api "$API/releases/tags/$1" 2>/dev/null | python3 -c "import json,sys; print(json.load(sys.stdin)['id'])" 2>/dev/null; }
TAG=$(get "j['tag']"); BOT=$(get "j['robot']")
if [ "$1" = prepare ]; then
  rid $TAG >/dev/null || api -X POST "$API/releases" -d "{\"tag_name\": \"$TAG\", \"target_commitish\": \"$BOT\", \"name\": \"$TAG\", \"body\": \"Learning material of the fast bidder, student/README.md on claude/project-thread-kab5zh. May go when the training is done\", \"prerelease\": true, \"make_latest\": \"false\"}" >/dev/null || { echo "no release"; exit 1; }; echo ready >&2
  git init -q ~/d; git -C ~/d fetch -q --depth 1 --filter=blob:none "$U" "claude/project-thread-kab5zh"; N=$(git -C ~/d show FETCH_HEAD:student/todo5 2>/dev/null | wc -l) || true
  python3 -c "import json; j=json.load(open('$J')); P=-(-$N//j['size']); print('matrix='+json.dumps({'include':[dict(part=p,slot=f\"E-{p%j['slots']}\") for p in range(P)]}))"
else
  NAME=part$2.tar; I=$(rid $TAG); for p in 1 2; do api "$API/releases/$I/assets?per_page=100&page=$p" | grep -c "\"name\": *\"$NAME\"" >/dev/null && { echo "stored already"; exit 0; }; done
  git init -q ~/d; cd ~/d; git remote add origin "$U"; git config remote.origin.promisor true; git config remote.origin.partialclonefilter blob:none; mkdir -p ~/v ~/s ~/b ~/out
  git fetch -q --depth 1 --filter=blob:none origin claude/project-thread-kab5zh; git archive FETCH_HEAD student | tar x -C ~/s
  git fetch -q --depth 1 --filter=blob:none origin "$BOT"; git archive FETCH_HEAD robot nets posttrain/m8 models.json systems | tar x -C ~/v
  L=$(awk -v p=$2 -v s=$(get "j['size']") 'NR>p*s && NR<=(p+1)*s' ~/s/student/todo5 | grep -v seed)
  for n in $L; do R=$(rid v2.2-boards-$((n/100))); for p in 1 2; do api "$API/releases/$R/assets?per_page=100&page=$p"; done | python3 -c "
import sys,json; s=sys.stdin.read(); d=json.JSONDecoder(); i=0
while i<len(s.rstrip()):
    x,i=d.raw_decode(s,i); [print(a['id']) for a in x if a['name']=='b$n.jsonl.gz']
    while i<len(s) and s[i].isspace(): i+=1" | head -1 | { read a; curl -sSL --fail --retry 4 -H "Authorization: Bearer $DATA_TOKEN" -H "Accept: application/octet-stream" "$API/releases/assets/$a" -o ~/b/b$n.jsonl.gz; }; done
  export ROBOT=$HOME/v/robot; cd ~/s/student; printf '%s\n' $L | xargs -P 4 -I{} bash -c 'PIECES=1 python -W ignore net/blocks.py ~/b/b{}.jsonl.gz ~/out/b{}.npz > ~/out/{}.log 2>&1' || { grep -hoE '^[A-Za-z]+Error' ~/out/*.log | sort | uniq -c; }
  cd ~/out; tail -qn 1 *.log | awk '/boards/{n++; k+=$(NF-5)} END{print n" blocks"}'; rm -f *.p[0-9]*.npz *.part.npz; ls *.npz >/dev/null; tar cf ~/$NAME b*.npz; I=$(rid $TAG)
  for i in 1 2 3 4 5; do api -X POST -H "Content-Type: application/x-tar" --data-binary @$HOME/$NAME "https://uploads.github.com/repos/robertsben333-cmyk/bridge-robot-data/releases/$I/assets?name=$NAME" >/dev/null 2>&1 && { echo stored; exit 0; }; sleep $((20 * i)); done; echo "not stored"; exit 1
fi
