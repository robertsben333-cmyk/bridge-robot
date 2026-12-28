#!/bin/bash
# kcpu.sh launch | collect SLOT..   a CPU batch (kcpu.json) on private Kaggle notebooks bridge-cpu-0..4, see KAGGLE-CPU.md. Public log: numbers and states only, never output of the work itself
set -euo pipefail
R=$PWD; J=$R/bieden/kcpu.json; MAX=5; pip install -q kaggle 2>&1 | grep -i error || true
get() { python3 -c "import json; j=json.load(open('$J')); print($1)"; }
mkdir -p ~/.kaggle; python3 -c "import os,re; m=re.search(r'KGAT_[0-9A-Za-z]+', os.environ['KAGGLE_API_TOKEN']); open(os.path.expanduser('~/.kaggle/access_token'),'w').write(m[0])"; unset KAGGLE_API_TOKEN; chmod 600 ~/.kaggle/*
python3 -c "import kaggle; k=kaggle.api; k.authenticate(); open('/tmp/u','w').write(k.config_values['username'])"; U=$(cat /tmp/u); echo "::add-mask::$U"; hide() { sed "s/$U/user/g"; }
state() { kaggle kernels status "$U/bridge-cpu-$1" 2>&1 || true; }
busy() { grep -qiE 'running|queued|50[0-9]|429|timed|connection'; }
NAME=$(get "j['job']"); [[ "$NAME" =~ ^[a-z0-9-]+$ ]] || { echo "job name: small letters, digits and - only"; exit 1; }
STAMP=$GITHUB_RUN_ID; git config --global user.name bot; git config --global user.email bot@users.noreply.github.com
URL="https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git"
seen() { curl -s -o /dev/null -w '%{http_code}' "https://www.kaggle.com/api/v1/$1"; }      # what somebody without our key sees: 200 = public
closed() { bad=0; echo "control, a public dataset: $(seen datasets/view/uciml/iris)"; for x in $(kaggle datasets list --mine --csv 2>/dev/null | tail -n +2 | cut -d, -f1 | tr -d '"' | grep "^$U/" || true); do c=$(seen "datasets/view/$x"); n=$((${n:-0}+1)); [ "$c" != 200 ] || { bad=1; echo "public dataset"; }; done
  for x in $(kaggle kernels list --mine --page-size 100 --csv 2>/dev/null | tail -n +2 | cut -d, -f1 | tr -d '"' | grep "^$U/" || true); do c=$(seen "kernels/pull?userName=$U&kernelSlug=${x#*/}"); n=$((n+1)); [ "$c" != 200 ] || { bad=1; echo "public notebook"; }; done; echo "$n datasets and notebooks looked at"; [ $bad = 0 ] || { echo "SOMETHING IS PUBLIC"; return 1; }; }
if [ "$1" = launch ]; then
  if [ "$(get "j.get('check', False)")" = True ]; then closed; exit; fi
  WANT=$(get "min(int(j.get('sessions',$MAX)),$MAX)"); FREE=()
  for try in $(seq 300); do      # sessions that work are never stopped: wait for a free one
    FREE=(); for k in $(seq 0 $((MAX-1))); do state $k | busy || FREE+=($k); done; [ ${#FREE[@]} -ge $(get "$WANT if j.get('all') else 1") ] && break; [ $((try % 15)) = 1 ] && echo "$(date -u +%H:%M) all sessions are working"; sleep 60; done
  [ ${#FREE[@]} -gt 0 ] || { echo "no free session"; exit 1; }
  FREE=("${FREE[@]:0:$WANT}"); D=~/ds; mkdir -p $D ~/b/wheels; git clone -q --filter=blob:none --no-checkout "$URL" ~/data
  python3 - "$J" <<'P'            # every tree: its own commit and paths
import json, subprocess, os, sys, shlex
j = json.load(open(sys.argv[1])); h = os.path.expanduser('~')
for n, t in j['trees'].items():
    t = {'ref': t} if isinstance(t, str) else t; ref = t['ref']; w = f'{h}/b/{n}'; os.makedirs(w); g = ['git', '-C', h + '/data']; assert not any('exam' in p for p in t.get('paths', [])), 'exam boards stay at home'
    subprocess.run(g + ['fetch', '-q', 'origin', ref], check=True); P = t.get('paths') or ['robot', 'main', 'posttrain', 'nets/51510287151/0.pt', 'toets/box', 'pairtest']
    have = [p for p in P if subprocess.run(g + ['cat-file', '-e', 'FETCH_HEAD:' + p], stderr=subprocess.DEVNULL).returncode == 0]
    subprocess.run(' '.join(map(shlex.quote, g + ['archive', 'FETCH_HEAD', *have])) + f' | tar x --exclude="exam*.json" -C {shlex.quote(w)}', shell=True, check=True); print('tree', n, 'ready')
P
  if [ "$(get "j.get('motor', False)")" = True ]; then      # the Single Dummy Solver next to the trees, as {root}/motor: public code, private models
    git init -q ~/br; git -C ~/br remote add origin https://github.com/robertsben333-cmyk/bridge-robot.git; git -C ~/br fetch -q origin claude/project-thread-h1jyg7; mkdir -p ~/b/motor; git -C ~/br archive 1fc7214 robot/motor | tar x -C ~/b/motor --strip-components=2
    git -C ~/data fetch -q origin 2b1084821b1e0d460d333316af88f4b66712676d; git -C ~/data archive FETCH_HEAD rdd/data weights/model_v10_3.pt weights/checks_v10_3.json weights/level_v10_3.json weights/model_vkaart_v4.pt weights/vkaart.json | tar x -C ~/b/motor; cp ~/b/v/models.json ~/b/motor/weights/
  fi
  for v in 310 311 312 313; do pip download -q --no-deps --only-binary=:all: --python-version $v --platform manylinux2014_x86_64 --platform manylinux_2_28_x86_64 --platform manylinux_2_17_x86_64 -d ~/b/wheels endplay lightgbm >/dev/null 2>&1 || true; done
  tar czf $D/work.bin -C ~/b .; cp "$J" $D/job.json; echo $STAMP > $D/stamp.txt; DS=$U/bridge-cpu-data-${FREE[0]}
  echo "{\"title\": \"bridge-cpu-data-${FREE[0]}\", \"id\": \"$DS\", \"licenses\": [{\"name\": \"other\"}]}" > $D/dataset-metadata.json
  if kaggle datasets status $DS >/dev/null 2>&1; then kaggle datasets version -p $D -m "$STAMP" -q >/dev/null; else kaggle datasets create -p $D -q >/dev/null; fi      # create makes it private: never pass --public
  sleep 45; for i in $(seq 20); do [ "$(kaggle datasets status $DS 2>/dev/null)" = ready ] && break; sleep 10; done; sleep 20
  i=0; for k in "${FREE[@]}"; do
    W=~/kn$k; mkdir -p $W; sed "s/STAMP/$STAMP/; s/MINE/$i/; s/SESSIONS/${#FREE[@]}/" $R/bieden/kcpu_kernel.py > $W/run.py; i=$((i+1))
    echo "{\"id\": \"$U/bridge-cpu-$k\", \"title\": \"bridge-cpu-$k\", \"code_file\": \"run.py\", \"language\": \"python\", \"kernel_type\": \"script\", \"is_private\": true, \"enable_gpu\": false, \"enable_internet\": false, \"dataset_sources\": [\"$DS\"], \"competition_sources\": [], \"kernel_sources\": []}" > $W/kernel-metadata.json
    kaggle kernels push -p $W 2>&1 | hide; sleep 3
  done
  echo "slots=${FREE[*]}" >> $GITHUB_OUTPUT; sleep 60; for k in "${FREE[@]}"; do state $k | hide; done
  closed      # everything on Kaggle must be private
else
  shift; mkdir -p ~/o; bad=0
  for k in "$@"; do
    while state $k | busy; do sleep 60; done; state $k | hide; mkdir -p ~/o$k; kaggle kernels output "$U/bridge-cpu-$k" -p ~/o$k >/dev/null 2>&1 || true
    grep -hoE 'cores [0-9]+|parts [0-9]+ done, [0-9]+ failed, [0-9]+ left, [0-9]+ s|dataset not ready|[A-Za-z]+Error' ~/o$k/*.log | sort | uniq -c | head -9 || true
    if [ "$(cat ~/o$k/stamp.txt 2>/dev/null)" = "$STAMP" ] && [ -f ~/o$k/out.tgz ]; then tar xzf ~/o$k/out.tgz -C ~/o; else echo "session $k: no results of this run"; bad=1; fi
  done
  [ -n "$(ls ~/o)" ] || exit 1
  TAG=$(get "j.get('release', '')")
  if [ -n "$TAG" ]; then      # big files go to a release of the private repository, not to git
    A=https://api.github.com/repos/robertsben333-cmyk/bridge-robot-data; api() { curl -sS --fail-with-body -H "Authorization: Bearer $DATA_TOKEN" "$@"; }; rid() { api "$A/releases/tags/$TAG" 2>/dev/null | python3 -c "import json,sys; print(json.load(sys.stdin)['id'])" 2>/dev/null; }
    I=$(rid) || { api -X POST "$A/releases" -d "{\"tag_name\": \"$TAG\", \"target_commitish\": \"$(get "j['trees']['v']['ref']")\", \"name\": \"$TAG\", \"body\": \"Boards bid by v2.2bidding, see mass/README.md on claude/project-thread-aafezi\", \"prerelease\": true, \"make_latest\": \"false\"}" >/dev/null; I=$(rid); }
    n=0; for f in ~/o/b*.jsonl.gz; do for i in 1 2 3 4; do api -X POST -H "Content-Type: application/gzip" --data-binary @"$f" "https://uploads.github.com/repos/robertsben333-cmyk/bridge-robot-data/releases/$I/assets?name=$(basename "$f")" >/dev/null 2>&1 && { n=$((n+1)); break; }; sleep $((15 * i)); done; done
    grep -hoE '^[0-9]+ boards .*' ~/o/part*.log | sed 's/ IMP.*//' | head -4 || true; echo "$n of $(ls ~/o/b*.jsonl.gz | wc -l) files stored"; [ $n = "$(ls ~/o/b*.jsonl.gz | wc -l)" ] && exit $bad; exit 1
  fi
  ST=$(get "j['store']"); git clone -q --filter=blob:none --depth 1 -b "$ST" "$URL" ~/data; cd ~/data; O=kaggle/$NAME; mkdir -p "$O"; cp -r ~/o/. "$O/"; cp "$J" "$O/kcpu.json"; git add kaggle; git commit -qm "Kaggle CPU batch $NAME"
  for i in 1 2 3 4 5; do git pull -q --rebase origin "$ST" && git push -q origin "$ST" && exit $bad; sleep $((RANDOM % 20)); done; exit 1
fi
