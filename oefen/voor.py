"""voor.py SLOT: ends with 0 when a job of another branch waits for this machine slot, so that this part gives way (it is made in a later run); with 1 when nobody waits or it can't be seen"""
import json, os, re, sys, urllib.request
R = os.environ['GITHUB_REPOSITORY']; me = os.environ['GITHUB_REF_NAME']
def get(p): return json.load(urllib.request.urlopen(urllib.request.Request(f'https://api.github.com/repos/{R}/{p}', headers={'Authorization': 'Bearer ' + os.environ['GH_TOKEN'], 'Accept': 'application/vnd.github+json'}), timeout=30))
try:
    seen = set()
    for st in ('in_progress', 'queued', 'pending'):
        for r in get(f'actions/runs?status={st}&per_page=50')['workflow_runs']:
            if r['head_branch'] == me or r['id'] in seen: continue
            seen.add(r['id'])
            for p in (1, 2):
                for j in get(f'actions/runs/{r["id"]}/jobs?per_page=100&page={p}')['jobs']:
                    m = re.search(r'\bon ([A-Z]-\d+)$', j['name'])
                    if m and m[1] == sys.argv[1] and j['status'] in ('queued', 'pending', 'waiting'): sys.exit(0)
except SystemExit: raise
except Exception as e: print('cannot look:', type(e).__name__)
sys.exit(1)
