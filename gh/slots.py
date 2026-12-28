"""slots.py PROJECT PARTS [OWN]: the matrix for a run, with a machine slot for every part.
Two projects, A and B, share the 20 machines. Each owns OWN slots (10): A-0..A-9 and B-0..B-9. A slot is a concurrency group, so two jobs
never hold the same slot. The parts are spread over the project's own slots; when nothing of the other project runs or waits, also over the
slots of the other one. Each part goes to the slot with the shortest queue. Needs GH_TOKEN with actions: read."""
import json, os, re, sys, urllib.request
me, parts, own = sys.argv[1].upper(), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 10
assert me in ('A', 'B'); other = 'AB'[me == 'A']; R = os.environ['GITHUB_REPOSITORY']; mine = os.environ.get('GITHUB_RUN_ID')

def get(path):
    q = urllib.request.Request(f'https://api.github.com/repos/{R}/{path}', headers={'Authorization': 'Bearer ' + os.environ['GH_TOKEN'], 'Accept': 'application/vnd.github+json'})
    return json.load(urllib.request.urlopen(q, timeout=30))

def load():
    """jobs that run or wait per slot, and whether anything runs that is not ours. A run without slots counts as the other project's"""
    n, foreign = {}, False
    for st in ('in_progress', 'queued', 'pending', 'waiting'):
        for r in get(f'actions/runs?status={st}&per_page=50')['workflow_runs']:
            if str(r['id']) == mine: continue
            J = [j for p in range(1, 4) for j in get(f'actions/runs/{r["id"]}/jobs?per_page=100&page={p}')['jobs']]
            if (r['name'] or '').startswith('CPU batch on Kaggle') or 'kcpu' in (r.get('path') or ''): continue      # works on Kaggle, only waits here
            if not any(re.search(rf'\b{me}-run\b', j['name']) for j in J): print('busy:', r['head_branch'], file=sys.stderr); foreign = True
            for j in J:
                m = re.search(r'\bon ([AB]-\d+)$', j['name'])
                if m and j['status'] != 'completed': n[m[1]] = n.get(m[1], 0) + 1
    return n, foreign

try: n, b = load()
except Exception as e: print('cannot look, no borrowing:', type(e).__name__, file=sys.stderr); n, b = {}, True
slots = [f'{me}-{i}' for i in range(own)] + ([] if b or os.environ.get('NOBORROW') else [f'{other}-{i}' for i in range(own)]); out = []
for p in range(parts): s = min(slots, key=lambda x: n.get(x, 0)); n[s] = n.get(s, 0) + 1; out.append({'part': p, 'slot': s})      # every part to the slot with the shortest queue
print(json.dumps({'include': out}))
