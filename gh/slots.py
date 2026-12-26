"""slots.py PROJECT PARTS [OWN]: the matrix for a run, with a machine slot for every part.
Two projects, A and B, share the 20 machines. Each owns OWN slots (10): A-0..A-9 and B-0..B-9. A slot is a concurrency group, so two jobs
never hold the same slot. The parts are spread over the project's own slots; when nothing of the other project runs or waits, also over the
slots of the other one. Needs GH_TOKEN with actions: read."""
import json, os, re, sys, urllib.request
me, parts, own = sys.argv[1].upper(), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 10
assert me in ('A', 'B'); other = 'AB'[me == 'A']; R = os.environ['GITHUB_REPOSITORY']; mine = os.environ.get('GITHUB_RUN_ID')

def get(path):
    q = urllib.request.Request(f'https://api.github.com/repos/{R}/{path}', headers={'Authorization': 'Bearer ' + os.environ['GH_TOKEN'], 'Accept': 'application/vnd.github+json'})
    return json.load(urllib.request.urlopen(q, timeout=30))

def busy():
    """does anything run or wait that is not ours? A run without slots counts as the other project's"""
    for st in ('in_progress', 'queued', 'pending', 'waiting'):
        for r in get(f'actions/runs?status={st}&per_page=50')['workflow_runs']:
            if str(r['id']) == mine: continue
            names = [j['name'] for j in get(f'actions/runs/{r["id"]}/jobs?per_page=100')['jobs']]
            if not any(re.search(rf'\b{me}-run\b', n) for n in names): print('busy:', r['head_branch'], file=sys.stderr); return True
    return False

try: b = busy()
except Exception as e: print('cannot look, no borrowing:', type(e).__name__, file=sys.stderr); b = True
slots = [f'{me}-{i}' for i in range(own)] + ([] if b else [f'{other}-{i}' for i in range(own)])
print(json.dumps({'include': [{'part': p, 'slot': slots[p % len(slots)]} for p in range(parts)]}))
