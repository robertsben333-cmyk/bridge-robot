"""plan.py: the parts of run.json that are not stored yet, the slam parts first and then the bidding decisions, each with a machine slot. Reads the names of what is stored from standard input"""
import json, sys
j = json.load(open('oefen/run.json')); have = set(sys.stdin.read().split()); S = j['slots']
W = [(k, p) for k in ('slem', 'beslis') for p in range(j[k]['parts']) if f'{k}-{p}.tar.xz' not in have and [k, p] in j.get('only', [[k, p]])]
print(len(W), 'to do', file=sys.stderr); print(f'any={len(W)}'); print('matrix=' + json.dumps({'include': [{'kind': k, 'part': p, 'slot': S[i % len(S)]} for i, (k, p) in enumerate(W)]}))
