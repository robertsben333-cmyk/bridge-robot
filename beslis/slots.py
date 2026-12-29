"""the matrix of a run: the parts of run.json after each other on the slots `from` to `from` + `slots` - 1. Look first that nobody else holds those"""
import json
j = json.load(open('beslis/run.json')); print('matrix=' + json.dumps({'include': [{'part': p, 'slot': f'A-{j["from"] + p % j["slots"]}'} for p in range(j['parts'])]}))
