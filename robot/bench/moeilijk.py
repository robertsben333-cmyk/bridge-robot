"""Kies de beslissingen waar iets te winnen valt: python -m bench.moeilijk MAP VARIANT.. -> MAP/hard.json
Criterium: verwacht verlies volgens de eigen trekking boven nul bij minstens een variant (niet het echte verlies, dat zou de
vergelijking scheef maken). Zo'n 30% van de beslissingen, goed voor ruim 90% van het verlies."""
import json, os, sys
import numpy as np
from bench.bank import laad
from bench.stem import rijen
if __name__ == '__main__':
    m = sys.argv[1]; H = set()
    for v in sys.argv[2:]:
        for q in rijen(laad(m, v)):
            k = int(np.argmax(q['vk'] + q['du'] + .04 * q['hum']))
            if (q['sd'].max(0) - q['sd'][k]) @ q['w'] > 1e-3 or q['p'] == 0: H.add((int(q['i']), int(q['p'])))
    json.dump(sorted(H), open(os.path.join(m, 'hard.json'), 'w')); print(len(H), 'beslissingen op', len({i for i, _ in H}), 'spellen')
