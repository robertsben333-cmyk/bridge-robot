#!/bin/bash
# only shows the code of the other robot; nothing of it is run
set -euo pipefail
git init -q ~/pidgin; cd ~/pidgin; git fetch -q --depth 1 https://github.com/hsperr/pidgin 332715393f4a32c99bbcdfcedb1c75f9c0b72847; git checkout -q FETCH_HEAD
echo "=== odd things"; git grep -nE 'subprocess|os\.system|popen|eval\(|exec\(|urllib|requests\.|socket|pickle|torch\.load|allow_pickle|base64|environ' -- '*.py' '*.sh' | cut -c1-180
for f in server/requirements.txt server/models/teams.json server/models/models.json scripts/pidgin.py scripts/generate_auctions.py server/emergent/engine.py server/emergent/bidbots.py training/fourseat/model.py training/fourseat/state.py training/bridge/calls.py training/bridge/auction.py training/contract/model.py training/__init__.py training/fourseat/__init__.py training/bridge/__init__.py server/emergent/__init__.py docs/pidgin_v4.md docs/results.md; do echo "=== $f"; cat $f; done
