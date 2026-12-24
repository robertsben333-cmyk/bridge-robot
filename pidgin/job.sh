#!/bin/bash
# only shows the code of the other robot; nothing of it is run
set -euo pipefail
git clone -q --depth 1 https://github.com/hsperr/pidgin ~/pidgin; cd ~/pidgin; git rev-parse HEAD
git ls-files | awk -F/ '{print $1"/"$2}' | sort | uniq -c | sort -rn | head -80; echo; git ls-files | grep -E '\.(py|sh|toml|txt|cfg)$' | xargs wc -l | sort -rn | head -150
head -5 LICENSE; for f in scripts/get_models.sh scripts/bid.py requirements*.txt pyproject.toml scripts/README.md docs/serving.md; do [ -f $f ] && { echo "=== $f"; cat $f; } || true; done
