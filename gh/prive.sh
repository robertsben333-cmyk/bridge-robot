#!/bin/bash
# Legt de openbare modellen en de prive bestanden op hun plek in deze werkmap.
set -euo pipefail
[ -n "${DATA_TOKEN:-}" ] || { echo "::error::De sleutel DATA_TOKEN ontbreekt bij de secrets van deze repository."; exit 1; }
git clone -q --depth 1 "https://x-access-token:${DATA_TOKEN}@github.com/robertsben333-cmyk/bridge-robot-data.git" prive
cp -r prive/overlay/. .
mkdir -p robot/motor/rdd/data robot/motor/weights; cp -r ~/sds/rdd/data/. robot/motor/rdd/data/; cp ~/sds/weights/* robot/motor/weights/
cp prive/models.json robot/motor/weights/models.json
