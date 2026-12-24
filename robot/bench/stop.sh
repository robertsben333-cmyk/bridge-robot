#!/bin/bash
# stop mijn eigen meetprocessen: bash bench/stop.sh bench.speel
for p in $(pgrep -f "python -m $1 "); do [ "$p" != "$$" ] && [ "$(readlink /proc/$p/exe | grep -c python)" = 1 ] && kill -9 $p; done
sleep 1; pgrep -af "python -m $1 " | wc -l
