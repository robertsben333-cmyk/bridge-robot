#!/bin/bash
# In WSL (Ubuntu), vanuit deze map: bash installeer_wsl.sh
# Zet PyTorch (zonder GPU), pandas en numba in een KOPIE van de Ben-omgeving, zodat ~/benv voor robotlab blijft zoals hij is.
set -e
[ -x ~/benv/bin/python ] || { echo "~/benv ontbreekt: draai eerst robotlab/scripts/install_ben_wsl.sh"; exit 1; }
[ -f ~/ben/src/game.py ] || { echo "~/ben ontbreekt"; exit 1; }
if [ ! -x ~/robotenv/bin/python ]; then
  "$(~/benv/bin/python -c 'import sys; print(sys._base_executable)')" -m venv ~/robotenv
  ~/benv/bin/python -m pip freeze | grep -v '^-e\|@ file' > /tmp/ben_eisen.txt
  ~/robotenv/bin/python -m pip install -q -r /tmp/ben_eisen.txt
fi
~/robotenv/bin/python -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu
~/robotenv/bin/python -m pip install -q "numpy>=2.0,<2.1" pandas numba
~/robotenv/bin/python tests/test_robot.py
echo "Klaar. Spelen: ~/robotenv/bin/python -m robot.web   en open http://localhost:8080"
