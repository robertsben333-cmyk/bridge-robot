#!/data/data/com.termux/files/usr/bin/bash
# inside termux-docker: the libraries, and the few that Termux does not have built from source
set -e; export DEBIAN_FRONTEND=noninteractive
for i in 1 2 3; do apt-get update -q && break; sleep 5; done
O='-o Dpkg::Options::=--force-confnew'; apt-get -y -q $O upgrade 2>&1 | tail -2
apt-get -y -q $O install tur-repo 2>&1 | tail -1; apt-get update -q
apt-get -y -q $O install python python-pip python-numpy python-scipy python-torch python-pandas 2>&1 | tail -2
apt-get -y -q $O install clang cmake ninja rust maturin binutils 2>&1 | tail -2
python -V; T=$(python -c 'import sysconfig;print(sysconfig.get_platform())'); echo "platform $T"
export ANDROID_API_LEVEL=24 PIP_DISABLE_PIP_VERSION_CHECK=1
pip install -q setuptools wheel scikit-build-core pathspec pyproject-metadata setuptools-scm hatchling 2>&1 | tail -2
pip install psutil==7.2.2 --no-build-isolation 2>&1 | tail -3 || true
pip install lightgbm==4.7.0 --no-binary lightgbm --no-build-isolation 2>&1 | tail -3
pip install pydantic-core==2.46.4 --no-build-isolation 2>&1 | tail -3
pip install pydantic==2.13.4 fastapi==0.168.3 starlette==1.11.2 uvicorn==0.58.0 python-multipart==0.0.37 PyYAML==6.0.5 2>&1 | tail -2
python /out/probe.py
