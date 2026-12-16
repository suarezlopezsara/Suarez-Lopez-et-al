#!/bin/bash
# Double-click to start the SpinePSD GUI. Uses ./env (python -m venv env; env/bin/pip install -r requirements.txt)
# if it exists, else the python3 on the PATH.
cd "$(dirname "$0")"
PY=python3
[ -x env/bin/python ] && PY=env/bin/python
exec "$PY" spinepsd/gui.py "$@"
