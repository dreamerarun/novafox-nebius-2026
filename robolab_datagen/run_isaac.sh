#!/bin/bash
# Run a script in RoboLab's Isaac venv with positronic's RoboLab env modules (env.py, keys, pose_ik, protocol,
# server) importable -- the same code and interpreter the competition eval's env server runs.
POS=$HOME/.local/share/uv/tools/positronic/lib/python3.13/site-packages/positronic/simulator
export PYTHONPATH=$POS/env_server:$POS/robolab:$HOME/novafox/robolab_datagen
export OMNI_KIT_ACCEPT_EULA=Y
exec uv run --no-sync --project $HOME/.cache/positronic/robolab/src --python 3.11 "$@"
