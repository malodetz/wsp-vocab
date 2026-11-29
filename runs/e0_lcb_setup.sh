#!/bin/bash
set -x
cd $WSP_ROOT
uv venv -q --python 3.13 .venv_lcb
. .venv_lcb/bin/activate
uv pip install -q torch numpy tqdm pydantic annotated-types pebble datasets
uv pip install -q --no-deps -e data/lcb_raw/LiveCodeBench
python -c "import lcb_runner, torch; print('lcb_runner ok; torch', torch.__version__)"
uv pip freeze > requirements-lcb-lock.txt
echo SETUP_DONE
