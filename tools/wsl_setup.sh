#!/usr/bin/env bash
# WSL2 (Ubuntu 22.04/24.04) setup for wsp-vocab v2: RTX 4070 Ti 12 GB, 32 GB RAM.
# Idempotent; every step prints what it checks. Run from the repo root:  bash tools/wsl_setup.sh [--no-vllm]
# Nothing here needs sudo except the apt line and the optional AppArmor userns fix (both printed, not forced).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
WITH_VLLM=1; [[ "${1:-}" == "--no-vllm" ]] && WITH_VLLM=0
say() { printf '\n== %s\n' "$*"; }

say "0. System packages (bubblewrap = sandbox, git, build tools)"
need=(); for b in bwrap git curl gcc; do command -v "$b" >/dev/null || need+=("$b"); done
if ((${#need[@]})); then
  echo "missing: ${need[*]} -> run: sudo apt-get update && sudo apt-get install -y bubblewrap git curl build-essential"; exit 1
fi
# Ubuntu 24.04 restricts unprivileged user namespaces through AppArmor; bwrap then fails with
# "setting up uid map: Permission denied". Fix (system-wide, needs sudo):
#   echo 'kernel.apparmor_restrict_unprivileged_userns=0' | sudo tee /etc/sysctl.d/60-userns.conf && sudo sysctl --system
if ! bwrap --ro-bind / / --unshare-net true 2>/dev/null; then
  echo "bwrap cannot create a user namespace (see the AppArmor note in this script)"; exit 1
fi
echo "bwrap ok"

say "1. GPU visible from WSL (driver is installed on the Windows side; do NOT install a Linux NVIDIA driver)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || { echo "nvidia-smi failed"; exit 1; }
[ -e /dev/dxg ] && echo "/dev/dxg present (WSL GPU paravirtualisation)"

say "2. uv"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"; uv --version

say "3. Main venv (.venv): torch CUDA + HF stack for probes, kernel, patch building"
[ -d .venv ] || uv venv -q --python 3.12 .venv
. .venv/bin/activate
uv pip install -q --index-url https://download.pytorch.org/whl/cu128 torch
uv pip install -q transformers safetensors tokenizers numpy datasets matplotlib pytest accelerate
python - <<'PY'
import torch; assert torch.cuda.is_available(), "torch sees no CUDA device"
p = torch.cuda.get_device_properties(0); print("torch", torch.__version__, p.name, round(p.total_memory/2**30,1), "GiB")
x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16); print("bf16 matmul ok", float((x@x).float().abs().mean()) > 0)
PY
deactivate

if ((WITH_VLLM)); then
  say "4. Generation venv (.venv_vllm): vLLM >= 0.17 (Qwen3.5 native MTP needs it); separate venv because vLLM pins torch"
  [ -d .venv_vllm ] || uv venv -q --python 3.12 .venv_vllm
  . .venv_vllm/bin/activate
  uv pip install -q "vllm>=0.17" --torch-backend=auto
  python -c "import vllm; print('vllm', vllm.__version__)"
  deactivate
fi

say "5. LiveCodeBench evaluator venv (.venv_lcb), pinned as in v1 (LCB @ 28fef95, datasets<4, anthropic==0.42.0)"
mkdir -p data/lcb_raw
[ -d data/lcb_raw/LiveCodeBench ] || git clone -q https://github.com/LiveCodeBench/LiveCodeBench data/lcb_raw/LiveCodeBench
git -C data/lcb_raw/LiveCodeBench checkout -q 28fef95
[ -d .venv_lcb ] || uv venv -q --python 3.12 .venv_lcb
. .venv_lcb/bin/activate
uv pip install -q --index-url https://download.pytorch.org/whl/cpu torch
uv pip install -q numpy tqdm pydantic annotated-types pebble "datasets<4" "anthropic==0.42.0"
uv pip install -q --no-deps -e data/lcb_raw/LiveCodeBench
python -c "import lcb_runner; print('lcb_runner ok')"
deactivate

say "6. Node + pi (editor harness)"
command -v node >/dev/null || { echo "install node >= 20 (e.g. via nvm) and re-run"; exit 1; }
node --version
command -v pi >/dev/null || npm i -g @earendil-works/pi-coding-agent
pi --version

say "7. Harness self-tests that need no model"
bash tests/test_sandbox.sh
node ext/wsp-editor/selftest.mjs
echo
echo "Setup done. Next: Phase 0 of SPEC.md (MLX -> PyTorch/CUDA port with the parity tests)."
