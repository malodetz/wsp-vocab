#!/usr/bin/env bash
# WSL2 (Ubuntu 22.04/24.04) setup for wsp-vocab v2: RTX 4070 Ti 12 GB, 32 GB RAM.
# Run from the repo root: bash tools/wsl_setup.sh [--check] [--no-vllm] [--with-sglang]
# --check runs host checks only, without downloading or installing anything.
# --with-sglang adds .venv_sglang (SGLang + DSpark, the v2 P0' NFE engine, SPEC §7 amendment 2026-11-29).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
WITH_VLLM=1
CHECK_ONLY=0
WITH_SGLANG=0
for arg in "$@"; do
  case "$arg" in
    --check) CHECK_ONLY=1 ;;
    --no-vllm) WITH_VLLM=0 ;;
    --with-sglang) WITH_SGLANG=1 ;;
    *) echo "Usage: bash tools/wsl_setup.sh [--check] [--no-vllm] [--with-sglang]" >&2; exit 2 ;;
  esac
done
export PATH="$HOME/.local/bin:$PATH"
say() { printf '\n== %s\n' "$*"; }
FAIL=0
fail() { echo "FAIL: $*" >&2; FAIL=1; }

say "0. System packages (bubblewrap = sandbox, git, build tools)"
need=(); for b in bwrap git curl gcc; do command -v "$b" >/dev/null || need+=("$b"); done
if ((${#need[@]})); then
  fail "missing: ${need[*]} -> run: sudo apt-get update && sudo apt-get install -y bubblewrap git curl build-essential"
  ((CHECK_ONLY)) || exit 1
elif ! bwrap --ro-bind / / --unshare-net --unshare-pid --die-with-parent --new-session true; then
  fail "bubblewrap check failed ($(bwrap --version)). Resolve the host's user-namespace policy before running the harness; do not bypass the sandbox (Ubuntu 24.04 restricts unprivileged user namespaces via AppArmor: kernel.apparmor_restrict_unprivileged_userns)"
  ((CHECK_ONLY)) || exit 1
else
  echo "bwrap ok ($(bwrap --version))"
fi

say "1. GPU visible from WSL (driver is installed on the Windows side; do NOT install a Linux NVIDIA driver)"
nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,driver_version --format=csv,noheader || { fail "nvidia-smi failed (no NVIDIA driver visible to WSL; the driver is installed on the Windows side)"; ((CHECK_ONLY)) || exit 1; }
[ ! -e /dev/dxg ] || echo "/dev/dxg present (WSL GPU paravirtualisation)"

say "1b. RAM and disk (SPEC v2 §7 budgets 32 GB RAM; user decision 2026-11-29: 24 GB via .wslconfig, REPORT.md D3)"
mem_gib=$(awk '/MemTotal/{printf "%.1f", $2/1048576}' /proc/meminfo)
mem_avail_gib=$(awk '/MemAvailable/{printf "%.1f", $2/1048576}' /proc/meminfo)
echo "RAM visible to WSL: MemTotal ${mem_gib} GiB, MemAvailable ${mem_avail_gib} GiB"
# hard floor: below 16 GiB the 4B bf16 model does not fit through CPU RAM next to vLLM; below 32 GiB the SPEC §7 budget is not met (user accepted 24 GB)
awk -v m="$mem_gib" 'BEGIN{exit !(m<16)}' && fail "only ${mem_gib} GiB RAM visible to WSL (hard floor 16). WSL2 gives the VM 50% of the host RAM by default: set [wsl2] memory=NNGB in %UserProfile%\\.wslconfig, then 'wsl --shutdown' (Windows side; needs the user)"
awk -v m="$mem_gib" 'BEGIN{exit !(m<32 && m>=16)}' && echo "WARN: ${mem_gib} GiB RAM is below the 32 GB budgeted in SPEC §7; the kernel/watchdog thresholds derive from MemTotal (src/guard/meminfo.py) and scale down accordingly."
case "$PWD" in /mnt/*) fail "checkout is under $PWD (Windows filesystem): move it to the WSL Linux filesystem (~/), /mnt/c is slow and does not support the file semantics the harness needs" ;; esac
echo "repo filesystem: $(df --output=fstype,size,avail -BG "$PWD" | tail -1 | xargs) (free space inside the VHDX)"
if [ -d /mnt/c ]; then echo "backing store /mnt/c: $(df --output=size,avail -BG /mnt/c | tail -1 | xargs) free (the VHDX grows into this; the real download budget)"; fi

say "2. Node and pi prerequisites"
if ! command -v node >/dev/null || ! node -e 'const [major, minor] = process.versions.node.split(".").map(Number); process.exit(major > 20 || major === 20 && minor >= 6 ? 0 : 1)'; then
  echo "Install Node.js >= 20.6 before continuing." >&2
  exit 1
fi
if ! command -v pi >/dev/null && ! command -v npm >/dev/null; then
  echo "Install npm or pi before continuing." >&2
  exit 1
fi
node --version
if ((CHECK_ONLY)); then
  if ((FAIL)); then
    echo; echo "Host checks FAILED: see the FAIL lines above. No packages or models installed."; exit 1
  fi
  echo "Host checks passed. No packages or models installed."
  exit 0
fi

say "3. uv"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"; uv --version

say "4. Main venv (.venv): torch CUDA + HF stack for probes, kernel, patch building"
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
  say "5. Generation venv (.venv_vllm): vLLM >= 0.17 (Qwen3.5 native MTP needs it); separate venv because vLLM pins torch"
  [ -d .venv_vllm ] || uv venv -q --python 3.12 .venv_vllm
  . .venv_vllm/bin/activate
  uv pip install -q "vllm>=0.17"   # PyPI's default torch build matches the vLLM wheel (0.34 -> torch 2.14 cu130). Do NOT pass --torch-backend=auto: uv 0.8 cannot express cu13 and resolved cu126, which fails at import (libcudart.so.13) — P0, 2026-11-29
  python -c "import vllm; print('vllm', vllm.__version__)"
  deactivate
fi

if ((WITH_SGLANG)); then
  say "5b. SGLang venv (.venv_sglang): the production engine with DSpark for LFM2 (SPEC §7 amendment 2026-11-29, D7); pinned like requirements-sglang-lock.txt"
  [ -d .venv_sglang ] || uv venv -q --python 3.12 .venv_sglang
  . .venv_sglang/bin/activate
  if [ -f requirements-sglang-lock.txt ] && ! { grep -q "^-e " requirements-sglang-lock.txt; }; then
    uv pip install -q -r requirements-sglang-lock.txt
  else
    uv pip install -q "sglang[all]==0.5.23"   # first release with DSpark-for-LFM2 (PR #31041) is 0.5.19; pins its own torch (cu13)
  fi
  python -c "import sglang, torch; print('sglang', sglang.__version__, 'torch', torch.__version__)"
  deactivate
fi

say "6. LiveCodeBench evaluator venv (.venv_lcb), pinned as in v1 (LCB @ 28fef95, datasets<4, anthropic==0.42.0)"mkdir -p data/lcb_raw
[ -d data/lcb_raw/LiveCodeBench ] || git clone -q https://github.com/LiveCodeBench/LiveCodeBench data/lcb_raw/LiveCodeBench
git -C data/lcb_raw/LiveCodeBench checkout -q 28fef95
[ -d .venv_lcb ] || uv venv -q --python 3.12 .venv_lcb
. .venv_lcb/bin/activate
uv pip install -q --index-url https://download.pytorch.org/whl/cpu torch
uv pip install -q numpy tqdm pydantic annotated-types pebble "datasets<4" "anthropic==0.42.0"
uv pip install -q --no-deps -e data/lcb_raw/LiveCodeBench
python -c "import lcb_runner; print('lcb_runner ok')"
deactivate

say "7. pi (editor harness)"
command -v pi >/dev/null || npm i -g --prefix "$HOME/.local" @earendil-works/pi-coding-agent
pi --version

say "8. Harness self-tests that need no model"
bash tests/test_sandbox.sh
node ext/wsp-editor/selftest.mjs
echo
echo "Setup done. Next: Phase 0 of SPEC.md (MLX -> PyTorch/CUDA port with the parity tests)."
