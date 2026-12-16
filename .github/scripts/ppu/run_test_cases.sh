#!/usr/bin/env bash
# Run one slime GPU test case inside the Zhenwu 810E cluster-task pod.
#
# Inputs (env):
#   TEST_FILE                     test path relative to tests/ (or starting with tests/)
#   TEST_ARGS                     extra CLI args split on whitespace
#   NUM_GPUS                      allocated PPU card count
#   EXPECT                        pass | known1 | known2 | border
#   CASE_ID                       unique log/result id (defaults to test basename)
#   STRAW                         true/false (informational; image already has straw-queue)
#   SLIME_TEST_USE_DEEPEP         env forwarded to the test (default 0)
#   SLIME_TEST_USE_FP8_ROLLOUT    env forwarded to the test (default 0)
#   SLIME_TEST_ENABLE_EVAL        env forwarded to the test (default 1)
#   TIMEOUT_SECS                  per-case timeout (default 3600)
#   PPU_LOG_DIR                   log directory (default /tmp/ppu-logs)
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"

TEST_FILE="${TEST_FILE:?TEST_FILE is required}"
TEST_ARGS="${TEST_ARGS:-}"
NUM_GPUS="${NUM_GPUS:-0}"
EXPECT="${EXPECT:-}"
CASE_ID="${CASE_ID:-$(basename "${TEST_FILE}")}"
STRAW="${STRAW:-false}"
TIMEOUT_SECS="${TIMEOUT_SECS:-3600}"
LOG_DIR="${PPU_LOG_DIR:-/tmp/ppu-logs}"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/${CASE_ID}.log"

log() { printf '[ppu-ci] %s\n' "$*"; }
banner() { printf '\n==== %s ====\n' "$*"; }

banner "case ${CASE_ID}: ${TEST_FILE} ${TEST_ARGS} (gpus=${NUM_GPUS}, expect=${EXPECT:-auto}, timeout=${TIMEOUT_SECS}s)"
log "repo root = ${REPO_ROOT}"
log "python    = $(python --version 2>&1)"
log "disk      = $(df -h "${REPO_ROOT}" | tail -1)"

# git in the pod sees the unpacked checkout as a foreign owner.
git config --global --add safe.directory "${REPO_ROOT}" >/dev/null 2>&1 || true

# ---------------------------------------------------------------------------
# Model / dataset view: expose the shared /nas_aisw copies at the paths the
# tests expect (/root/models/<name>, /root/datasets/<name>). /root/models stays
# a real writable directory so checkpoint/convert tests can write their outputs.
# ---------------------------------------------------------------------------
setup_links() {
  local base_models="/nas_aisw/datasets/checkpoints/LLM"
  local base_datasets="/nas_aisw/datasets/datasets/LLM/zhuzilin/v1.0"
  local model_entries=(
    "Qwen2.5-0.5B-Instruct|${base_models}/qwen/v2.5/Qwen2.5-0.5B-Instruct"
    "Qwen3-0.6B|${base_models}/qwen/v3/Qwen3-0.6B"
    "Qwen3-4B|${base_models}/qwen/v3/Qwen3-4B"
    "Qwen3-30B-A3B|${base_models}/qwen/v3/Qwen3-30B-A3B"
    "Qwen3-30B-A3B-FP8|${base_models}/qwen/v3/Qwen3-30B-A3B-FP8"
    "Qwen3.5-0.8B|${base_models}/qwen/v3.5/Qwen3.5-0.8B"
    "Qwen3.6-35B-A3B|${base_models}/qwen/v3.6/Qwen3.6-35B-A3B"
    "GLM-4.7-Flash|${base_models}/GLM/v3.3/GLM-4.7-Flash"
    "GLM-5.2-6layer-FP8|${base_models}/GLM/v5.2/GLM-5.2-6layer-FP8"
    "GLM-Z1-9B-0414|${base_models}/GLM/v4/GLM-Z1-9B-0414"
    "Moonlight-16B-A3B-Instruct|${base_models}/moonshotai/v1.0/Moonlight-16B-A3B-Instruct"
    "MiMo-7B-RL|${base_models}/MiMo/v1.0/MiMo-7B-RL"
  )
  local dataset_entries=(
    "gsm8k|${base_datasets}/gsm8k"
    "dapo-math-17k|${base_datasets}/dapo-math-17k"
    "aime-2024|${base_datasets}/aime-2024"
  )

  if [ ! -d "${base_models}" ]; then
    log "ERROR: shared model root ${base_models} is missing (check HOST_VOLUMES) "
    exit 3
  fi
  if [ ! -d "${base_datasets}" ]; then
    log "ERROR: shared dataset root ${base_datasets} is missing (check HOST_VOLUMES)"
    exit 3
  fi

  for d in /root/models /root/datasets; do
    if [ -L "$d" ]; then
      log "replacing symlink $d with a writable directory"
      rm -f "$d"
    fi
    mkdir -p "$d"
    if [ ! -w "$d" ]; then
      log "ERROR: $d is not writable"
      exit 3
    fi
  done

  local entry name target
  for entry in "${model_entries[@]}"; do
    name="${entry%%|*}"
    target="${entry#*|}"
    if [ ! -d "${target}" ]; then
      log "WARN: model missing in shared storage: ${target}"
      continue
    fi
    if [ -L "/root/models/${name}" ] || [ ! -e "/root/models/${name}" ]; then
      ln -sfn "${target}" "/root/models/${name}"
    else
      log "WARN: keeping existing non-symlink /root/models/${name}"
    fi
  done

  for entry in "${dataset_entries[@]}"; do
    name="${entry%%|*}"
    target="${entry#*|}"
    if [ ! -d "${target}" ]; then
      log "WARN: dataset missing in shared storage: ${target}"
      continue
    fi
    if [ -L "/root/datasets/${name}" ] || [ ! -e "/root/datasets/${name}" ]; then
      ln -sfn "${target}" "/root/datasets/${name}"
    else
      log "WARN: keeping existing non-symlink /root/datasets/${name}"
    fi
  done
  ls -l /root/models /root/datasets | sed 's/^/[ppu-ci]   /'
}

banner "model/dataset view"
setup_links
log "/dev/shm before: $(df -h /dev/shm | tail -1)"
# Some tests convert Qwen3.5-0.8B into /dev/shm; try to enlarge shm if allowed.
mount -o remount,size=128G /dev/shm >/dev/null 2>&1 || true
log "/dev/shm after:  $(df -h /dev/shm | tail -1)"
log "/root disk:     $(df -h /root | tail -1)"

# ---------------------------------------------------------------------------
# PPU slime patch: the image installs /root/slime with docker/ppu_patch/*/slime.patch
# applied. When the patch also exists in the checkout, apply it here and prefer
# the checkout sources via PYTHONPATH so the code under test matches the image.
# ---------------------------------------------------------------------------
PATCH_FILE="$(find docker/ppu_patch -maxdepth 2 -name slime.patch 2>/dev/null | sort | tail -n1 || true)"
USE_CHECKOUT=0
if [ -n "${PATCH_FILE}" ] && [ -f "${PATCH_FILE}" ]; then
  if git apply --reverse --check "${PATCH_FILE}" >/dev/null 2>&1; then
    log "slime.patch already applied in checkout: ${PATCH_FILE}"
    USE_CHECKOUT=1
  elif git apply --check "${PATCH_FILE}" >/dev/null 2>&1; then
    git apply "${PATCH_FILE}" && log "applied ${PATCH_FILE} to checkout"
    USE_CHECKOUT=1
  else
    log "WARN: cannot apply ${PATCH_FILE}; using image-installed slime"
  fi
else
  log "no docker/ppu_patch/*/slime.patch in checkout; using image-installed slime"
fi
if [ "${USE_CHECKOUT}" = "1" ]; then
  export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
fi
if [ "${STRAW}" = "true" ]; then
  python -c "import straw_queue, sys; print('straw_queue OK:', getattr(straw_queue, '__version__', 'unknown'))" || \
    log "WARN: straw_queue import failed"
fi

# ---------------------------------------------------------------------------
# Environment adaptations validated by the PPU UT campaign.
# ---------------------------------------------------------------------------
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
unset WANDB_API_KEY
export GITHUB_COMMIT_NAME="${GITHUB_COMMIT_NAME:-local}"
export SLIME_TEST_ENABLE_INFINITE_RUN="${SLIME_TEST_ENABLE_INFINITE_RUN:-false}"
export SLIME_TEST_USE_DEEPEP="${SLIME_TEST_USE_DEEPEP:-0}"
export SLIME_TEST_USE_FP8_ROLLOUT="${SLIME_TEST_USE_FP8_ROLLOUT:-0}"
export SLIME_TEST_ENABLE_EVAL="${SLIME_TEST_ENABLE_EVAL:-1}"
export SGLANG_HOST_IP="${SGLANG_HOST_IP:-127.0.0.1}"
export DEEPEP_DISABLE_NETWORK="${DEEPEP_DISABLE_NETWORK:-1}"
export RAY_TMPDIR="/tmp/ppu-ray-${CASE_ID}-$$"
rm -rf "${RAY_TMPDIR}"
mkdir -p "${RAY_TMPDIR}"

case " ${TEST_ARGS} " in
  *" --pd "*) export MC_FORCE_TCP="${MC_FORCE_TCP:-1}" ;;
esac
if [[ "${TEST_FILE}" == *pd_mooncake* || "${TEST_FILE}" == *external_pd* ]]; then
  export MC_FORCE_TCP="${MC_FORCE_TCP:-1}"
fi
if [[ "$(basename "${TEST_FILE}")" == "test_qwen2.5_0.5B_fanout_short.py" ]]; then
  # The test pops proxy env vars at module start (assumes CI sets them).
  export http_proxy="${http_proxy:-http://127.0.0.1:9}"
  export https_proxy="${https_proxy:-http://127.0.0.1:9}"
  export HTTP_PROXY="${HTTP_PROXY:-http://127.0.0.1:9}"
  export HTTPS_PROXY="${HTTPS_PROXY:-http://127.0.0.1:9}"
  export no_proxy="${no_proxy:-127.0.0.1,localhost}"
  export NO_PROXY="${NO_PROXY:-127.0.0.1,localhost}"
fi

TEST_PATH="${TEST_FILE}"
if [[ "${TEST_PATH}" != tests/* ]]; then
  TEST_PATH="tests/${TEST_PATH}"
fi
if [ ! -f "${TEST_PATH}" ]; then
  log "ERROR: test file not found: ${REPO_ROOT}/${TEST_PATH}"
  exit 2
fi
if [ -n "${TEST_ARGS}" ]; then
  read -r -a TEST_ARGS_ARRAY <<< "${TEST_ARGS}"
else
  TEST_ARGS_ARRAY=()
fi

log "python sys.path import check:"
if [ "${USE_CHECKOUT}" = "1" ]; then
  python -c "import slime, sys; print('slime', slime.__file__)" || true
else
  python -c "import slime, sys; print('slime', slime.__file__)" || true
fi
log "env: MC_FORCE_TCP=${MC_FORCE_TCP:-0} DEEPEP_DISABLE_NETWORK=${DEEPEP_DISABLE_NETWORK} SGLANG_HOST_IP=${SGLANG_HOST_IP} RAY_TMPDIR=${RAY_TMPDIR}"

# ---------------------------------------------------------------------------
# Run with a per-case timeout; stream to both job log and log file.
# ---------------------------------------------------------------------------
t0=$(date +%s)
timeout --signal=TERM --kill-after=30 "${TIMEOUT_SECS}" \
  python "${TEST_PATH}" "${TEST_ARGS_ARRAY[@]}" 2>&1 | tee "${LOG_FILE}"
rc=${PIPESTATUS[0]}
dur=$(( $(date +%s) - t0 ))

TIMEOUT_FLAG=""
timed_out=0
if [ "${rc}" -eq 124 ] || [ "${rc}" -eq 137 ]; then
  timed_out=1
  TIMEOUT_FLAG="--timeout"
fi

# ---------------------------------------------------------------------------
# Clean up leftover test/ray/sglang processes in this dedicated pod.
# ---------------------------------------------------------------------------
python - "${LOG_FILE}" <<'PYEOF' || true
import os
import signal
import sys
from pathlib import Path

log_path = Path(sys.argv[1])
me = os.getpid()
keep = {1, me}
p = me
for _ in range(64):
    try:
        stat = Path(f"/proc/{p}/stat").read_text()
        ppid = int(stat.rsplit(")", 1)[1].split()[1])
    except Exception:
        break
    if ppid <= 1 or ppid in keep:
        break
    keep.add(ppid)
    p = ppid
killed = 0
for ent in Path("/proc").iterdir():
    if not ent.name.isdigit():
        continue
    pid = int(ent.name)
    if pid in keep:
        continue
    try:
        os.kill(pid, signal.SIGKILL)
        killed += 1
    except Exception:
        pass
if killed:
    with open(log_path, "a") as f:
        f.write(f"\n[ppu-ci] cleanup killed {killed} leftover processes\n")
PYEOF
rm -rf "${RAY_TMPDIR}" || true

# ---------------------------------------------------------------------------
# Classify against the known-failure baseline.
# ---------------------------------------------------------------------------
CLASSIFY_ARGS=(
  --test-file "${TEST_FILE}"
  --rc "${rc}"
  --log "${LOG_FILE}"
)
if [ -n "${EXPECT}" ]; then
  CLASSIFY_ARGS+=(--expect "${EXPECT}")
fi
if [ "${timed_out}" = "1" ]; then
  CLASSIFY_ARGS+=(--timeout)
fi
python "${SCRIPT_DIR}/classify_result.py" "${CLASSIFY_ARGS[@]}"
cls_rc=$?

banner "result"
log "case=${CASE_ID} test=${TEST_FILE} rc=${rc} duration=${dur}s timed_out=${timed_out} classify_exit=${cls_rc}"
log "log=${LOG_FILE}"
exit "${cls_rc}"
