#!/usr/bin/env bash
# Run all CPU/agent unit tests derived from the native pr-test.yml matrix on
# the GitHub-hosted ubuntu-latest runner (dependencies are installed by the
# workflow steps mirroring the native cpu-unittest/agent-test jobs).
#
# Outputs:
#   ${PPU_LOG_DIR:-/tmp/ppu-cpu-logs}/<id>.log      per-case log
#   ${PPU_LOG_DIR:-/tmp/ppu-cpu-logs}/results.tsv   summary table
#   $GITHUB_STEP_SUMMARY                             markdown summary (if set)
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"

LOG_DIR="${PPU_LOG_DIR:-/tmp/ppu-cpu-logs}"
RESULT_FILE="${LOG_DIR}/results.tsv"
mkdir -p "${LOG_DIR}"
printf 'id\ttest_file\tstatus\trc\tduration_s\tsignature\texpect\tlog\n' > "${RESULT_FILE}"

TIMEOUT_SECS="${CPU_CASE_TIMEOUT_SECS:-900}"
export PYTHONUNBUFFERED=1
export GITHUB_COMMIT_NAME="${GITHUB_COMMIT_NAME:-local}"
export SLIME_TEST_ENABLE_INFINITE_RUN="${SLIME_TEST_ENABLE_INFINITE_RUN:-false}"

log() { printf '[ppu-cpu] %s\n' "$*"; }
banner() { printf '\n==== %s ====\n' "$*"; }

banner "loading CPU cases from native pr-test.yml"
mapfile -t CASES < <(python3 "${SCRIPT_DIR}/ci_cases.py" --job cpu --format tsv)
TOTAL="${#CASES[@]}"
if [ "${TOTAL}" -eq 0 ]; then
  log "ERROR: no CPU cases derived from native workflow"
  exit 2
fi
log "repo root = ${REPO_ROOT}"
log "python    = $(python --version 2>&1)"
log "running ${TOTAL} cases sequentially, per-case timeout ${TIMEOUT_SECS}s"

FAILED=()
idx=0
for line in "${CASES[@]}"; do
  idx=$((idx + 1))
  IFS=$'\t' read -r id test_file num_gpus straw use_deepep use_fp8_rollout enable_eval expect test_args <<< "${line}"
  LOG_FILE="${LOG_DIR}/${id}.log"

  export SLIME_TEST_USE_DEEPEP="${use_deepep}"
  export SLIME_TEST_USE_FP8_ROLLOUT="${use_fp8_rollout}"
  export SLIME_TEST_ENABLE_EVAL="${enable_eval}"

  TEST_PATH="${test_file}"
  if [[ "${TEST_PATH}" != tests/* ]]; then
    TEST_PATH="tests/${TEST_PATH}"
  fi
  if [[ -n "${test_args}" ]]; then
    read -r -a ARGS <<< "${test_args}"
  else
    ARGS=()
  fi

  printf '[%02d/%02d] %s (%s) ... ' "${idx}" "${TOTAL}" "${id}" "${test_file}"
  t0=$(date +%s)
  timeout --signal=TERM --kill-after=15 "${TIMEOUT_SECS}" \
    python "${TEST_PATH}" "${ARGS[@]}" > "${LOG_FILE}" 2>&1
  rc=$?
  dur=$(( $(date +%s) - t0 ))

  TIMEOUT_FLAG=""
  if [ "${rc}" -eq 124 ] || [ "${rc}" -eq 137 ]; then
    TIMEOUT_FLAG="--timeout"
  fi
  CLASSIFY_ARGS=(
    --cpu
    --test-file "${test_file}"
    --expect "${expect}"
    --rc "${rc}"
    --log "${LOG_FILE}"
  )
  if [ -n "${TIMEOUT_FLAG}" ]; then
    CLASSIFY_ARGS+=("${TIMEOUT_FLAG}")
  fi
  cls_out="$(python3 "${SCRIPT_DIR}/classify_result.py" "${CLASSIFY_ARGS[@]}")"
  cls_rc=$?
  status="$(printf '%s\n' "${cls_out}" | sed -n 's/^\[classify\] .* status=\([^ ]*\).*/\1/p' | tail -n1)"
  signature="$(printf '%s\n' "${cls_out}" | sed -n 's/^\[classify\] .* signature=\([^ ]*\).*/\1/p' | tail -n1)"
  [ -n "${status}" ] || status="UNKNOWN"
  [ -n "${signature}" ] || signature="-"

  printf '%s rc=%s %ss\n' "${status}" "${rc}" "${dur}"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "${id}" "${test_file}" "${status}" "${rc}" "${dur}" "${signature}" "${expect}" "${LOG_FILE}" >> "${RESULT_FILE}"
  printf '%s\n' "${cls_out}"

  if [ "${cls_rc}" -ne 0 ]; then
    FAILED+=("${id}")
    echo "----- last 150 lines of ${LOG_FILE} -----"
    tail -n 150 "${LOG_FILE}" || true
    echo "----- end log -----"
  fi
done

banner "summary"
PASS_COUNT=$((TOTAL - ${#FAILED[@]}))
log "total=${TOTAL} passed=${PASS_COUNT} failed=${#FAILED[@]}"

if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
  {
    echo "### PPU CPU unit tests"
    echo ""
    echo "- total: ${TOTAL}"
    echo "- passed: ${PASS_COUNT}"
    echo "- failed: ${#FAILED[@]}"
    echo ""
    echo "| status | case | test_file | rc | duration_s | signature |"
    echo "| --- | --- | --- | --- | --- | --- |"
    awk -F'\t' 'NR > 1 { printf "| %s | %s | %s | %s | %s | %s |\n", $3, $1, $2, $4, $5, $6 }' "${RESULT_FILE}"
  } >> "${GITHUB_STEP_SUMMARY}"
fi

if [ "${#FAILED[@]}" -ne 0 ]; then
  banner "failed cases"
  printf '  - %s\n' "${FAILED[@]}"
  exit 1
fi
log "all ${TOTAL} CPU cases passed"
exit 0
