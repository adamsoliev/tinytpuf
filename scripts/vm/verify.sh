#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

SUBCMD="all"
EXTRA_ARGS=()
UPLOAD_GCS=0

for arg in "$@"; do
  case "${arg}" in
    ram|vpopcntdq|nvme|gcs|all)
      SUBCMD="${arg}"
      ;;
    --quick)
      EXTRA_ARGS+=(--quick)
      ;;
    --upload)
      UPLOAD_GCS=1
      ;;
    *)
      echo "usage: verify.sh [ram|vpopcntdq|nvme|gcs|all] [--quick] [--upload]" >&2
      exit 2
      ;;
  esac
done

GIT_SHA="$(git -C "${REPO_ROOT}" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
RUN_TS="$(date -u +%Y%m%dT%H%M%SZ)"
LOCAL_OUT="${REPO_ROOT}/results/probe-${MACHINE_TYPE}-${GIT_SHA}.jsonl"
REMOTE_OUT="~/tinytpuf/results/probe-${RUN_TS}.jsonl"
mkdir -p "${REPO_ROOT}/results"

echo "Running tinytpuf-probe (${SUBCMD}) on ${VM_NAME} (git_sha=${GIT_SHA})..."
gcloud compute ssh "${VM_NAME}" \
  --project="${GCP_PROJECT}" --zone="${GCP_ZONE}" \
  --command="~/tinytpuf/bin/tinytpuf-probe ${SUBCMD} \
    --nvme-dir ${LSSD_MOUNT} \
    --bench-bucket ${BENCH_BUCKET} \
    --dataset-key ${DATASET_KEY} \
    --e2e-bucket ${E2E_BUCKET} \
    --git-sha ${GIT_SHA} \
    --machine-type ${MACHINE_TYPE} \
    --jsonl-out ${REMOTE_OUT} ${EXTRA_ARGS[*]:-}" < /dev/null

gcloud compute scp "${VM_NAME}:${REMOTE_OUT}" "${LOCAL_OUT}.tmp" \
  --project="${GCP_PROJECT}" --zone="${GCP_ZONE}" < /dev/null
cat "${LOCAL_OUT}.tmp" >> "${LOCAL_OUT}"
rm -f "${LOCAL_OUT}.tmp"
echo "Appended compact JSONL record to ${LOCAL_OUT}"

if [[ "${UPLOAD_GCS}" == "1" ]]; then
  GCS_DEST="gs://${E2E_BUCKET}/results/probe-${MACHINE_TYPE}-${GIT_SHA}-${RUN_TS}.jsonl"
  gcloud storage cp "${LOCAL_OUT}" "${GCS_DEST}" --project="${GCP_PROJECT}" < /dev/null
  echo "Uploaded JSONL to ${GCS_DEST}"
fi
