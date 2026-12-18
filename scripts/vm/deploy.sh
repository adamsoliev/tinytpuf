#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

PROFILE="release"
BUILD_FLAGS=(--release)
SYNC_SRC=0
for arg in "$@"; do
  case "${arg}" in
    --debug)
      PROFILE="debug"
      BUILD_FLAGS=()
      ;;
    --sync-src)
      SYNC_SRC=1
      ;;
    *)
      echo "usage: deploy.sh [--debug] [--sync-src]" >&2
      exit 2
      ;;
  esac
done

echo "Cross-compiling tinytpuf-probe (${PROFILE}) for ${LINUX_TARGET}..."
cd "${REPO_ROOT}"
cargo zigbuild -p tinytpuf-probe --bin tinytpuf-probe --target "${LINUX_TARGET}" "${BUILD_FLAGS[@]}"

BIN_PATH="${REPO_ROOT}/target/x86_64-unknown-linux-gnu/${PROFILE}/tinytpuf-probe"
gcloud compute ssh "${VM_NAME}" \
  --project="${GCP_PROJECT}" --zone="${GCP_ZONE}" \
  --command="mkdir -p ~/tinytpuf/bin ~/tinytpuf/results" < /dev/null

echo "Uploading ${BIN_PATH} -> ${VM_NAME}:~/tinytpuf/bin/tinytpuf-probe..."
gcloud compute scp "${BIN_PATH}" "${VM_NAME}:~/tinytpuf/bin/tinytpuf-probe" \
  --project="${GCP_PROJECT}" --zone="${GCP_ZONE}" < /dev/null

if [[ "${SYNC_SRC}" == "1" ]]; then
  echo "Syncing repository source for Remote-SSH builds/debugging..."
  git archive --format=tar HEAD | gcloud compute ssh "${VM_NAME}" \
    --project="${GCP_PROJECT}" --zone="${GCP_ZONE}" \
    --command="mkdir -p ~/tinytpuf/src && tar -xf - -C ~/tinytpuf/src"
fi

echo "Deploy complete."
