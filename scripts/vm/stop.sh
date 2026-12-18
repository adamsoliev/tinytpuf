#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

echo "Stopping ${VM_NAME} (discarding ephemeral Local SSD)..."
gcloud compute instances stop "${VM_NAME}" \
  --project="${GCP_PROJECT}" \
  --zone="${GCP_ZONE}" \
  --discard-local-ssd=true \
  --quiet < /dev/null
echo "Stopped ${VM_NAME}."
