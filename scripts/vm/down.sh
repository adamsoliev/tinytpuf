#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

echo "Deleting ephemeral VM ${VM_NAME}..."
gcloud compute instances delete "${VM_NAME}" \
  --project="${GCP_PROJECT}" \
  --zone="${GCP_ZONE}" \
  --quiet < /dev/null
echo "Deleted ${VM_NAME}."
