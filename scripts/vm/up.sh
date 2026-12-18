#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

echo "Creating ephemeral VM ${VM_NAME} (${MACHINE_TYPE}) in ${GCP_PROJECT}/${GCP_ZONE}..."

if gcloud compute instances describe "${VM_NAME}" \
  --project="${GCP_PROJECT}" --zone="${GCP_ZONE}" >/dev/null 2>&1; then
  STATUS="$(gcloud compute instances describe "${VM_NAME}" \
    --project="${GCP_PROJECT}" --zone="${GCP_ZONE}" --format='value(status)')"
  if [[ "${STATUS}" == "TERMINATED" ]]; then
    echo "VM exists in TERMINATED state; starting..."
    gcloud compute instances start "${VM_NAME}" \
      --project="${GCP_PROJECT}" --zone="${GCP_ZONE}" < /dev/null
  else
    echo "VM ${VM_NAME} already running (${STATUS})."
  fi
else
  gcloud compute instances create "${VM_NAME}" \
    --project="${GCP_PROJECT}" \
    --zone="${GCP_ZONE}" \
    --machine-type="${MACHINE_TYPE}" \
    --boot-disk-type="${BOOT_DISK_TYPE}" \
    --boot-disk-size="${BOOT_DISK_SIZE}" \
    --image-family="${IMAGE_FAMILY}" \
    --image-project="${IMAGE_PROJECT}" \
    --scopes=cloud-platform \
    --maintenance-policy=TERMINATE \
    --metadata-from-file="startup-script=${REPO_ROOT}/scripts/vm/startup.sh" \
    < /dev/null
fi

echo "Waiting for SSH and /mnt/lssd mount..."
for i in $(seq 1 40); do
  if gcloud compute ssh "${VM_NAME}" \
    --project="${GCP_PROJECT}" --zone="${GCP_ZONE}" \
    --command="mountpoint -q ${LSSD_MOUNT} && test -f /var/lib/tinytpuf-tools-ready" \
    < /dev/null >/dev/null 2>&1; then
    echo "VM ${VM_NAME} ready with Local SSD mounted at ${LSSD_MOUNT}."
    gcloud compute ssh "${VM_NAME}" \
      --project="${GCP_PROJECT}" --zone="${GCP_ZONE}" \
      --command="lscpu | grep -E 'Model name|Flags' | head -n 2; df -h ${LSSD_MOUNT}; lsblk -o NAME,SIZE,MODEL,MOUNTPOINT" \
      < /dev/null
    exit 0
  fi
  sleep 5
done

echo "ERROR: Timed out waiting for ${VM_NAME} startup script." >&2
exit 1
