#!/usr/bin/env bash
set -euo pipefail

LSSD_MOUNT="/mnt/lssd"
mkdir -p "${LSSD_MOUNT}"

# Find the bundled NVMe Local SSD (Google Local NVMe SSD or first unmounted non-root NVMe disk).
LSSD_DEV=""
if [[ -b /dev/disk/by-id/google-local-nvme-ssd-0 ]]; then
  LSSD_DEV="$(readlink -f /dev/disk/by-id/google-local-nvme-ssd-0)"
else
  for dev in /dev/nvme*n1; do
    [[ -b "${dev}" ]] || continue
    if ! lsblk -no MOUNTPOINT "${dev}" | grep -q '/'; then
      LSSD_DEV="${dev}"
      break
    fi
  done
fi

if [[ -n "${LSSD_DEV}" ]]; then
  if ! mountpoint -q "${LSSD_MOUNT}"; then
    if ! blkid "${LSSD_DEV}" >/dev/null 2>&1; then
      mkfs.ext4 -F -E lazy_itable_init=0,lazy_journal_init=0,discard "${LSSD_DEV}"
    fi
    mount -o discard,defaults,nofail "${LSSD_DEV}" "${LSSD_MOUNT}"
  fi
  chmod 1777 "${LSSD_MOUNT}"
  echo "Mounted ${LSSD_DEV} at ${LSSD_MOUNT}" > /var/log/tinytpuf-lssd.log
else
  echo "WARNING: No unmounted NVMe local SSD found" > /var/log/tinytpuf-lssd.log
fi

# Install minimal debugging & build tools once for Remote-SSH CodeLLDB and on-VM builds.
if [[ ! -f /var/lib/tinytpuf-tools-ready ]]; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq lldb gdb git curl jq build-essential pkg-config >/dev/null
  touch /var/lib/tinytpuf-tools-ready
fi
