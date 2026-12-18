#!/usr/bin/env bash
set -euo pipefail

export GCP_PROJECT="${GCP_PROJECT:-mintpuf}"
export GCP_ZONE="${GCP_ZONE:-us-central1-a}"
export VM_NAME="${VM_NAME:-tinytpuf-dev}"
export MACHINE_TYPE="${MACHINE_TYPE:-c4d-standard-8-lssd}"
export BOOT_DISK_TYPE="${BOOT_DISK_TYPE:-hyperdisk-balanced}"
export BOOT_DISK_SIZE="${BOOT_DISK_SIZE:-50GB}"
export IMAGE_FAMILY="${IMAGE_FAMILY:-debian-12}"
export IMAGE_PROJECT="${IMAGE_PROJECT:-debian-cloud}"
export LSSD_MOUNT="${LSSD_MOUNT:-/mnt/lssd}"
export BENCH_BUCKET="${BENCH_BUCKET:-mintpuf-bench-data}"
export E2E_BUCKET="${E2E_BUCKET:-mintpuf-e2e-test}"
export DATASET_KEY="${DATASET_KEY:-datasets/cohere-wiki-en-10m/vectors.f32}"
export LINUX_TARGET="${LINUX_TARGET:-x86_64-unknown-linux-gnu.2.36}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export REPO_ROOT
