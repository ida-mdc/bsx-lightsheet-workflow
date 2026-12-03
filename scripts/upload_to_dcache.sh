#!/usr/bin/env bash
# Upload a local directory (e.g. an OME-Zarr) with rclone and verify it afterwards.
# usage: upload_to_dcache.sh LOCAL_DIR RCLONE_REMOTE:REMOTE_PATH
set -euo pipefail
src="$1"; dst="$2"
for attempt in 1 2 3; do
  rclone copy "$src" "$dst" --transfers 16 --checkers 16 --stats 5m --stats-one-line
  if rclone check "$src" "$dst" --size-only --one-way --checkers 16 2>&1 | grep -q " 0 differences found"; then
    echo "Upload verified: $dst"; exit 0
  fi
  echo "Attempt $attempt incomplete, retrying" >&2
done
echo "Upload incomplete: $dst" >&2; exit 1
