#!/usr/bin/env bash
# Run LOCALLY. Copies gpu/ to the rented machine; never deletes anything there.
#   REMOTE="root@203.0.113.7" PORT=22022 gpu/remote/sync.sh
# and to bring the results (data and charts the benchmark wrote) back:
#   REMOTE=... PORT=... gpu/remote/sync.sh fetch
set -euo pipefail
: "${REMOTE:?set REMOTE=user@host}"; PORT="${PORT:-22}"
here="$(cd "$(dirname "$0")/../.." && pwd)"          # the repo root
ssh_cmd="ssh -p $PORT -o StrictHostKeyChecking=accept-new"
if [ "${1:-}" = "fetch" ]; then
  rsync -az -e "$ssh_cmd" "$REMOTE:ForgeML/docs/data/gpu-*" "$here/docs/data/"
  rsync -az -e "$ssh_cmd" "$REMOTE:ForgeML/docs/img/gpu-*" "$here/docs/img/"
else
  $ssh_cmd "$REMOTE" "mkdir -p ForgeML/docs/data ForgeML/docs/img"
  rsync -az -e "$ssh_cmd" --exclude .venv --exclude __pycache__ --exclude .pytest_cache \
        "$here/gpu" "$REMOTE:ForgeML/"
fi
