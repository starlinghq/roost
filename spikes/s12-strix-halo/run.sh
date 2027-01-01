#!/usr/bin/env bash
# Run only from a staging directory with the files listed in the report.
set -euo pipefail
umask 077
dir=spikes/s12-strix-halo
image=${ROOST_STRIX_IMAGE:?set ROOST_STRIX_IMAGE to a pinned local ROCm SDK image}
if [[ ! "$image" =~ ^([a-z0-9._/-]+@sha256:)?[0-9a-f]{64}$ ]]; then
  echo 'Use a full image ID or repository digest' >&2
  exit 2
fi
export ROOST_NVIDIA_SMI="$PWD/$dir/amd-smi.py"
health() {
  [[ -n ${ROOST_STRIX_HEALTH_URL:-} ]] || return 0
  curl -q --noproxy '*' -fsS --max-time 4 -- "$ROOST_STRIX_HEALTH_URL" |
    python3 -I -c 'import json,sys
h=json.load(sys.stdin)
s=tuple(h.get(k) for k in ("status", "in_flight", "queued"))
print("router status, active, queued", *s)
if s[0] != "ok" or (sys.argv[1] == "before" and s[1:] != (0,0)):
    sys.exit("Router busy or unhealthy")' "$1"
}
health before
trap 'health after' EXIT
date -u +%FT%TZ
tools/gpu-lease list
tools/gpu-lease run --device gfx1151 --need-mib 512 --stream F -- \
  podman run --rm --pull=never --network none --read-only --group-add keep-groups \
  --device /dev/kfd --device /dev/dri/renderD128 --ulimit memlock=-1:-1 \
  -e ROOST_GPU_LEASE -e ROCR_VISIBLE_DEVICES=0 -e HIP_VISIBLE_DEVICES=0 -e OPENBLAS_NUM_THREADS=1 \
  -v "$PWD:/case:ro" --workdir /case --entrypoint python3 "$image" -B -I -u "$dir/check.py"
