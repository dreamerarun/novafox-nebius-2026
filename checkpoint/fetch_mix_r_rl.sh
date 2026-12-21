#!/usr/bin/env bash
# Download the mix_r_rl checkpoint from the public GitHub release (no login), rebuild the original files
# and verify every one against checkpoint/mix_r_rl.sha256.
# Release assets: small files are named with "--" for "/", and the three model shards are split into parts under
# 2 GB (GitHub's limit): model-0000N-of-00003.safetensors.part-00, -01, ...
# Usage: checkpoint/fetch_mix_r_rl.sh <output dir>
set -euo pipefail
OUT=${1:?output dir}
URL=${RELEASE_URL:-https://github.com/dreamerarun/novafox-nebius-2026/releases/download/mix_r_rl-checkpoint}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT/.parts"
while read -r sum name; do   # release_assets.sha256: checksum of every release asset
  f="$OUT/.parts/$name"
  [ -f "$f" ] && [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$sum" ] || curl -fL --retry 5 -o "$f" "$URL/$name"
  [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$sum" ] || { echo "checksum mismatch: $name"; exit 1; }
done < "$HERE/release_assets.sha256"
cd "$OUT"
for f in .parts/*; do
  n=$(basename "$f")
  case "$n" in
    *.safetensors.part-*) cat .parts/"${n%.part-*}".part-* > "${n%.part-*}" ;;   # same glob each time, harmless
    *) p=${n//--//}; mkdir -p "$(dirname "$p")"; cp "$f" "$p" ;;
  esac
done
sha256sum -c "$HERE/mix_r_rl.sha256"
rm -rf .parts
