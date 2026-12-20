#!/usr/bin/env bash
# Upload a scored model's image and submit it pinned by digest. daily submission limit applies; the last scored one is the
# final entry. Usage: ./15_submit.sh <name>     e.g. ./15_submit.sh v5_w05
set -euo pipefail
NAME=$1; REPO=${REPO:?set REPO to your image repository, e.g. docker.io/you/novafox-policy}
~/novafox/tools/build_policy_image.sh ~/novafox/ckpt/$NAME "$REPO:$NAME" --push          # ~35 min upload
DIGEST=$(docker buildx imagetools inspect "$REPO:$NAME" --format '{{json .Manifest}}' | python3 -c 'import json,sys; print(json.load(sys.stdin)["digest"])')
cd ~ && positronic eval run --eval=competition.sim_stage_2_v5 --policy-image="$REPO@$DIGEST" --transaction-key="novafox $NAME $(date -u +%F)"
echo "Check later with: positronic eval status --id=<submission id printed above>"
