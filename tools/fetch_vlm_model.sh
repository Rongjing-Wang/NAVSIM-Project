#!/usr/bin/env bash
# Fetch the ReCogDrive-VLM-2B InternVL checkpoint that stage2's VLM cache needs.
#
#   bash tools/fetch_vlm_model.sh
#
# Safe to re-run: curl resumes, and each file is size-checked against the API.
set -uo pipefail

DEST=/data/navsim/ChainFlow-VLA/weights/vlm/ReCogDrive-VLM-2B
REPO=owl10/ReCogDrive-VLM-2B
BASE=https://hf-mirror.com/${REPO}/resolve/main

mkdir -p "${DEST}"
cd "${DEST}"

# rfilename<TAB>size, so each download can be verified without a second request.
curl -sSL --max-time 120 "https://hf-mirror.com/api/models/${REPO}?blobs=true" \
  | python3 -c "
import json,sys
skip={'.gitattributes','training_args.bin'}
for s in json.load(sys.stdin)['siblings']:
    if s['rfilename'] not in skip:
        print(s['rfilename'], s.get('size') or 0, sep='\t')
" > .manifest

rc=0
while IFS=$'\t' read -r name want; do
  have=$(stat -c %s "${name}" 2>/dev/null || echo 0)
  if [[ "${have}" == "${want}" && "${want}" != "0" ]]; then
    echo "SKIP ${name} ($((want/1024/1024)) MiB)"
    continue
  fi
  echo "GET  ${name} ($((want/1024/1024)) MiB)"
  curl -fL -C - --retry 5 --retry-delay 5 --retry-all-errors \
       --connect-timeout 60 --max-time 0 \
       -o "${name}" "${BASE}/${name}" || { echo "FAIL ${name}"; rc=1; continue; }
  have=$(stat -c %s "${name}" 2>/dev/null || echo 0)
  if [[ "${have}" != "${want}" ]]; then
    echo "FAIL ${name}: got ${have}, want ${want}"
    rc=1
  fi
done < .manifest

echo "--- ${DEST}"
ls -la
[[ ${rc} -eq 0 ]] && echo "ALL OK" || echo "SOME FILES FAILED -- re-run to resume"
exit "${rc}"
