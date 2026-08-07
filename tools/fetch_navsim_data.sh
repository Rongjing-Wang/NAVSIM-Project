#!/usr/bin/env bash
# Fetch the OpenScene/NAVSIM data needed by ChainFlow-VLA into DATA_ROOT.
#
# Must run INSIDE the rlaunch pod: DATA_ROOT lives on the JuiceFS mount that
# only exists there. Safe to re-run -- completed items are skipped via markers.
#
#   DATA_ROOT=/mnt/nuplan_data/openscene-v1.1 SPLITS="test trainval" \
#     nohup bash tools/fetch_navsim_data.sh > /mnt/nuplan_data/fetch.log 2>&1 &
set -uo pipefail

DATA_ROOT="${DATA_ROOT:-/mnt/nuplan_data/openscene-v1.1}"
STAGE_DIR="${STAGE_DIR:-${DATA_ROOT}/.staging}"
DONE_DIR="${STAGE_DIR}/.done"
SPLITS="${SPLITS:-test trainval}"
JOBS="${JOBS:-3}"
LOCAL_SEED="${LOCAL_SEED:-/data/navsim/dataset}"

HF="${HF:-https://hf-mirror.com/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1}"
# The rlaunch pod gets 403 from avg-projects-2; the same navtrain bytes are on
# hf-mirror, split into 32+32 archives instead of 4+4.
NAVTRAIN="${NAVTRAIN:-https://hf-mirror.com/datasets/OpenDriveLab/OpenScene/resolve/main/navsim}"

mkdir -p "${DATA_ROOT}/navsim_logs" "${DATA_ROOT}/sensor_blobs" "${DATA_ROOT}/maps" "${DONE_DIR}"

log() { echo "[$(date '+%F %T')] $*"; }

# Total size advertised by the server, via a 1-byte range request. Plain HEAD is
# rejected by the avg-projects-2 bucket, so Content-Range is the portable probe.
remote_size() {
  curl -sSL -r 0-0 -D "${STAGE_DIR}/.hdr.$$" -o /dev/null --max-time 120 "$1" >/dev/null 2>&1
  local v
  v=$(grep -i '^Content-Range:' "${STAGE_DIR}/.hdr.$$" 2>/dev/null | tr -d '\r' | sed 's#.*/##')
  rm -f "${STAGE_DIR}/.hdr.$$"
  [[ "$v" =~ ^[0-9]+$ ]] && echo "$v"
}

# Download with resume, verify the byte count, then hand off to $3 for extraction.
# The archive is removed only after the extractor succeeds.
fetch_and_extract() {
  local name="$1" url="$2" extract_fn="$3"
  local marker="${DONE_DIR}/${name}" archive="${STAGE_DIR}/${name}"

  if [[ -f "${marker}" ]]; then log "SKIP ${name} (done)"; return 0; fi

  local want
  want=$(remote_size "${url}")
  if [[ -z "${want}" ]]; then log "FAIL ${name}: cannot determine remote size"; return 1; fi

  for attempt in 1 2 3; do
    log "GET  ${name} (attempt ${attempt}, $((want/1024/1024)) MiB)"
    curl -fsSL -C - --max-time 0 --connect-timeout 60 \
         --retry 5 --retry-delay 10 --retry-all-errors \
         -o "${archive}" "${url}" || true

    local have
    have=$(stat -c %s "${archive}" 2>/dev/null || echo 0)
    if [[ "${have}" == "${want}" ]]; then
      log "OK   ${name} downloaded, extracting"
      if "${extract_fn}" "${archive}"; then
        rm -f "${archive}"
        touch "${marker}"
        log "DONE ${name}"
        return 0
      fi
      log "FAIL ${name}: extraction failed, discarding archive"
      rm -f "${archive}"
      return 1
    fi
    log "WARN ${name}: size ${have} != ${want}, retrying"
  done

  log "FAIL ${name}: giving up after 3 attempts"
  return 1
}

# openscene_sensor_test_camera_*.tgz already carries sensor_blobs/test/ inside,
# so one strip level lands it directly under DATA_ROOT.
extract_sensor_test() { tar -xzf "$1" -C "${DATA_ROOT}" --strip-components=1; }

# navtrain archives are rooted at navtrain_{current,history}_N/<log>/, and every
# archive contributes a disjoint set of logs to the same trainval directory.
extract_sensor_trainval() {
  mkdir -p "${DATA_ROOT}/sensor_blobs/trainval"
  tar -xzf "$1" -C "${DATA_ROOT}/sensor_blobs/trainval" --strip-components=1
}

# Metadata is rooted at openscene-v1.1/meta_datas/<split>/; move the split dir
# wholesale so the layout matches ${OPENSCENE_DATA_ROOT}/navsim_logs/<split>.
extract_metadata() {
  local tmp="${STAGE_DIR}/meta.$$"
  rm -rf "${tmp}"; mkdir -p "${tmp}"
  tar -xzf "$1" -C "${tmp}" || { rm -rf "${tmp}"; return 1; }
  local src
  for src in "${tmp}"/openscene-v1.1/meta_datas/*; do
    [[ -d "${src}" ]] || continue
    rm -rf "${DATA_ROOT}/navsim_logs/$(basename "${src}")"
    mv "${src}" "${DATA_ROOT}/navsim_logs/"
  done
  rm -rf "${tmp}"
}

seed_from_local() {
  # The login node already holds maps and the navtest metadata; copying beats
  # re-downloading 2.4 GB over a mirror.
  if [[ ! -d "${DATA_ROOT}/maps/nuplan-maps-v1.0" && -d "${LOCAL_SEED}/maps_tmp/nuplan-maps-v1.0" ]]; then
    log "SEED maps from ${LOCAL_SEED}/maps_tmp"
    cp -r "${LOCAL_SEED}/maps_tmp/nuplan-maps-v1.0" "${DATA_ROOT}/maps/"
  fi
  if [[ ! -d "${DATA_ROOT}/navsim_logs/test" && -d "${LOCAL_SEED}/navsim_logs/test" ]]; then
    log "SEED navsim_logs/test from ${LOCAL_SEED}"
    cp -r "${LOCAL_SEED}/navsim_logs/test" "${DATA_ROOT}/navsim_logs/"
    touch "${DONE_DIR}/openscene_metadata_test.tgz"
  fi
}

run_pool() {
  # $@ = "name|url|extract_fn" specs, at most JOBS in flight.
  local spec pids=()
  for spec in "$@"; do
    IFS='|' read -r name url fn <<< "${spec}"
    fetch_and_extract "${name}" "${url}" "${fn}" &
    pids+=($!)
    while (( $(jobs -rp | wc -l) >= JOBS )); do sleep 5; done
  done
  local rc=0 pid
  for pid in "${pids[@]}"; do wait "${pid}" || rc=1; done
  return "${rc}"
}

log "DATA_ROOT=${DATA_ROOT} SPLITS=${SPLITS} JOBS=${JOBS}"
seed_from_local

specs=()
for split in ${SPLITS}; do
  case "${split}" in
    test)
      specs+=("openscene_metadata_test.tgz|${HF}/openscene_metadata_test.tgz|extract_metadata")
      for i in $(seq 0 31); do
        specs+=("openscene_sensor_test_camera_${i}.tgz|${HF}/openscene_sensor_test_camera/openscene_sensor_test_camera_${i}.tgz|extract_sensor_test")
      done
      ;;
    trainval)
      specs+=("openscene_metadata_trainval.tgz|${HF}/openscene_metadata_trainval.tgz|extract_metadata")
      for kind in current history; do
        for i in $(seq 1 32); do
          specs+=("navtrain_${kind}_${i}.tgz|${NAVTRAIN}/navtrain_${kind}_${i}.tgz|extract_sensor_trainval")
        done
      done
      ;;
    *) log "unknown split: ${split}"; exit 1 ;;
  esac
done

if [[ -n "${ONLY:-}" ]]; then
  filtered=()
  for spec in "${specs[@]}"; do
    [[ "${spec%%|*}" =~ ${ONLY} ]] && filtered+=("${spec}")
  done
  specs=("${filtered[@]}")
  log "ONLY=${ONLY} -> ${#specs[@]} item(s)"
fi

run_pool "${specs[@]}"
rc=$?

log "--- summary ---"
for split in ${SPLITS}; do
  log "navsim_logs/${split}: $(ls "${DATA_ROOT}/navsim_logs/${split}" 2>/dev/null | wc -l) files"
  log "sensor_blobs/${split}: $(ls "${DATA_ROOT}/sensor_blobs/${split}" 2>/dev/null | wc -l) logs"
done
log "completed markers: $(ls "${DONE_DIR}" | wc -l)"
[[ ${rc} -eq 0 ]] && log "ALL OK" || log "SOME ITEMS FAILED -- re-run to retry"
exit "${rc}"
