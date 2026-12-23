#!/bin/bash
set -eu
cd "$(dirname "$0")"

dyn=third_party/envs/dyn/bin/python
camera=~/miniforge3/envs/elip_new/bin/python
mapmos=third_party/envs/mapmos/bin/python
limit=()
if [[ -x ../calibration/tools/calib_analysis/run_limited.sh ]]; then
    limit=(../calibration/tools/calib_analysis/run_limited.sh -g other -m 10 --)
fi

for name in "$@"; do
    for step in prepare motion track; do
        "${limit[@]}" "$dyn" "pipeline/$step.py" "$name"
    done
    "${limit[@]}" "$camera" pipeline/camera.py "$name"
    "${limit[@]}" "$mapmos" network/predict.py "$name"
    "${limit[@]}" "$dyn" pipeline/clean.py "$name"
done
