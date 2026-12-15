#!/usr/bin/env bash
# Make 1 fps contact sheets (5x3 tiles, 320 px wide) for each video given, plus one
# vertical stack of all sheets for side-by-side review. Output dir is the first arg.
# usage: probes/contact_sheets.sh OUT_DIR video1.mp4 [video2.mp4 ...]
set -euo pipefail
out="$1"; shift
mkdir -p "$out"
sheets=()
for v in "$@"; do
  name=$(basename "$v" .mp4)
  ffmpeg -loglevel error -y -i "$v" -vf "fps=1,scale=320:-2,tile=5x3" -frames:v 1 "$out/$name.sheet.jpg"
  sheets+=("$out/$name.sheet.jpg")
done
if [ "${#sheets[@]}" -gt 1 ]; then
  inputs=(); for s in "${sheets[@]}"; do inputs+=(-i "$s"); done
  ffmpeg -loglevel error -y "${inputs[@]}" -filter_complex "vstack=inputs=${#sheets[@]}" "$out/stack.jpg"
fi
ls "$out"
