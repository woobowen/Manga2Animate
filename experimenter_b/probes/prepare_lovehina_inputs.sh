#!/usr/bin/env bash
# Reproduce the local inputs used by the W01 probes for lovehina (needs ffmpeg + git).
# Run from the repository root after probes/fetch_m2a_eval.py. Everything lands in
# private_data/ (git-ignored): manga pages are copyrighted and are not committed.
set -euo pipefail
U=upstream/Manga2Animate
C=private_data/m2a_eval/lovehina
mkdir -p "$C/manga" "$C/panels" "$C/w01_inputs"
# 1) source page as shown on the upstream project page
git -C "$U" show HEAD:project_page/static/images/lovehina_manga.jpg > "$C/manga/lovehina_manga.jpg"
# 2) six panels cropped by hand (stand-in for MAGI), reading order of the paper's script
i=1
for box in 70:0:640:142 588:148:177:285 588:432:177:407 455:148:135:691 70:148:385:142 0:290:470:549; do
  IFS=: read -r x y w h <<< "$box"
  ffmpeg -loglevel error -y -i "$C/manga/lovehina_manga.jpg" -vf "crop=$w:$h:$x:$y" "$C/panels/panel$i.png"
  i=$((i+1))
done
# 3) storyboard rows for the D05 split units, padded to 1376x552 (row crop aspect 3.58 > API max 2.5)
SB="$C/ours_gemini/storyboard.png"
ffmpeg -loglevel error -y -i "$SB" -vf "crop=1376:384:0:0,pad=1376:552:0:(oh-ih)/2:white" "$C/w01_inputs/storyboard_row1_panels1-3_pad.png"
ffmpeg -loglevel error -y -i "$SB" -vf "crop=1376:384:0:384,pad=1376:552:0:(oh-ih)/2:white" "$C/w01_inputs/storyboard_row2_panels4-6_pad.png"
# 4) 1 fps frames of the paper's Seedance video for the review probe
mkdir -p "$C/frames"
ffmpeg -loglevel error -y -i "$C/ours_gemini/video_seedance2.mp4" -vf "fps=1,scale=640:-2" "$C/frames/f%02d.jpg"
echo done
