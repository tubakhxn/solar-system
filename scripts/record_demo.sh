#!/usr/bin/env bash
# Usage: ./scripts/record_demo.sh <x> <y> <w> <h> <output>
# Example: ./scripts/record_demo.sh 0 0 1280 720 output/demo.mp4

if [ "$#" -lt 5 ]; then
  echo "Usage: $0 x y width height output_file"
  exit 1
fi
X=$1; Y=$2; W=$3; H=$4; OUT=$5

ffmpeg -y -f gdigrab -framerate 30 -offset_x $X -offset_y $Y -video_size ${W}x${H} -i desktop -pix_fmt yuv420p -c:v libx264 -preset fast -crf 18 $OUT
