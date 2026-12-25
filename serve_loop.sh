#!/bin/bash
# Serve a prerecorded H.264 file as a looping RTSP stream (test source
# when the ROV is not connected). Requires mediamtx + ffmpeg:
#   brew install mediamtx ffmpeg
# Usage: ./serve_loop.sh reef.mp4
# Then:  python3 rov_reef_sam.py --url rtsp://127.0.0.1:8554/reef
set -e
FILE="${1:?usage: serve_loop.sh <video-file>}"
mediamtx &
MTX=$!
trap "kill $MTX" EXIT
sleep 1
ffmpeg -re -stream_loop -1 -i "$FILE" -c copy -f rtsp rtsp://127.0.0.1:8554/reef
