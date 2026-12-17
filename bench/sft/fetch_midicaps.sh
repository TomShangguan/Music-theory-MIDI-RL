#!/bin/bash
# Download MidiCaps' MIDI files (midicaps.tar.gz, 1.62 GB, huggingface.co/datasets/amaai-lab/MidiCaps) on an
# Oscar login node and unpack them into ~/scratch/midicaps/midi/lmd_full/<0-f>/<md5>.mid. Resumes a partial file.
#   nohup setsid bash fetch_midicaps.sh > ~/scratch/midicaps/fetch.log 2>&1 < /dev/null &
# Run one copy only. Login nodes are separate machines: pgrep on one does not see a copy on another, so wait
# for FETCH_DONE in fetch.log (shared storage) instead of looking for the process.
set -euo pipefail
cd ~/scratch/midicaps
URL=https://huggingface.co/datasets/amaai-lab/MidiCaps/resolve/main/midicaps.tar.gz
SIZE=1622239748
curl -sSL --fail --retry 5 -C - -o midicaps.tar.gz "$URL"
[ "$(stat -c %s midicaps.tar.gz)" = "$SIZE" ] || { echo "SIZE MISMATCH: $(stat -c %s midicaps.tar.gz) vs $SIZE"; exit 1; }
SHA=69f8cb1c6812785ab71a7c58389ed2814cb86bde330a0acfec804cf03151163c   # the file's LFS oid on Hugging Face
echo "$SHA  midicaps.tar.gz" | sha256sum -c - || { echo "CHECKSUM MISMATCH"; exit 1; }
echo DOWNLOADED
mkdir -p midi
tar --no-same-owner -xzf midicaps.tar.gz -C midi
echo "EXTRACTED $(find midi -type f | wc -l) files, $(du -sh midi | cut -f1)"
echo FETCH_DONE
