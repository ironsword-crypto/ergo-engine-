#!/usr/bin/env bash
# Ergo checkpoint download — the King's order, 2026-12-20.
# 65 safetensors shards (625,993,710,592 bytes) + small config files,
# from the public Hugging Face repo into /mnt/var/Unsorted/Ergo.
# Resumable: re-running continues where it left off (aria2 -c).
set -u
DEST="/mnt/var/Unsorted/Ergo"
BASE="https://huggingface.co/Amazon-FMR/Ergo/resolve/main"
LIST="/tmp/ergo-download-list.txt"
LOG="/tmp/ergo-download.log"

mkdir -p "$DEST"
{
  for i in $(seq -w 1 65); do
    echo "$BASE/model-000${i}-of-00065.safetensors"
    echo "  dir=$DEST"
    echo "  out=model-000${i}-of-00065.safetensors"
  done
  for f in config.json tokenizer.json tokenizer_config.json generation_config.json model.safetensors.index.json; do
    echo "$BASE/$f"
    echo "  dir=$DEST"
    echo "  out=$f"
  done
} > "$LIST"

echo "=== ergo download started $(date -Is) ===" >> "$LOG"
aria2c -i "$LIST" \
  --continue=true \
  --max-concurrent-downloads=3 \
  --split=8 --max-connection-per-server=8 \
  --min-split-size=32M \
  --file-allocation=none \
  --retry-wait=15 --max-tries=10 \
  --summary-interval=120 \
  >> "$LOG" 2>&1
echo "=== aria2 exited rc=$? $(date -Is) ===" >> "$LOG"
