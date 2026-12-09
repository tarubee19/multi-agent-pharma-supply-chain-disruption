#!/usr/bin/env bash
# Re-renders every diagram in src/ to a PNG (and SVG) next to this script.
set -e
cd "$(dirname "$0")"
for f in src/*.dot; do
  n=$(basename "$f" .dot)
  dot -Tpng -Gdpi=170 "$f" -o "$n.png"
  dot -Tsvg "$f" -o "$n.svg"
done
