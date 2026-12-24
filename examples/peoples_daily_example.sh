#!/bin/sh
# Example: People's Daily RSS -> zhcorpus sections -> a folder of your choice.
#
# Usage:
#   ./peoples_daily_example.sh [output-dir]
#
# Settings (environment variables):
#   OUT_DIR  where to save the text and sections files
#            (default: $HOME/peoples_daily; the argument takes precedence)
#   TOP      number of top concepts per section (default: 5)
#
# To save to a synced folder, point OUT_DIR at it, for example:
#   OUT_DIR="$HOME/Library/CloudStorage/<your drive>/peoples_daily" ./peoples_daily_example.sh
set -e
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
OUT_DIR=${1:-${OUT_DIR:-"$HOME/peoples_daily"}}
TOP=${TOP:-5}

python3 "$HERE/people_rss_sections.py" --out-dir "$OUT_DIR" --top "$TOP"
ls -l "$OUT_DIR"
