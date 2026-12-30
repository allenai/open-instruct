#!/bin/bash
# Fetch "<url> <target path>" lines, three at a time, resuming partial files. Anonymous, generic client name.
# A file is complete when "<target>.done" exists.
fetch() { url=$1; out=$2; [ -e "$out.done" ] && exit 0; mkdir -p "$(dirname "$out")"
  for try in 1 2 3 4 5; do curl -s -S -L -f -C - -A "dataset-survey" "$url" -o "$out" && { touch "$out.done"; echo "ok $out"; exit 0; }; sleep 20; done
  echo "FAILED $out"; }
export -f fetch
xargs -P 3 -L 1 bash -c 'fetch "$0" "$1"' < "$1"
echo ALL_DONE
