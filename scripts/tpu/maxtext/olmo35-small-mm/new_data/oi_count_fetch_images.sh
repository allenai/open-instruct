#!/bin/bash
# oi_count_fetch_images.sh ID_LIST OUT_DIR [PARALLEL=48]
# Download Open Images V7 training images by id from the CVDF mirror (public bucket open-images-dataset, path-style address, anonymous, generic client name)
# into OUT_DIR/<first two characters of the id>/<id>.jpg. Resumable: an image already present and non-empty is skipped. Prints counts at the end;
# ids that failed are listed in OUT_DIR/../fetch_failed.txt.
set -u
LIST=${1:?id list}; OUT=${2:?out dir}; P=${3:-48}
mkdir -p "$OUT"
fetch() { id=$1; mkdir -p "$2/${id:0:2}"; out=$2/${id:0:2}/$id.jpg; [ -s "$out" ] && exit 0
  for try in 1 2 3; do curl -s -f -A "dataset-survey" --max-time 60 "https://s3.amazonaws.com/open-images-dataset/train/$id.jpg" -o "$out.part" && mv "$out.part" "$out" && exit 0; sleep 3; done
  rm -f "$out.part"; echo "$id" >> "$2/../fetch_failed.txt"; }
export -f fetch
: > "$OUT/../fetch_failed.txt"
xargs -P "$P" -I{} bash -c 'fetch "$0" "$1"' {} "$OUT" < "$LIST"
echo "wanted $(wc -l < "$LIST"), present $(find "$OUT" -name "*.jpg" | wc -l), failed $(wc -l < "$OUT/../fetch_failed.txt")"
