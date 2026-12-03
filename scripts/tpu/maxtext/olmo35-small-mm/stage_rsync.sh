#!/bin/bash
# Resume-safe staging of the C18 params onto Weka: one `gcloud storage rsync` per params.params.* array (lists only that
# array's chunks; re-copies missing / different chunks only), 16 at a time.
set -u
S=gs://ai2-olmo-dev/post-training/runs/h269-joint-c18-s0/checkpoints/13121/items
D=/weka/oe-training-default/jasonr/c18mm/items
L=/weka/oe-training-default/jasonr/c18mm/logs
mkdir -p $D
gcloud storage ls $S/ | sed "s#^$S/##; s#/\$##" | grep '^params\.params\.' > $L/params.list
echo "arrays: $(wc -l < $L/params.list)"
gcloud storage cp -n $S/_METADATA $S/commit_success.txt $D/ 2>/dev/null
xargs -P 16 -I{} sh -c "gcloud storage rsync -r -q $S/{} $D/{} >/dev/null 2>>$L/rsync_err.log && echo OK {} || echo FAIL {}" < $L/params.list > $L/rsync_status.log
echo "ok $(grep -c ^OK $L/rsync_status.log) fail $(grep -c ^FAIL $L/rsync_status.log)"
echo "RSYNC-DONE"
