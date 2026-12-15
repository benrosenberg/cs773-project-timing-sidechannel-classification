#!/usr/bin/env bash
# Storage replication: every PERIOD seconds the victim writes NEW_MB of fresh
# (incompressible) data into its local store and mirrors the store to every
# replica with rsync (rsync daemon on the replicas, module "rep").
# usage: replicate.sh <duration> <period> <new_mb> <replica1,replica2,...> [seed]
set -u
DUR=$1; PERIOD=$2; NEW_MB=$3; REPLICAS=$4; SEED=${5:-0}
STORE=/tmp/sc-store
rm -rf "$STORE"; mkdir -p "$STORE"
END=$(( $(date +%s) + ${DUR%.*} ))
i=0
while [ "$(date +%s)" -lt "$END" ]; do
  t0=$(date +%s.%N)
  head -c "${NEW_MB}M" /dev/urandom > "$STORE/blk_$i"
  # keep a rolling window of 3 blocks so --delete also generates metadata traffic
  rm -f "$STORE/blk_$((i-3))"
  for r in ${REPLICAS//,/ }; do
    timeout $(( ${DUR%.*} + 5 )) rsync -a --inplace --delete "$STORE/" "rsync://$r/rep/" &
  done
  wait
  i=$((i+1))
  el=$(echo "$(date +%s.%N) - $t0" | bc)
  sl=$(echo "$PERIOD - $el" | bc)
  if [ "$(echo "$sl > 0" | bc)" = 1 ]; then sleep "$sl"; fi
done
echo "replicate: $i rounds"
