#!/usr/bin/env bash
# Configure egress queueing on a switch node's trunk interface.
# This is *operator* configuration done at setup time. During inference the
# observer never reads any statistics from the switch.
#
# usage: sudo ./configure_trunk.sh <iface> <mode> [rate] [buffer_bytes]
#   mode = droptail      HTB rate limit + single drop-tail FIFO (default, leaky)
#          fq            HTB rate limit + fq_codel (per-flow fair queueing, AQM)
#          tenant        hard per-tenant partition: victim 70%, observer 30%, no borrowing
#          tenant-borrow per-tenant classes, but each may borrow up to the full rate
#          none          remove all shaping
set -euo pipefail
IF=${1:?iface}; MODE=${2:-droptail}; RATE=${3:-100mbit}; BUF=${4:-250000}

# Rates as integers in mbit for the tenant split
R=${RATE%mbit}
VR=$(( R * 70 / 100 )); OR=$(( R - VR ))

# Accurate shaping needs segmentation/aggregation offloads off
ethtool -K "$IF" tso off gso off gro off 2>/dev/null || true
tc qdisc del dev "$IF" root 2>/dev/null || true
[ "$MODE" = "none" ] && { echo "[$IF] shaping removed"; exit 0; }

add_tenant_filters() {
  # observer subnets -> class 1:20 ; everything else falls to default 1:10 (victim tenant)
  for net in 10.1.2.0/24 10.2.3.0/24; do
    tc filter add dev "$IF" parent 1: protocol ip prio 1 u32 match ip src $net flowid 1:20
  done
}

case "$MODE" in
  droptail)
    tc qdisc add dev "$IF" root handle 1: htb default 10
    tc class add dev "$IF" parent 1: classid 1:10 htb rate "$RATE" ceil "$RATE" burst 15k
    tc qdisc add dev "$IF" parent 1:10 handle 10: bfifo limit "$BUF"
    ;;
  fq)
    tc qdisc add dev "$IF" root handle 1: htb default 10
    tc class add dev "$IF" parent 1: classid 1:10 htb rate "$RATE" ceil "$RATE" burst 15k
    tc qdisc add dev "$IF" parent 1:10 handle 10: fq_codel
    ;;
  tenant|tenant-borrow)
    if [ "$MODE" = "tenant" ]; then VC=${VR}mbit; OC=${OR}mbit; else VC=$RATE; OC=$RATE; fi
    tc qdisc add dev "$IF" root handle 1: htb default 10
    tc class add dev "$IF" parent 1: classid 1:1 htb rate "$RATE" ceil "$RATE" burst 15k
    tc class add dev "$IF" parent 1:1 classid 1:10 htb rate ${VR}mbit ceil "$VC" burst 15k
    tc class add dev "$IF" parent 1:1 classid 1:20 htb rate ${OR}mbit ceil "$OC" burst 15k
    tc qdisc add dev "$IF" parent 1:10 handle 10: bfifo limit "$BUF"
    tc qdisc add dev "$IF" parent 1:20 handle 20: bfifo limit "$BUF"
    add_tenant_filters
    ;;
  *) echo "unknown mode $MODE"; exit 1;;
esac
echo "[$IF] mode=$MODE rate=$RATE buf=$BUF"
tc qdisc show dev "$IF"
