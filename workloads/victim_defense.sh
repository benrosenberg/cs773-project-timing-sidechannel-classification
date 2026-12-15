#!/usr/bin/env bash
# Victim-side defense, run by the victim tenant on its OWN machines (victim, worker1, worker2).
# Only traffic that crosses the shared trunk (destination = the other rack) is affected;
# traffic inside the rack and the management interface are untouched.
#
# usage: sudo ./victim_defense.sh <mode> <iface> [rate] [dst_subnet] [pad_port]
#   none   remove the defense
#   shape  cap cross-trunk traffic at <rate> (bursts queue inside this machine, not at the switch)
#   pad    same cap, plus a low-priority class for dummy cover traffic (UDP to <pad_port>);
#          real packets always go first and dummy packets fill whatever is left, so the
#          machine emits a constant <rate> across the trunk. (padder.py generates the dummy flow.)
set -euo pipefail
MODE=${1:?mode}; IF=${2:?iface}; RATE=${3:-40mbit}; DST=${4:-10.2.0.0/16}; PORT=${5:-9999}

tc qdisc del dev "$IF" root 2>/dev/null || true
if [ "$MODE" = "none" ]; then
  ethtool -K "$IF" tso on gso on gro on 2>/dev/null || true
  echo "[$IF] victim defense removed"; exit 0
fi
ethtool -K "$IF" tso off gso off gro off 2>/dev/null || true   # accurate shaping

tc qdisc add dev "$IF" root handle 1: htb default 30
# 1:1  everything that crosses the trunk, hard cap
tc class add dev "$IF" parent 1: classid 1:1 htb rate "$RATE" ceil "$RATE" burst 15k quantum 1514
# 1:10 real traffic: guaranteed the whole cap, served first
tc class add dev "$IF" parent 1:1 classid 1:10 htb rate "$RATE" ceil "$RATE" prio 0 burst 15k quantum 1514
tc qdisc add dev "$IF" parent 1:10 handle 10: fq_codel
# 1:30 in-rack traffic: effectively unlimited
tc class add dev "$IF" parent 1: classid 1:30 htb rate 10gbit ceil 10gbit quantum 60000
tc qdisc add dev "$IF" parent 1:30 handle 30: fq_codel

if [ "$MODE" = "pad" ]; then
  # 1:20 dummy cover traffic: lowest priority, only gets capacity real traffic leaves unused
  tc class add dev "$IF" parent 1:1 classid 1:20 htb rate 8kbit ceil "$RATE" prio 7 burst 15k quantum 1514
  tc qdisc add dev "$IF" parent 1:20 handle 20: pfifo limit 50
  tc filter add dev "$IF" parent 1: protocol ip prio 1 u32 \
     match ip dst "$DST" match ip protocol 17 0xff match ip dport "$PORT" 0xffff flowid 1:20
fi
tc filter add dev "$IF" parent 1: protocol ip prio 2 u32 match ip dst "$DST" flowid 1:10
echo "[$IF] victim defense mode=$MODE rate=$RATE dst=$DST"
