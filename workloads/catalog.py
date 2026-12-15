"""
Workload catalog: which victim-tenant nodes take part in each workload, the
exact command each node runs, and the parameters at three intensity levels.

Every command is a template; placeholders:
  {D}   run duration (s)        {DS}  server duration (= D + 4)
  {SEED} per-run random seed    {SC}  remote tool directory
  {V} {W1} {W2}  data-plane IPs of victim / worker1 / worker2
  plus every key of the chosen intensity dict.

Servers have delay 0, clients start after `delay` seconds so servers are up.
"""

VG = "python3 -u {SC}/victimgen.py"

WORKLOADS = {
    # ---------------------------------------------------------------- 1
    "bulk_transfer": {
        "desc": "Continuous bulk copy (backup / dataset download), TCP, victim -> worker1.",
        "intensity": {"low": {"P": 1, "BW": "40M"}, "med": {"P": 1, "BW": "0"},
                      "high": {"P": 4, "BW": "0"}},
        "steps": [
            ("worker1", "timeout {DS} iperf3 -s -1 -p 5201", 0),
            ("victim", "iperf3 -c {W1} -p 5201 -t {D} -P {P} -b {BW}", 1.5),
        ],
    },
    # ---------------------------------------------------------------- 2
    "periodic_checkpoint": {
        "desc": "Training job dumps a state snapshot to a storage node every PERIOD s, idle in between.",
        "intensity": {"low": {"MB": 25, "PER": 10}, "med": {"MB": 50, "PER": 8},
                      "high": {"MB": 60, "PER": 6}},
        "steps": [
            ("worker2", VG + " sink --port 9001 --duration {DS}", 0),
            ("victim", VG + " checkpoint --dst {W2} --port 9001 --size-mb {MB} --period {PER} "
                            "--duration {D} --seed {SEED}", 1.5),
        ],
    },
    # ---------------------------------------------------------------- 3
    "video_streaming": {
        "desc": "Video server (worker1) streams a 30 fps UDP stream with 2 s GOP to the victim client.",
        "intensity": {"low": {"MBPS": 4}, "med": {"MBPS": 8}, "high": {"MBPS": 16}},
        "steps": [
            ("victim", VG + " udpsink --port 9002 --duration {DS}", 0),
            ("worker1", VG + " video --dst {V} --port 9002 --mbps {MBPS} --fps 30 --gop 2 "
                             "--iratio 6 --duration {D} --seed {SEED}", 1.0),
        ],
    },
    # ---------------------------------------------------------------- 4
    "web_serving": {
        "desc": "nginx on worker2 serves 200 static objects (2 KB-400 KB, Zipf popularity); "
                "victim runs open-loop HTTP clients with Poisson arrivals.",
        "intensity": {"low": {"RATE": 40, "C": 8}, "med": {"RATE": 100, "C": 16},
                      "high": {"RATE": 200, "C": 32}},
        "steps": [
            ("victim", VG + " http --dst {W2} --rate {RATE} --conns {C} --duration {D} --seed {SEED}", 0.5),
        ],
    },
    # ---------------------------------------------------------------- 5
    "database_queries": {
        "desc": "PostgreSQL on worker1 (pgbench scale 50); victim runs throttled pgbench clients: "
                "80% TPC-B-like transactions, 20% range queries returning ~200 rows.",
        "intensity": {"low": {"C": 4, "TPS": 150}, "med": {"C": 8, "TPS": 400},
                      "high": {"C": 16, "TPS": 800}},
        "steps": [
            ("victim", "pgbench -h {W1} -U postgres -n -c {C} -j 2 -T {D} -R {TPS} "
                       "-b tpcb-like@8 -f {SC}/db_range.sql@2 pgb", 0.5),
        ],
    },
    # ---------------------------------------------------------------- 6
    "ml_allreduce": {
        "desc": "Distributed data-parallel training: ring all-reduce between victim, worker1, worker2 "
                "(reduce-scatter + all-gather of the gradient each iteration).",
        "intensity": {"low": {"MODEL": 10, "COMP": 1.0}, "med": {"MODEL": 20, "COMP": 0.8},
                      "high": {"MODEL": 40, "COMP": 0.5}},
        "steps": [
            ("victim", VG + " allreduce --peers {V},{W1},{W2} --rank 0 --port 9003 "
                            "--model-mb {MODEL} --compute {COMP} --duration {D}", 0),
            ("worker1", VG + " allreduce --peers {V},{W1},{W2} --rank 1 --port 9003 "
                             "--model-mb {MODEL} --compute {COMP} --duration {D}", 0),
            ("worker2", VG + " allreduce --peers {V},{W1},{W2} --rank 2 --port 9003 "
                             "--model-mb {MODEL} --compute {COMP} --duration {D}", 0),
        ],
    },
    # ---------------------------------------------------------------- 7
    "parameter_server": {
        "desc": "Parameter server on worker1; victim and worker2 are workers that push gradient "
                "updates and pull the aggregated model every round (synchronous).",
        "intensity": {"low": {"UPD": 10, "MODEL": 10, "COMP": 1.0},
                      "med": {"UPD": 20, "MODEL": 20, "COMP": 0.6},
                      "high": {"UPD": 40, "MODEL": 40, "COMP": 0.4}},
        "steps": [
            ("worker1", VG + " ps-server --port 9004 --nworkers 2 --update-mb {UPD} "
                             "--model-mb {MODEL} --duration {DS}", 0),
            ("victim", VG + " ps-worker --dst {W1} --port 9004 --update-mb {UPD} "
                            "--model-mb {MODEL} --compute {COMP} --duration {D}", 1.0),
            ("worker2", VG + " ps-worker --dst {W1} --port 9004 --update-mb {UPD} "
                             "--model-mb {MODEL} --compute {COMP} --duration {D}", 1.0),
        ],
    },
    # ---------------------------------------------------------------- 8
    "mapreduce_shuffle": {
        "desc": "All-to-all shuffle: every PERIOD s each of victim/worker1/worker2 computes "
                "for COMP s, then sends PART MB to each of the other two simultaneously.",
        "intensity": {"low": {"PART": 10, "PER": 6, "COMP": 3},
                      "med": {"PART": 15, "PER": 6, "COMP": 2},
                      "high": {"PART": 25, "PER": 6, "COMP": 1}},
        "steps": [
            (n, VG + " shuffle --peers {V},{W1},{W2} --me {%s} --port 9005 --part-mb {PART} "
                     "--period {PER} --compute {COMP} --duration {D}" % k, 0)
            for n, k in (("victim", "V"), ("worker1", "W1"), ("worker2", "W2"))
        ],
    },
    # ---------------------------------------------------------------- 9
    "log_aggregation": {
        "desc": "victim and worker2 stream small log lines (100-300 B, Poisson) to a collector on worker1.",
        "intensity": {"low": {"RATE": 200}, "med": {"RATE": 1000}, "high": {"RATE": 3000}},
        "steps": [
            ("worker1", VG + " sink --port 9006 --duration {DS}", 0),
            ("victim", VG + " logs --dst {W1} --port 9006 --rate {RATE} --duration {D} --seed {SEED}", 1.0),
            ("worker2", VG + " logs --dst {W1} --port 9006 --rate {RATE} --duration {D} --seed {SEED}", 1.0),
        ],
    },
    # ---------------------------------------------------------------- 10
    "voip": {
        "desc": "CALLS concurrent G.711-style calls between victim and worker2 "
                "(50 pkt/s, 172 B, both directions).",
        "intensity": {"low": {"CALLS": 10}, "med": {"CALLS": 30}, "high": {"CALLS": 60}},
        "steps": [
            ("victim", VG + " voip --dst {W2} --port 9007 --calls {CALLS} --duration {D} --seed {SEED}", 0),
            ("worker2", VG + " voip --dst {V} --port 9007 --calls {CALLS} --duration {D} --seed {SEED}", 0),
        ],
    },
    # ---------------------------------------------------------------- 11
    "storage_replication": {
        "desc": "victim writes NEW MB of fresh data every PER s and mirrors its store to "
                "two replicas (worker1, worker2) with rsync in parallel.",
        "intensity": {"low": {"NEW": 10, "PER": 6}, "med": {"NEW": 15, "PER": 5},
                      "high": {"NEW": 25, "PER": 5}},
        "steps": [
            ("victim", "bash {SC}/replicate.sh {D} {PER} {NEW} {W1},{W2} {SEED}", 0),
        ],
    },
    # ---------------------------------------------------------------- idle (does not count)
    "idle": {
        "desc": "No victim traffic (baseline class; does not count toward the 6).",
        "intensity": {"low": {}, "med": {}, "high": {}},
        "steps": [],
    },
}

# Groups of deliberately similar workloads (used in the analysis)
SIMILAR_GROUPS = {
    "bulk-like": ["bulk_transfer", "storage_replication", "periodic_checkpoint"],
    "constant-rate": ["video_streaming", "voip"],
    "synchronised ML": ["ml_allreduce", "parameter_server", "mapreduce_shuffle"],
    "request/response": ["web_serving", "database_queries", "log_aggregation"],
}
