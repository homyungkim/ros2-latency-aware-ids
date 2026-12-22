"""Online detector: raw socket -> window features -> cascade, on one core. Logs the complete processing cost."""
import argparse, json, os, socket, struct, time
import joblib, numpy as np
from features import Extractor, FEATURES, SNAP, WIN
MSG_TRUNC = 0x20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/results/ros2_cascade.joblib"); ap.add_argument("--iface", default="eth0")
    ap.add_argument("--me", default="172.30.7.10"); ap.add_argument("--tag", required=True)
    ap.add_argument("--seconds", type=float, required=True); ap.add_argument("--out", default="/data")
    a = ap.parse_args()
    d = joblib.load(a.model); m, cls = d["model"], d["classes"]
    assert d["features"] == FEATURES
    b1, tau, inv, s2 = m.s1_.booster_, m.tau_, m.inv_, m.s2_.get_booster(); s2.set_param({"nthread": 1})
    log = []

    def emit(k, ip, s):
        t0 = time.perf_counter_ns()
        x = np.array([s.vector()], dtype=np.float32); t1 = time.perf_counter_ns()
        y, fwd = 0, b1.predict(x, num_threads=1)[0] >= tau
        if fwd:
            p = np.asarray(s2.inplace_predict(x)).reshape(1, -1)
            y = int(inv[int(p.argmax(1)[0]) if p.shape[1] > 1 else int(p[0, 0] >= .5)])
        t2 = time.perf_counter_ns()
        log.append((k * WIN, time.time(), ip, s.nin, cls[y], int(fwd), (t1 - t0) / 1e3, (t2 - t1) / 1e3))
    ex = Extractor(a.me, emit)
    b1.predict(np.zeros((1, len(FEATURES)), np.float32), num_threads=1)
    s = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.htons(3))
    try: s.setsockopt(socket.SOL_SOCKET, 33, 16 << 20)      # SO_RCVBUFFORCE
    except OSError: s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 16 << 20)
    s.bind((a.iface, 0)); s.settimeout(0.05)
    buf = bytearray(SNAP); end = time.time() + a.seconds; w0, c0 = time.time(), time.process_time(); pk_ns = 0; n = 0
    while True:
        try:
            wire = s.recv_into(buf, SNAP, MSG_TRUNC)
        except (TimeoutError, socket.timeout):
            t = time.time(); ex.tick(t)
            if t >= end: break
            continue
        t = time.time(); q = time.perf_counter_ns()
        ex.packet(t, buf, min(wire, SNAP), wire)
        n += 1; pk_ns += time.perf_counter_ns() - q
        if t >= end: break
    got, drop = struct.unpack("II", s.getsockopt(263, 6, 8))  # SOL_PACKET, PACKET_STATISTICS
    wall = time.time() - w0; cpu = (time.process_time() - c0) / wall * 100
    import csv
    with open(f"{a.out}/{a.tag}_alerts.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["window", "decided", "peer", "pkts_in", "label", "forwarded", "vector_us", "infer_us"]); w.writerows(log)
    v = np.array([r[6] + r[7] for r in log]) if log else np.array([np.nan])
    js = dict(tag=a.tag, packets=n, dropped=int(drop), windows=len(log), cpu_percent=round(cpu, 1),
              mean_packet_us=pk_ns / max(n, 1) / 1e3, decision_p50_us=float(np.median(v)), decision_p99_us=float(np.quantile(v, .99)))
    json.dump(js, open(f"{a.out}/{a.tag}_ids.json", "w"), indent=1); print(js)


if __name__ == "__main__":
    main()
