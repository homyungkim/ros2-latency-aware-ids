"""pcap + run metadata -> labelled window table. Labels come from the known attacker address and start time."""
import glob, json, os, sys
import pandas as pd
from features import Extractor, FEATURES, WIN, read_pcap

ME, ATTACKER = "172.30.7.10", "172.30.7.13"


def one(meta_path):
    m = json.load(open(meta_path, encoding="utf-8-sig"))
    base = meta_path[:-len("_meta.json")]
    t0 = None
    if m["attack"] != "none":
        t0 = float(open(base + "_attack_start.txt").read().split()[0])
    rows = []

    def emit(k, ip, s):
        ts = k * WIN
        if ip == ATTACKER:
            if t0 is None: return                       # container idle in benign runs
            if ts < t0: return                          # window that straddles the start is dropped
            y = m["attack"]
        else:
            y = "benign"
        rows.append([m["tag"], m["rep"], m["profile"], m["attack"], m["level"], ip, ts, y] + s.vector())
    ex = Extractor(ME, emit); last = None
    for t, b, cap, wire in read_pcap(base + ".pcap"):
        ex.packet(t, b, cap, wire); last = t
    if m["attack"] != "none" and not any(r[7] != "benign" for r in rows):
        print("WARNING: no attack traffic in", m["tag"])
    if last is None: print("WARNING: empty capture", m["tag"])
    return rows


if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    rows = []
    for p in sorted(glob.glob(os.path.join(src, "*_meta.json"))):
        r = one(p); rows += r; print(os.path.basename(p), len(r))
    df = pd.DataFrame(rows, columns=["tag", "rep", "profile", "attack", "level", "peer", "t", "y"] + FEATURES)
    df.to_parquet(out); print(df.groupby(["y", "level"]).size())
