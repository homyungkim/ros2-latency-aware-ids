"""ROS 2 traffic features. The SAME code is used offline (pcap) and online (raw socket).

Unit of analysis: one remote peer of the protected robot controller in one 0.5 s window.
State per peer is constant-size apart from small sets, so a flood does not create one flow per packet.
No address, port number, GUID or timestamp is used as a feature; only counts, sizes, rates and ratios.
"""
import math, socket, struct

WIN = 0.5          # s
SNAP = 200         # bytes of each packet that are parsed (headers only)
FEATURES = [
    "pkts_in", "pkts_out", "bytes_in", "bytes_out", "len_in_mean", "len_in_std", "len_in_max",
    "iat_in_mean", "iat_in_std", "iat_in_max", "n_sport", "n_dport", "tcp_in", "udp_in",
    "syn_in", "ack_in", "rst_out", "icmp_out", "out_in_ratio",
    "rtps_in_ratio", "meta_in_ratio", "rtps_data_in", "rtps_hb_in", "rtps_ack_in",
    "rtps_data_out", "rtps_hb_out", "rtps_ack_out", "n_participants"]


class Win:
    __slots__ = ("n", "nin", "nout", "bin", "bout", "s2", "mx", "tl", "i1", "i2", "ix", "sp", "dp",
                 "tcp", "udp", "syn", "ack", "rst", "icmp", "rt", "meta", "dI", "hI", "aI", "dO", "hO", "aO", "gp")

    def __init__(self):
        for s in self.__slots__:
            setattr(self, s, 0)
        self.tl = None
        self.sp, self.dp, self.gp = set(), set(), set()

    def vector(self):
        n = self.nin
        m = self.bin / n if n else 0.0
        sd = math.sqrt(max(self.s2 / n - m * m, 0.0)) if n else 0.0
        k = n - 1
        im = self.i1 / k if k > 0 else WIN
        isd = math.sqrt(max(self.i2 / k - im * im, 0.0)) if k > 0 else 0.0
        return [n, self.nout, self.bin, self.bout, m, sd, self.mx, im, isd, self.ix if k > 0 else WIN,
                len(self.sp), len(self.dp), self.tcp, self.udp, self.syn, self.ack, self.rst, self.icmp,
                self.nout / (n + 1.0), self.rt / n if n else 0.0, self.meta / n if n else 0.0,
                self.dI, self.hI, self.aI, self.dO, self.hO, self.aO, len(self.gp)]


def _rtps(b, o, end):
    """Count DATA / HEARTBEAT / ACKNACK submessages visible in the first SNAP bytes."""
    d = h = a = 0
    p = o + 20
    while p + 4 <= end:
        sid, fl = b[p], b[p + 1]
        ln = b[p + 2] | (b[p + 3] << 8) if fl & 1 else (b[p + 2] << 8) | b[p + 3]
        if sid == 0x15 or sid == 0x16: d += 1
        elif sid == 0x07: h += 1
        elif sid == 0x06: a += 1
        if ln == 0: break
        p += 4 + ln
    return d, h, a


class Extractor:
    def __init__(self, me, emit):
        self.me = socket.inet_aton(me)
        self.emit = emit                    # emit(window_index, peer_ip, Win)
        self.w, self.cur = {}, None
        self.packets = 0

    def tick(self, t):
        """Close the current window when time has moved past it."""
        k = int(t / WIN)
        if self.cur is None:
            self.cur = k
        elif k > self.cur:
            old, idx = self.w, self.cur
            self.w, self.cur = {}, k
            for ip, s in old.items():
                self.emit(idx, socket.inet_ntoa(ip), s)

    def packet(self, t, b, cap, wire):
        """b: Ethernet frame (at least cap valid bytes); wire: original length."""
        self.tick(t)
        if cap < 34 or b[12] != 8 or b[13] != 0:      # IPv4 only
            return
        self.packets += 1
        src, dst = bytes(b[26:30]), bytes(b[30:34])
        if src == self.me:
            if dst[0] >= 224: return                  # own multicast announcements have no peer
            peer, inn = dst, False
        else:
            peer, inn = src, True
        s = self.w.get(peer)
        if s is None:
            s = self.w[peer] = Win()
        ln = wire - 14
        pr = b[23]
        l4 = 14 + (b[14] & 15) * 4
        frag = ((b[20] & 31) << 8) | b[21]
        if inn:
            s.nin += 1; s.bin += ln; s.s2 += ln * ln
            if ln > s.mx: s.mx = ln
            if s.tl is not None:
                d = t - s.tl
                if d < 0: d = 0.0
                s.i1 += d; s.i2 += d * d
                if d > s.ix: s.ix = d
            s.tl = t
        else:
            s.nout += 1; s.bout += ln
        if frag:                                       # later IP fragments carry no L4 header
            if inn and pr == 17: s.udp += 1
            return
        if pr == 17 and cap >= l4 + 8:
            if inn:
                s.udp += 1
                dp = (b[l4 + 2] << 8) | b[l4 + 3]
                s.sp.add((b[l4] << 8) | b[l4 + 1]); s.dp.add(dp)
            o = l4 + 8
            if cap >= o + 20 and b[o] == 82 and b[o + 1] == 84 and b[o + 2] == 80 and b[o + 3] == 83:   # "RTPS"
                d, h, a = _rtps(b, o, cap)
                if inn:
                    s.rt += 1; s.dI += d; s.hI += h; s.aI += a
                    q = (dp - 7400) % 250              # RTPS port mapping: 0 and even offsets >= 10 are discovery
                    if q == 0 or (q >= 10 and q % 2 == 0): s.meta += 1
                    s.gp.add(bytes(b[o + 8:o + 20]))
                else:
                    s.dO += d; s.hO += h; s.aO += a
        elif pr == 6 and cap >= l4 + 14:
            fg = b[l4 + 13]
            if inn:
                s.tcp += 1
                s.sp.add((b[l4] << 8) | b[l4 + 1]); s.dp.add((b[l4 + 2] << 8) | b[l4 + 3])
                if fg & 2: s.syn += 1
                if fg & 16: s.ack += 1
            elif fg & 4:
                s.rst += 1
        elif pr == 1 and not inn:
            s.icmp += 1


def read_pcap(path):
    """Yield (time, frame bytes, captured length, wire length) from a classic little-endian pcap file."""
    with open(path, "rb") as f:
        h = f.read(24)
        magic = struct.unpack("<I", h[:4])[0]
        if magic not in (0xA1B2C3D4, 0xA1B23C4D):
            raise ValueError(f"{path}: not a little-endian pcap file")
        if struct.unpack("<I", h[20:24])[0] != 1:
            raise ValueError(f"{path}: link type is not Ethernet")
        div = 1e9 if magic == 0xA1B23C4D else 1e6
        while True:
            r = f.read(16)
            if len(r) < 16: return
            s, u, cap, wire = struct.unpack("<IIII", r)
            b = f.read(cap)
            if len(b) < cap: return
            yield s + u / div, b, min(cap, SNAP), wire
