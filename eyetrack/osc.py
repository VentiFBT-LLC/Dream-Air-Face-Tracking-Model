"""Minimal OSC sender (no extra packages)."""
import socket
import struct


def _pad(b):
    return b + b"\0" * (4 - len(b) % 4)


def message(address, *args):
    tags = ","
    data = b""
    for a in args:
        if isinstance(a, bool):
            tags += "T" if a else "F"
        elif isinstance(a, int):
            tags += "i"
            data += struct.pack(">i", a)
        else:
            tags += "f"
            data += struct.pack(">f", float(a))
    return _pad(address.encode()) + _pad(tags.encode()) + data


def parse(packet):
    """Decodes one OSC message (for tests). Returns (address, [args])."""
    def read_str(i):
        j = packet.index(b"\0", i)
        s = packet[i:j].decode()
        return s, (j // 4 + 1) * 4
    addr, i = read_str(0)
    tags, i = read_str(i)
    out = []
    for t in tags[1:]:
        if t == "f":
            out.append(struct.unpack(">f", packet[i:i + 4])[0]); i += 4
        elif t == "i":
            out.append(struct.unpack(">i", packet[i:i + 4])[0]); i += 4
        elif t in "TF":
            out.append(t == "T")
    return addr, out


class OscSender:
    def __init__(self, host, port):
        self.addr = (host, int(port))
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, address, *args):
        try:
            self.sock.sendto(message(address, *args), self.addr)
        except OSError:
            pass

    def close(self):
        self.sock.close()
