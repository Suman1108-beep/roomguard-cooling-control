"""Versioned candidate-frame transport, with CRC, age and sequence validation.

CRC detects accidental corruption; it is not cryptographic authentication.
Ticks use an agreed session-local epoch. A sequence wrap requires a new session.
"""
import struct
import zlib

HEADER = struct.Struct('<4sIIBHh')
RECORD = struct.Struct('<hHhB')
N = 7


def encode_frame(sequence, tick, packed, healthy=True, budget=200, minimum=1):
    if len(packed) != N or not 1 <= minimum <= 32767:
        raise ValueError('Invalid candidate count or minimum benefit')
    payload = HEADER.pack(b'RG01', sequence, tick, bool(healthy), budget, minimum)
    payload += b''.join(RECORD.pack(*row) for row in packed)
    return payload + struct.pack('<I', zlib.crc32(payload))


class FrameReceiver:
    def __init__(self, max_age=0):
        self.max_age = max_age
        self.last_sequence = -1

    def receive(self, packet, now):
        if len(packet) != HEADER.size + N * RECORD.size + 4:
            raise ValueError('Frame length')
        payload = packet[:-4]
        if zlib.crc32(payload) != struct.unpack('<I', packet[-4:])[0]:
            raise ValueError('CRC mismatch')
        magic, sequence, tick, healthy, budget, minimum = HEADER.unpack_from(payload)
        if magic != b'RG01' or healthy not in (0, 1) or minimum < 1:
            raise ValueError('Invalid frame fields')
        if sequence <= self.last_sequence:
            raise ValueError('Duplicate or reordered sequence')
        if not 0 <= now - tick <= self.max_age:
            raise ValueError('Stale or future frame')
        rows = [RECORD.unpack_from(payload, HEADER.size + i * RECORD.size) for i in range(N)]
        if any(row[3] > N for row in rows):
            raise ValueError('Unsupported action code')
        self.last_sequence = sequence
        return dict(packed=rows, healthy=bool(healthy), budget=budget, minimum=minimum)
