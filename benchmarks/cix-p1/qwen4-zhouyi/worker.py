#!/usr/bin/env python3
"""Local, single-job Zhouyi worker for Qwen4 Q4_K down-projection tiles."""

import argparse
import ctypes as C
import json
import os
import re
import socket
import struct
from pathlib import Path

from screen import available, library, read_expert


def receive(conn, size):
    buf = bytearray(size)
    view = memoryview(buf)
    while view:
        got = conn.recv_into(view)
        if not got:
            raise EOFError
        view = view[got:]
    return buf


class Engine:
    def __init__(self, np, lib, model, profile):
        from extra.zhouyi import gemm_fp16 as layout
        from extra.zhouyi.ops import gemm_gs
        from tinygrad import Device, Tensor, dtypes

        self.np, self.lib, self.layout = np, lib, layout
        self.dev = Device['ZHOUYI']
        self.raw = self.dev.raw
        self.raw.require_zero_copy('Qwen4 serving worker')
        self.panel = 660480
        chunk = self.raw.WSLOT_CHUNK
        self.span = (4*self.panel + chunk - 1)//chunk*chunk
        self.weights, self.mapping = self.raw.wbuf_alloc(len(profile)*self.span)
        self.banks = {}
        for bank, (name, experts) in enumerate(profile.items()):
            self.banks[name] = (bank, experts)
            for i, expert in enumerate(experts):
                weight, k, n = read_expert(lib, model, int(name.split('.')[1]), 12, expert)
                if (k, n) != (512, 2048):
                    raise RuntimeError('unsupported weight shape')
                u, a, b = layout.q4k_split(np.frombuffer(weight, np.uint8).reshape(2048, 2, 144))
                packed = np.concatenate([layout.pack_b_group_q4m(u, a, b, j, 3) for j in range(43)])
                if packed.nbytes != self.panel:
                    raise RuntimeError('unexpected panel size')
                start = bank*self.span + i*self.panel
                self.mapping[start:start+self.panel] = memoryview(packed)
        self.slot, addr = self.raw.slot_alloc(self.span)
        self.bank = None
        b = Tensor.from_blob(addr, (self.span,), device='ZHOUYI', dtype=dtypes.uint8)
        a = Tensor.empty(4*24*512, device='ZHOUYI', dtype=dtypes.uint16)
        self.cstride = 43*2*3*192
        c = Tensor.empty(4*self.cstride, device='ZHOUYI', dtype=dtypes.float32)
        out = gemm_gs(a, b, out=c, ks=32, ns=3, nrb=2, nslices=4, ngroups=43, heads=4,
                      a_stride=24*512, b_stride=self.panel, c_stride=self.cstride, piece=2,
                      b8=True, bscale=True, q8=5)
        items = out.schedule()
        if len(items) != 1:
            raise RuntimeError('expected one matrix operation')
        self.job = items[0]
        self.job.lower()
        self.a, self.c = a._buffer(), c._buffer()
        self.blocks = np.dtype([('scale', '<f4'), ('codes', 'i1', 256), ('sums', '<i2', 16)])
        self.staged = np.empty((4, 24*512), np.uint16)
        self.readback = np.empty(4*self.cstride, np.float32)
        self.output = np.empty((4, 2048, 24), np.float32)

    def run(self, name, experts, payload):
        bank = self.banks.get(name)
        if bank is None or experts != bank[1]:
            return None
        np = self.np
        if self.bank != bank[0]:
            self.raw.slot_map(self.slot, self.weights, bank[0]*self.span, self.span)
            self.bank = bank[0]
        blocks = np.frombuffer(payload, self.blocks).reshape(4, 24, 2)
        x = (blocks['scale'][..., None] * blocks['codes']).astype(np.float16).reshape(4, 24, 512)
        for h in range(4):
            self.staged[h] = self.layout.pack_a_slices(x[h], 32).reshape(-1)
        self.a.copyin(memoryview(self.staged).cast('B'))
        self.job.run(wait=True, do_update_stats=False)
        self.dev.synchronize()
        self.c.copyout(memoryview(self.readback).cast('B'))
        self.lib.matrix_unpack(4, 2048, 24, 43, 2, 3, self.readback.ctypes.data, self.output.ctypes.data)
        return np.ascontiguousarray(self.output.transpose(0, 2, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('socket', 'library', 'model', 'profile'):
        parser.add_argument('--' + arg, required=True, type=Path)
    args = parser.parse_args()
    if not available():
        parser.exit(2, 'Zhouyi unavailable\n')
    with args.profile.open('rb') as f:
        profile = json.loads(f.read(65537))
    if not isinstance(profile, dict) or not 1 <= len(profile) <= 40:
        parser.error('expected 1 to 40 layers')
    for name, ids in profile.items():
        if not re.fullmatch(r'blk\.(?:[0-9]|[1-3][0-9])\.ffn_down_exps\.weight', name) or not isinstance(ids, list) or len(ids) != 4 or any(type(e) is not int or not 0 <= e < 256 for e in ids) or len(set(ids)) != len(ids):
            parser.error('invalid layer profile')
    parent = args.socket.parent.stat()
    if not args.socket.is_absolute() or parent.st_uid != os.geteuid() or parent.st_mode & 0o077:
        parser.error('socket needs a private runtime directory')
    os.umask(0o077)
    os.environ.update(DEV='ZHOUYI', ZHOUYI_CORES='3', ZHOUYI_CHAIN_MAX='1', AIPU_JOB_TIMEOUT='3',
                      CACHELEVEL='0', ZHOUYI_GM='0', ZHOUYI_GEMM_GB='0', ZHOUYI_GEMM_DRAIN='dma', OPENBLAS_NUM_THREADS='1')
    import numpy as np
    lib = library(args.library)
    lib.matrix_unpack.argtypes = [C.c_int]*6 + [C.c_void_p]*2
    lib.matrix_unpack.restype = None
    engine = Engine(np, lib, args.model, profile)
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(args.socket))
        try:
            listener.listen(1)
            print('Zhouyi worker ready', flush=True)
            while True:
                conn, _ = listener.accept()
                with conn:
                    conn.settimeout(0.012)
                    try:
                        if struct.unpack('3i', conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))[1] != os.geteuid():
                            continue
                        magic, name, *ids = struct.unpack('<8s64s4i', receive(conn, 88))
                        if magic != b'ZQ4TILE1':
                            continue
                        payload = receive(conn, 4*24*2*292)
                        name = name.rstrip(b'\0').decode('ascii')
                    except (OSError, EOFError, UnicodeError):
                        continue
                    # A device exception terminates the worker. Never retry a submission.
                    result = engine.run(name, ids, payload)
                    if result is not None and os.getenv('LLAMA_ZHOUYI_TRACE') == '1':
                        print(f'Zhouyi hit {name} {ids}', flush=True)
                    try:
                        conn.sendall(b'\x00' if result is None else b'\x01')
                        if result is not None:
                            conn.sendall(memoryview(result).cast('B'))
                    except OSError:
                        pass
        finally:
            args.socket.unlink()


if __name__ == '__main__':
    main()
