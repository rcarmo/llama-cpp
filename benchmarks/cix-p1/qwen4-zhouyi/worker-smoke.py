#!/usr/bin/env python3
"""Exercise the worker's real request protocol against the native routed CPU graph."""
import ctypes as C
import json
import os
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from screen import CPUS, library, read_expert
from worker import receive


def main():
    model, lib_path = map(Path, sys.argv[1:])
    name = 'blk.1.ffn_down_exps.weight'
    experts = [14, 22, 23, 24]
    path = Path.cwd() / 'test.sock'
    profile = Path('test-profile.json')
    profile.write_text(json.dumps({name: experts}))
    os.sched_setaffinity(0, CPUS)
    lib = library(lib_path)
    weights = C.create_string_buffer(4*2048*2*144)
    for i, expert in enumerate(experts):
        w, k, n = read_expert(lib, model, 1, 12, expert)
        assert (k, n) == (512, 2048)
        C.memmove(C.byref(weights, i*len(w)), w, len(w))
    graph = lib.routed_cpu_create(12, 512, 2048, 24, 4, weights)
    if not graph:
        raise RuntimeError('CPU graph creation failed')
    worker = subprocess.Popen([sys.executable, '-B', 'worker.py', '--socket', str(path), '--profile', str(profile), '--library', str(lib_path), '--model', str(model)])
    try:
        until = time.monotonic() + 10
        while not path.exists():
            if worker.poll() is not None or time.monotonic() > until:
                raise RuntimeError('worker did not start')
            time.sleep(.025)
        rng = np.random.default_rng(16)
        for i in range(3):
            x = rng.uniform(-0.2, 0.2, (4, 24, 512)).astype(np.float32)
            q = C.create_string_buffer(4*24*2*292)
            lib.expert_pack(512, 4*24, x.ctypes.data, q)
            ref = np.empty((4, 2048, 24), np.float32)
            if lib.routed_cpu_run(graph, x.ctypes.data, ref.ctypes.data):
                raise RuntimeError('CPU graph failed')
            with socket.socket(socket.AF_UNIX) as conn:
                conn.settimeout(4)
                conn.connect(str(path))
                begin = time.perf_counter_ns()
                conn.sendall(struct.pack('<8s64s4i', b'ZQ4TILE1', name.encode(), *experts) + q.raw)
                if receive(conn, 1) != b'\x01':
                    raise RuntimeError('worker missed a resident tile')
                got = np.frombuffer(receive(conn, 4*24*2048*4), '<f4').reshape(4, 24, 2048)
                elapsed = (time.perf_counter_ns() - begin)/1e6
            err = float(np.linalg.norm(got.transpose(0, 2, 1) - ref)/np.linalg.norm(ref))
            if not np.isfinite(err) or err > .002:
                raise RuntimeError(f'worker numerical error {err}')
            print(f'worker sample={i} ms={elapsed:.3f} nrmse={err:.6g}', flush=True)
        with socket.socket(socket.AF_UNIX) as conn:
            conn.settimeout(4)
            conn.connect(str(path))
            conn.sendall(struct.pack('<8s64s4i', b'ZQ4TILE1', name.encode(), 1, 2, 3, 4) + q.raw)
            if receive(conn, 1) != b'\x00':
                raise RuntimeError('unexpected cache hit')
    finally:
        # Completed jobs were drained before returning each response.
        worker.terminate()
        worker.wait(timeout=4)
        lib.routed_cpu_free(graph)


if __name__ == '__main__':
    main()
