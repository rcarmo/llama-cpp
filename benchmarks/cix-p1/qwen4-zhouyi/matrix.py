#!/usr/bin/env python3
"""Compare a packed Zhouyi matrix-unit down projection with native MUL_MAT_ID."""

import argparse
import ctypes as C
import os
import statistics
import time
from contextlib import ExitStack
from pathlib import Path

from screen import CPUS, available, library, read_expert


def error(np, got, ref):
    if not np.isfinite(got).all() or not np.isfinite(ref).all():
        raise RuntimeError('non-finite output or reference')
    delta = got.astype(np.float64) - ref
    rms = np.sqrt(np.mean(delta**2))
    ref_rms = np.sqrt(np.mean(ref**2))
    peak = np.max(np.abs(ref))
    return float(rms), float(rms / ref_rms), float(np.max(np.abs(delta)) / peak)


class Matrix:
    def __init__(self, np, lib, weights, k, n, rows, pack):
        from extra.zhouyi import gemm_fp16 as layout
        from extra.zhouyi.ops import GemmGSRunner, gemm_gs
        from tinygrad import Device, Tensor, dtypes

        self.np, self.lib, self.layout = np, lib, layout
        self.k, self.n, self.rows = k, n, rows
        self.heads = len(weights)
        self.ns, self.ks = 3, 32
        self.ng = (n + 16*self.ns - 1) // (16*self.ns)
        self.nrb = ((rows + 23) // 24) * 2
        self.astride = 12*self.nrb*k
        self.cstride = self.ng*self.nrb*self.ns*192
        q8, pack_b = (5, layout.pack_b_group_q4m) if pack == 'q4m' else (3, layout.pack_b_group_q4f)
        start = time.perf_counter_ns()
        panels = []
        for weight in weights:
            u, a, b = layout.q4k_split(np.frombuffer(weight, np.uint8).reshape(n, k//256, 144))
            panels.append(np.concatenate([pack_b(u, a, b, j, self.ns) for j in range(self.ng)]))
        bstaging = np.ascontiguousarray(panels).reshape(-1)
        self.pack_ms = (time.perf_counter_ns() - start) / 1e6
        start = time.perf_counter_ns()
        a = Tensor.empty(self.heads*self.astride, device='ZHOUYI', dtype=dtypes.uint16)
        b = Tensor(bstaging, device='ZHOUYI').realize()
        c = Tensor.empty(self.heads*self.cstride, device='ZHOUYI', dtype=dtypes.float32)
        self.upload_ms = (time.perf_counter_ns() - start) / 1e6
        self.bytes = bstaging.nbytes
        out = gemm_gs(a, b, out=c, ks=self.ks, ns=self.ns, nrb=self.nrb, nslices=k//128,
                      ngroups=self.ng, heads=self.heads, a_stride=self.astride, b_stride=panels[0].nbytes,
                      c_stride=self.cstride, piece=2, b8=True, bscale=True, q8=q8)
        items = out.schedule()
        if len(items) != 1 or not isinstance(items[0].lower().prg, GemmGSRunner):
            raise RuntimeError('expected one Zhouyi matrix operation')
        self.item = items[0]
        self.a, self.c = a._buffer(), c._buffer()
        self.raw = np.empty(self.heads*self.cstride, dtype=np.float32)
        self.output = np.empty((self.heads, n, rows), dtype=np.float32)
        self.padded = np.zeros((self.heads, self.nrb*12, k), dtype=np.float16)
        self.staged = np.empty((self.heads, self.astride), dtype=np.uint16)
        self.dev = Device['ZHOUYI']
        print(f'matrix={self.item.prg.display_name} resident_bytes={self.bytes}', flush=True)

    def run(self, x, *, native=False, poison=False):
        if poison:
            self.raw.fill(float('nan'))
            self.c.copyin(memoryview(self.raw).cast('B'))
        start = time.perf_counter_ns()
        self.padded[:, :self.rows, :] = x
        for i in range(self.heads):
            self.staged[i] = self.layout.pack_a_slices(self.padded[i], self.ks).reshape(-1)
        self.a.copyin(memoryview(self.staged).cast('B'))
        packed = time.perf_counter_ns()
        wait = self.item.run(wait=True, do_update_stats=False)
        self.dev.synchronize()
        ready = time.perf_counter_ns()
        self.c.copyout(memoryview(self.raw).cast('B'))
        read = time.perf_counter_ns()
        if native:
            self.lib.matrix_unpack(self.heads, self.n, self.rows, self.ng, self.nrb, self.ns,
                                   self.raw.ctypes.data, self.output.ctypes.data)
        else:
            for h in range(self.heads):
                tiles = self.raw[h*self.cstride:(h+1)*self.cstride].reshape(self.ng, self.nrb, self.ns, 3, 4, 4, 4)
                decoded = tiles.transpose(1, 3, 5, 0, 2, 4, 6).reshape(self.nrb*12, self.ng*self.ns*16)
                self.output[h] = decoded[:self.rows, :self.n].T
        end = time.perf_counter_ns()
        return self.output, ((packed-start)/1e6, (ready-packed)/1e6, (read-ready)/1e6, (end-read)/1e6, wait*1000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--rows', type=int, choices=(24, 32, 48, 96), required=True)
    parser.add_argument('--expert', type=int, default=0)
    parser.add_argument('--groups', type=int, choices=(1, 4, 8), default=8)
    parser.add_argument('--pack', choices=('q4m', 'q4f'), default='q4m')
    parser.add_argument('--npu', action='store_true')
    parser.add_argument('--require-npu', action='store_true')
    args = parser.parse_args()
    if args.require_npu and not args.npu:
        parser.error('--require-npu requires --npu')
    use_npu = args.npu and available()
    if not use_npu and args.require_npu:
        parser.exit(2, 'Zhouyi unavailable: need a bound and accessible /dev/aipu\n')
    experts = [args.expert + 7*g for g in range(args.groups)]
    if not (0 <= experts[0] <= experts[-1] < 256):
        parser.error('expert IDs must be in [0, 255]')
    print(f'route={"matrix" if use_npu else "CPU"} rows={args.rows} experts={experts} stream={args.pack}', flush=True)
    if not set(CPUS).issubset(os.sched_getaffinity(0)):
        parser.error(f'A720 controls need CPUs {CPUS} accessible')
    os.sched_setaffinity(0, CPUS)
    os.environ.update(OMP_PLACES=','.join(f'{{{cpu}}}' for cpu in CPUS), OMP_PROC_BIND='close',
                      OMP_DYNAMIC='FALSE', OMP_WAIT_POLICY='PASSIVE', OPENBLAS_NUM_THREADS='1')
    if use_npu:
        os.environ.update(DEV='ZHOUYI', ZHOUYI_CORES='3', ZHOUYI_CHAIN_MAX='1', AIPU_JOB_TIMEOUT='3',
                          CACHELEVEL='0', ZHOUYI_GM='0', ZHOUYI_GEMM_GB='0', ZHOUYI_GEMM_DRAIN='dma')
    import numpy as np
    lib = library(args.library)
    lib.expert_dequantize.argtypes = [C.c_int, C.c_int, C.c_int, C.c_void_p, C.c_void_p]
    lib.expert_dequantize.restype = None
    lib.matrix_unpack.argtypes = [C.c_int]*6 + [C.c_void_p]*2
    lib.matrix_unpack.restype = None
    weights = [read_expert(lib, args.model, 1, 12, e) for e in experts]
    _, k, n = weights[0]
    if (k, n) != (512, 2048) or any((kk, nn) != (k, n) for _, kk, nn in weights):
        raise RuntimeError('expected Qwen4 down-projection shape')
    weights = [w for w, _, _ in weights]
    full = C.create_string_buffer(sum(len(w) for w in weights))
    dequant = np.empty((args.groups, n, k), dtype=np.float32)
    for i, w in enumerate(weights):
        C.memmove(C.byref(full, i*len(w)), w, len(w))
        lib.expert_dequantize(12, k, n, w, dequant[i].ctypes.data)
    w64 = dequant.astype(np.float64)
    rng = np.random.default_rng(535)
    xs = [rng.uniform(-1, 1, size=(args.groups, args.rows, k)).astype(np.float32) for _ in range(2)]
    ref = [w64 @ x.astype(np.float64).transpose(0, 2, 1) for x in xs]
    ref16 = [w64 @ x.astype(np.float16).astype(np.float64).transpose(0, 2, 1) for x in xs]
    got_cpu = np.empty(ref[0].shape, dtype=np.float32)
    arms = ('cpu_graph', 'matrix_numpy', 'matrix_native') if use_npu else ('cpu_graph',)
    timing, usage, errors = ({a: [] for a in arms} for _ in range(3))
    parts, hardware_errors, native_diff = ({a: [] for a in arms[1:]} for _ in range(3))
    with ExitStack() as cleanup:
        routed = lib.routed_cpu_create(12, k, n, args.rows, args.groups, full)
        if not routed:
            raise RuntimeError('cannot initialise CPU routed graph')
        cleanup.callback(lib.routed_cpu_free, routed)
        matrix = Matrix(np, lib, weights, k, n, args.rows, args.pack) if use_npu else None
        for i in range(9):  # two warm-ups and seven scored paired repetitions
            x = xs[i % 2]
            compared = {}
            # Rotate order across the CPU and the two readback implementations.
            shift = i % len(arms)
            for arm in arms[shift:] + arms[:shift]:
                cpu = time.process_time_ns()
                start = time.perf_counter_ns()
                if arm != 'cpu_graph':
                    got, phases = matrix.run(x, native=arm == 'matrix_native', poison=i < 2)
                else:
                    if lib.routed_cpu_run(routed, x.ctypes.data, got_cpu.ctypes.data):
                        raise RuntimeError('CPU routed graph failed')
                    got = got_cpu
                elapsed = (time.perf_counter_ns() - start) / 1e6
                consumed = (time.process_time_ns() - cpu) / 1e6
                err = error(np, got, ref[i % 2])
                errors[arm].append(err)
                if arm != 'cpu_graph':
                    hw = error(np, got, ref16[i % 2])
                    hardware_errors[arm].append(hw)
                    compared[arm] = got.copy()
                    if hw[1] > 0.0015 or hw[2] > 0.003:
                        raise RuntimeError(f'matrix differs from FP16-activation reference: {hw}')
                if i >= 2:
                    timing[arm].append(elapsed)
                    usage[arm].append(consumed)
                    if arm != 'cpu_graph':
                        parts[arm].append(phases)
            for arm, got in compared.items():
                native_diff[arm].append(error(np, got, got_cpu)[1])
    for arm in arms:
        vals = timing[arm]
        err = tuple(max(x) for x in zip(*errors[arm]))
        print(f'{arm}: median_ms={statistics.median(vals):.3f} range_ms={min(vals):.3f}..{max(vals):.3f}'
              f' cpu_ms={statistics.median(usage[arm]):.3f} rms={err[0]:.4g} nrmse_vs_f32={err[1]:.4g}'
              f' max_error_over_peak={err[2]:.4g}', flush=True)
    if matrix:
        print(f'weights_pack_ms={matrix.pack_ms:.3f} weights_upload_ms={matrix.upload_ms:.3f}', flush=True)
    for arm in arms[1:]:
        pack, launch, read, unpack, wait = (statistics.median(x) for x in zip(*parts[arm]))
        print(f'{arm} phases_ms input={pack:.3f} launch={launch:.3f} read={read:.3f} unpack={unpack:.3f} device_wait={wait:.3f}', flush=True)
        print(f'{arm} nrmse_vs_cpu={max(native_diff[arm]):.4g}'
              f' vs_fp16_ref_nrmse={max(x[1] for x in hardware_errors[arm]):.4g}'
              f' vs_fp16_ref_max_over_peak={max(x[2] for x in hardware_errors[arm]):.4g}'
              f' fp16_input_nrmse={max(error(np, a, b)[1] for a, b in zip(ref16, ref)):.4g}', flush=True)


if __name__ == '__main__':
    main()
