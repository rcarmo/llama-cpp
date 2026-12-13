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
    def __init__(self, np, lib, banks, k, n, rows, pack):
        from extra.zhouyi import gemm_fp16 as layout
        from extra.zhouyi.ops import GemmGSRunner, gemm_gs
        from tinygrad import Device, Tensor, dtypes

        self.np, self.lib, self.layout = np, lib, layout
        self.k, self.n, self.rows = k, n, rows
        self.heads = len(banks[0])
        self.ns, self.ks = 3, 32
        self.ng = (n + 16*self.ns - 1) // (16*self.ns)
        self.nrb = ((rows + 23) // 24) * 2
        self.astride = 12*self.nrb*k
        self.cstride = self.ng*self.nrb*self.ns*192
        q8, pack_b = (5, layout.pack_b_group_q4m) if pack == 'q4m' else (3, layout.pack_b_group_q4f)

        def stage(weights):
            panels = []
            for weight in weights:
                u, a, b = layout.q4k_split(np.frombuffer(weight, np.uint8).reshape(n, k//256, 144))
                panels.append(np.concatenate([pack_b(u, a, b, j, self.ns) for j in range(self.ng)]))
            return np.ascontiguousarray(panels).reshape(-1)

        start = time.perf_counter_ns()
        packed = [stage(weights) for weights in banks]
        stride = packed[0].nbytes // self.heads
        self.pack_ms = (time.perf_counter_ns() - start) / 1e6
        start = time.perf_counter_ns()
        a = Tensor.empty(self.heads*self.astride, device='ZHOUYI', dtype=dtypes.uint16)
        self.dev = Device['ZHOUYI']
        self.window = None
        self.bytes = packed[0].nbytes
        if len(packed) == 1:
            b = Tensor(packed[0], device='ZHOUYI').realize()
        else:
            raw = self.dev.raw
            raw.require_zero_copy('Qwen4 matrix window diagnostic')
            chunk = raw.WSLOT_CHUNK
            bank_stride = (self.bytes + chunk - 1) // chunk * chunk
            wid, mapping = raw.wbuf_alloc(bank_stride * len(packed))
            self.mapping = mapping
            for i, bank in enumerate(packed):
                mapping[i*bank_stride:i*bank_stride + self.bytes] = memoryview(bank)
            sid, addr = raw.slot_alloc(bank_stride)
            self.window = (sid, wid, bank_stride)
            b = Tensor.from_blob(addr, (self.bytes,), device='ZHOUYI', dtype=dtypes.uint8)
            print(f'window_bytes={bank_stride} pinned_bytes={bank_stride * len(packed)}', flush=True)
        c = Tensor.empty(self.heads*self.cstride, device='ZHOUYI', dtype=dtypes.float32)
        self.upload_ms = (time.perf_counter_ns() - start) / 1e6
        out = gemm_gs(a, b, out=c, ks=self.ks, ns=self.ns, nrb=self.nrb, nslices=k//128,
                      ngroups=self.ng, heads=self.heads, a_stride=self.astride, b_stride=stride,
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
        print(f'matrix={self.item.prg.display_name} resident_bytes={self.bytes}', flush=True)

    def close_window(self):
        if self.window:
            sid, wid, _ = self.window
            self.dev.raw.slot_free(sid)
            self.mapping.close()
            self.dev.raw.wbuf_free(wid)
            self.window = None

    def run(self, x, *, bank=0, native=False, poison=False):
        if poison:
            self.raw.fill(float('nan'))
            self.c.copyin(memoryview(self.raw).cast('B'))
        start = time.perf_counter_ns()
        if self.window:
            sid, wid, span = self.window
            self.dev.raw.slot_map(sid, wid, bank*span, span)
        mapped = time.perf_counter_ns()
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
        return self.output, ((mapped-start)/1e6, (packed-mapped)/1e6, (ready-packed)/1e6, (read-ready)/1e6, (end-read)/1e6, wait*1000)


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
    parser.add_argument('--window', action='store_true', help='alternate two packed weight banks at one device address')
    parser.add_argument('--fixture', type=Path, help='temporary four-expert activation fixture from route-screen')
    args = parser.parse_args()
    if args.fixture and (args.window or args.rows != 24 or args.groups != 4):
        parser.error('--fixture requires four experts, 24 rows and no --window')
    if args.window and not args.require_npu:
        parser.error('--window requires --require-npu')
    if args.require_npu and not args.npu:
        parser.error('--require-npu requires --npu')
    use_npu = args.npu and available()
    if not use_npu and args.require_npu:
        parser.exit(2, 'Zhouyi unavailable: need a bound and accessible /dev/aipu\n')
    experts = [args.expert + 7*g for g in range(args.groups)]
    fixture = None
    if args.fixture:
        import struct
        expected = 16 + 4*24*512*4
        with args.fixture.open('rb') as f:
            fixture = f.read(expected + 1)
        if len(fixture) != expected:
            parser.error('unexpected activation fixture size')
        experts = list(struct.unpack_from('<4i', fixture))
        if len(set(experts)) != 4 or any(not 0 <= e < 256 for e in experts):
            parser.error('invalid expert IDs in activation fixture')
    expert_banks = [experts] + ([[e + 1 for e in experts]] if args.window else [])
    if not (0 <= experts[0] <= expert_banks[-1][-1] < 256):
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
    lib.expert_reconstruct_q8k.argtypes = [C.c_int, C.c_int, C.c_void_p, C.c_void_p]
    lib.expert_reconstruct_q8k.restype = None
    k, n = 512, 2048
    banks, full, decoded = [], [], []
    for ids in expert_banks:
        weights = []
        for e in ids:
            w, kk, nn = read_expert(lib, args.model, 1, 12, e)
            if (kk, nn) != (k, n):
                raise RuntimeError('expected Qwen4 down-projection shape')
            weights.append(w)
        banks.append(weights)
        full.append(C.create_string_buffer(sum(len(w) for w in weights)))
        dequant = np.empty((args.groups, n, k), dtype=np.float32)
        for i, w in enumerate(weights):
            C.memmove(C.byref(full[-1], i*len(w)), w, len(w))
            lib.expert_dequantize(12, k, n, w, dequant[i].ctypes.data)
        decoded.append(dequant.astype(np.float64))
    rng = np.random.default_rng(535)
    xs = [rng.uniform(-1, 1, size=(args.groups, args.rows, k)).astype(np.float32) for _ in range(2)]
    if fixture is not None:
        activation = np.frombuffer(fixture, dtype='<f4', offset=16).reshape(4, 24, k)
        if not np.isfinite(activation).all():
            parser.error('non-finite captured activation')
        xs = [activation, activation]
    elif args.window:
        xs[1] = xs[0]  # isolate changes to weights, not to the activation bytes
    ref = [decoded[i % len(banks)] @ x.astype(np.float64).transpose(0, 2, 1) for i, x in enumerate(xs)]
    ref16 = [decoded[i % len(banks)] @ x.astype(np.float16).astype(np.float64).transpose(0, 2, 1) for i, x in enumerate(xs)]
    if args.window and error(np, ref[0], ref[1])[1] < 0.1:
        raise RuntimeError('weight banks do not distinguish a stale mapping')
    got_cpu = np.empty(ref[0].shape, dtype=np.float32)
    q8_input = np.empty_like(xs[0])
    q8_ref = q8_ref16 = None
    if fixture is not None:
        lib.expert_reconstruct_q8k(k, args.groups * args.rows, xs[0].ctypes.data, q8_input.ctypes.data)
        q8_ref = decoded[0] @ q8_input.astype(np.float64).transpose(0, 2, 1)
        q8_ref16 = decoded[0] @ q8_input.astype(np.float16).astype(np.float64).transpose(0, 2, 1)
    arms = ('cpu_graph',)
    if use_npu:
        if fixture is not None:
            arms += ('matrix_native', 'matrix_q8k')
        else:
            arms += ('matrix_native',) if args.window else ('matrix_numpy', 'matrix_native')
    conversion_ms, q8_ref_diff = [], []
    timing, usage, errors = ({a: [] for a in arms} for _ in range(3))
    parts, hardware_errors, native_diff = ({a: [] for a in arms[1:]} for _ in range(3))
    with ExitStack() as cleanup:
        routed = []
        for w in full:
            graph = lib.routed_cpu_create(12, k, n, args.rows, args.groups, w)
            if not graph:
                raise RuntimeError('cannot initialise CPU routed graph')
            cleanup.callback(lib.routed_cpu_free, graph)
            routed.append(graph)
        matrix = Matrix(np, lib, banks, k, n, args.rows, args.pack) if use_npu else None
        for i in range(9):  # two warm-ups and seven scored paired repetitions
            x = xs[i % 2]
            bank = i % len(banks)
            compared = {}
            # Rotate order across the CPU and enabled matrix arms.
            shift = i % len(arms)
            for arm in arms[shift:] + arms[:shift]:
                cpu = time.process_time_ns()
                start = time.perf_counter_ns()
                if arm != 'cpu_graph':
                    matrix_input = x
                    if arm == 'matrix_q8k':
                        lib.expert_reconstruct_q8k(k, args.groups * args.rows, x.ctypes.data, q8_input.ctypes.data)
                        if i >= 2:
                            conversion_ms.append((time.perf_counter_ns() - start) / 1e6)
                        matrix_input = q8_input
                    got, phases = matrix.run(matrix_input, bank=bank, native=arm != 'matrix_numpy', poison=i < 2)
                else:
                    if lib.routed_cpu_run(routed[bank], x.ctypes.data, got_cpu.ctypes.data):
                        raise RuntimeError('CPU routed graph failed')
                    got = got_cpu
                elapsed = (time.perf_counter_ns() - start) / 1e6
                consumed = (time.process_time_ns() - cpu) / 1e6
                err = error(np, got, ref[i % 2])
                errors[arm].append(err)
                if arm != 'cpu_graph':
                    hw = error(np, got, q8_ref16 if arm == 'matrix_q8k' else ref16[i % 2])
                    hardware_errors[arm].append(hw)
                    compared[arm] = got.copy()
                    if hw[1] > 0.0015 or hw[2] > 0.003:
                        raise RuntimeError(f'matrix differs from FP16-activation reference: {hw}')
                if i >= 2:
                    timing[arm].append(elapsed)
                    usage[arm].append(consumed)
                    if arm != 'cpu_graph':
                        parts[arm].append(phases)
            if q8_ref is not None:
                q8_ref_diff.append(error(np, q8_ref, got_cpu)[1])
            for arm, got in compared.items():
                native_diff[arm].append(error(np, got, got_cpu)[1])
        if matrix:
            matrix.close_window()
    for arm in arms:
        vals = timing[arm]
        err = tuple(max(x) for x in zip(*errors[arm]))
        print(f'{arm}: median_ms={statistics.median(vals):.3f} range_ms={min(vals):.3f}..{max(vals):.3f}'
              f' cpu_ms={statistics.median(usage[arm]):.3f} rms={err[0]:.4g} nrmse_vs_f32={err[1]:.4g}'
              f' max_error_over_peak={err[2]:.4g}', flush=True)
    if q8_ref_diff:
        print(f'q8k_f64_reference_nrmse_vs_cpu={max(q8_ref_diff):.4g} '
              f'q8k_fp16_input_nrmse={error(np, q8_ref16, q8_ref)[1]:.4g}', flush=True)
    if conversion_ms:
        print(f'q8k_activation_conversion_ms={statistics.median(conversion_ms):.3f}', flush=True)
    if matrix:
        print(f'weights_pack_ms={matrix.pack_ms:.3f} weights_upload_ms={matrix.upload_ms:.3f}', flush=True)
    for arm in arms[1:]:
        remap, pack, launch, read, unpack, wait = (statistics.median(x) for x in zip(*parts[arm]))
        print(f'{arm} phases_ms remap={remap:.3f} input={pack:.3f} launch={launch:.3f} read={read:.3f} unpack={unpack:.3f} device_wait={wait:.3f}', flush=True)
        print(f'{arm} nrmse_vs_cpu={max(native_diff[arm]):.4g}'
              f' vs_fp16_ref_nrmse={max(x[1] for x in hardware_errors[arm]):.4g}'
              f' vs_fp16_ref_max_over_peak={max(x[2] for x in hardware_errors[arm]):.4g}'
              f' fp16_input_nrmse={error(np, q8_ref16, q8_ref)[1] if arm == "matrix_q8k" else max(error(np, a, b)[1] for a, b in zip(ref16, ref)):.4g}', flush=True)


if __name__ == '__main__':
    main()
