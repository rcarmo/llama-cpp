#!/usr/bin/env python3
import argparse
import ctypes as C
import math
import os
import random
import stat
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path


NODE = Path('/dev/aipu')
DRIVER = Path('/sys/bus/platform/devices/CIXH4000:00/driver')
DEVNO = Path('/sys/class/misc/aipu/dev')
CPUS = (0, 1, 6, 7, 8, 9, 10, 11)
LUT = bytes(x & 255 for x in (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113))
TYPES = {23: ('IQ4_XS', 136, 'gate_up'), 12: ('Q4_K', 144, 'down')}


def available(node=NODE, driver=DRIVER, devno=DEVNO):
    try:
        st = node.lstat()
        return (stat.S_ISCHR(st.st_mode) and os.access(node, os.R_OK | os.W_OK)
                and devno.read_text().strip() == f'{os.major(st.st_rdev)}:{os.minor(st.st_rdev)}'
                and driver.is_symlink() and driver.resolve(strict=True) == Path('/sys/bus/platform/drivers/armchina'))
    except OSError:
        return False


def check(got, ref):
    err = max(abs(a - b) for a, b in zip(got, ref, strict=True))
    mag = max(abs(x) for x in ref)
    rmse = math.sqrt(math.fsum((a - b)**2 for a, b in zip(got, ref, strict=True)))
    norm = math.sqrt(math.fsum(x*x for x in ref))
    if (not all(math.isfinite(x) for x in got) or not math.isfinite(norm)
            or err > 2e-6 + 2e-5*mag or rmse > 1e-6 + 5e-6*norm):
        raise RuntimeError(f'operator mismatch: max_abs={err:.4g} rel_rms={rmse / max(norm, 1e-20):.4g}')
    return err, rmse / max(norm, 1e-20)


def library(path):
    lib = C.CDLL(str(path.resolve(strict=True)))
    p, i, s = C.c_void_p, C.c_int, C.c_char_p
    lib.expert_read.argtypes = [s, s, i, p, p, C.c_size_t]
    lib.expert_read.restype = i
    lib.expert_pack.argtypes = [i, i, p, p]
    lib.expert_pack.restype = None
    lib.expert_dot_grouped.argtypes = [i, i, i, i, i, i, i, p, p, p]
    lib.expert_dot_grouped.restype = None
    lib.expert_expand.argtypes = [i, i, i, p, p]
    lib.expert_expand.restype = None
    lib.expert_expand_input.argtypes = [i, i, p, p]
    lib.expert_expand_input.restype = None
    lib.expert_reference.argtypes = [i, i, i, i, p, p, p]
    lib.expert_reference.restype = i
    lib.routed_cpu_create.argtypes = [i, i, i, i, i, p]
    lib.routed_cpu_create.restype = p
    lib.routed_cpu_run.argtypes = [p, p, p]
    lib.routed_cpu_run.restype = i
    lib.routed_cpu_free.argtypes = [p]
    lib.routed_cpu_free.restype = None
    lib.ggml_cpu_init.argtypes = []
    lib.ggml_cpu_init.restype = None
    lib.ggml_cpu_init()
    return lib


def read_expert(lib, model, layer, kind, expert):
    name, size, part = TYPES[kind]
    tensor = f'blk.{layer}.ffn_{part}_exps.weight'.encode()
    dims = (C.c_int * 3)()
    args = os.fsencode(model), tensor, expert, dims
    rc = lib.expert_read(*args, None, 0)
    if rc == -2 and kind == 23:
        tensor = f'blk.{layer}.ffn_gate_exps.weight'.encode()
        args = os.fsencode(model), tensor, expert, dims
        rc = lib.expert_read(*args, None, 0)
    if rc or dims[0] != kind:
        raise RuntimeError(f'{tensor.decode()}: wanted {name}; read={rc}, type/K/N={tuple(dims)}')
    _, k, n = dims
    w = C.create_string_buffer(k // 256 * size * n)
    if lib.expert_read(*args, w, len(w)) != 0 or tuple(dims) != (kind, k, n):
        raise RuntimeError(f'cannot read {tensor.decode()}')
    return w, k, n


class Zhouyi:
    def __init__(self, lib, kind, weights, k, width, n, tasks, vector=False):
        # Import userspace only after the character device and its kernel binding are verified.
        from tinygrad import Device, dtypes
        from tinygrad.device import Buffer, BufferSpec

        tile = 16 // math.gcd(16, width)  # 64-byte task output boundaries
        if n % tile:
            raise ValueError('NPU row count must be aligned to a complete output tile')
        dev = Device['ZHOUYI']
        source = Path(__file__).with_name('expert.cl').read_text()
        block = 320 if vector else TYPES[kind][1]
        values = {'K': k, 'N': n, 'WIDTH': width, 'TASKS': tasks, 'TILE': tile,
                  'WEIGHT_BLOCK': block, 'IQ4': int(kind == 23), 'VECTOR': int(vector)}
        source = ''.join(f'#define {a} {b}\n' for a, b in values.items()) + source
        self.run = dev.runtime('expert', dev.compiler.compile(source), runtimevars={'core_id': 0})
        self.allocator = dev.allocator
        self.tiles = n // tile
        self.groups = len(weights)
        noop = '__kernel void dispatch(__global float * out, const int core_id) { out[16 * core_id] = 0.0f; }'
        self.noop = dev.runtime('dispatch', dev.compiler.compile(noop), runtimevars={'core_id': 0})

        def alloc(size):
            return Buffer('ZHOUYI', size, dtypes.uint8, options=BufferSpec(nolru=True), preallocate=True)

        self.wstride = k // 256 * block * n
        self.istride = k // 256 * (320 if vector else 292) * width
        self.ostride = n * width * 4
        self.weights = alloc(self.wstride * self.groups)
        self.input = alloc(self.istride * self.groups)
        self.vector_input = C.create_string_buffer(self.input.nbytes) if vector else None
        self.lib, self.k, self.width = lib, k, width
        self.output = alloc(self.ostride * self.groups)
        self.lut = alloc(len(LUT))
        self.lut.copyin(memoryview(bytearray(LUT)))
        self.bytes = self.weights.nbytes
        start = time.perf_counter_ns()
        staged = C.create_string_buffer(self.bytes)
        for g, w in enumerate(weights):
            dst = C.byref(staged, g*self.wstride)
            if vector:
                lib.expert_expand(kind, k, n, w, dst)
            else:
                C.memmove(dst, w, self.wstride)
        self.weights.copyin(memoryview(staged).cast('B'))
        self.stage_us = (time.perf_counter_ns() - start) / 1000
        self.tasks = tasks
        self.n_out = n * width * self.groups
        # Views borrow the backing allocations for the entire trial. A serial
        # dispatch uses the same kernel and geometry, with one group's offsets.
        self.views = [tuple(self.allocator._offset(buf._buf, stride, g*stride)
                            for buf, stride in ((self.output, self.ostride), (self.weights, self.wstride),
                                                (self.input, self.istride))) for g in range(self.groups)]

    def compute(self, q, out, *, serial=False):
        start = time.perf_counter_ns()
        if self.vector_input is not None:
            self.lib.expert_expand_input(self.k, self.width*self.groups, q, self.vector_input)
            q = self.vector_input
        self.input.copyin(memoryview(q).cast('B'))
        # Runtime wait includes submission and driver completion, not just device cycles.
        def launch(buffers, tiles):
            return self.run(*buffers, self.lut._buf, global_size=(self.tasks, 1, 1), vals=(None, tiles), wait=True)

        if serial:
            wait = sum(launch(view, self.tiles) for view in self.views)
        else:
            wait = launch((self.output._buf, self.weights._buf, self.input._buf), self.tiles*self.groups)
        self.output.copyout(memoryview(out).cast('B')[:self.n_out * 4])
        return wait * 1e6, (time.perf_counter_ns() - start) / 1000

    def invalidate_output(self):
        # Do not let a short write accidentally pass using a prior arm's result.
        self.output.copyin(memoryview(bytearray(b'\xff') * (self.n_out * 4)))

    def dispatch_us(self):
        return 1e6 * self.noop(self.output._buf, global_size=(self.tasks, 1, 1), vals=(None,), wait=True)


def screen(lib, weights, kind, k, n, width, use_npu, reps, pool, cleanup):
    groups = len(weights)
    wstride = len(weights[0])
    w = C.create_string_buffer(wstride * groups)
    for g, expert in enumerate(weights):
        C.memmove(C.byref(w, g*wstride), expert, wstride)
    rng = random.Random(20261213 + width)
    xs = [(C.c_float * (groups*k*width))(*(rng.uniform(-1, 1) for _ in range(groups*k*width))) for _ in range(2)]
    qstride = k // 256 * 292 * width
    q = C.create_string_buffer(groups*qstride)
    out = (C.c_float * (groups*n*width))()
    refs = []
    for x in xs:
        lib.expert_pack(k, width*groups, x, q)
        ref = type(out)()
        for g, expert in enumerate(weights):
            if lib.expert_reference(kind, k, n, width, expert, C.byref(q, g*qstride),
                                    C.byref(ref, g*n*width*C.sizeof(C.c_float))):
                raise RuntimeError('independent reference failed')
        refs.append(ref)

    split = n // 128 * 16  # about 1/8 of output rows, in cache-line-aligned tiles
    devices = {}
    if use_npu and split:
        if groups == 1:
            devices = {'scalar_split': Zhouyi(lib, kind, weights, k, width, split, 12),
                       'vector_split': Zhouyi(lib, kind, weights, k, width, split, 12, vector=True),
                       'vector_full': Zhouyi(lib, kind, weights, k, width, n, 12, vector=True)}
        else:
            device = Zhouyi(lib, kind, weights, k, width, split, 12, vector=True)
            devices = {'serial_split': device, 'grouped_split': device}
    scratch = (C.c_float * (groups*split*width))()
    routed = None
    if width == 32:
        routed = lib.routed_cpu_create(kind, k, n, width, groups, w)
        if not routed:
            raise RuntimeError('cannot initialise CPU routed graph')
        cleanup.callback(lib.routed_cpu_free, routed)
    arms = ('cpu8', 'cpu7', *(('cpu_graph',) if routed else ()), *devices)
    elapsed = {arm: [] for arm in arms}
    cpu = {arm: [] for arm in arms}
    waits = {arm: [] for arm in devices}
    paths = {arm: [] for arm in devices}
    errors = {arm: [0., 0.] for arm in arms}

    def device_rows(arm):
        os.sched_setaffinity(0, {CPUS[-1]})
        return devices[arm].compute(q, out if arm == 'vector_full' else scratch, serial=arm == 'serial_split')

    for rep in range(reps + 2):
        for arm in (arms if rep % 2 == 0 else arms[::-1]):
            C.memset(out, 0xff, C.sizeof(out))
            if arm in devices:
                devices[arm].invalidate_output()
            cpu_start = time.process_time_ns()
            start = time.perf_counter_ns()
            x = xs[rep % 2]
            if arm == 'cpu_graph':
                if lib.routed_cpu_run(routed, x, out):
                    raise RuntimeError('CPU routed graph failed')
            else:
                lib.expert_pack(k, width*groups, x, q)
            if arm in devices:
                future = pool.submit(device_rows, arm)
                if arm != 'vector_full':
                    lib.expert_dot_grouped(kind, k, n, width, groups, split, 7, w, q, out)
                wait, path = future.result()
                if arm != 'vector_full':
                    stride = split*width*C.sizeof(C.c_float)
                    for g in range(groups):
                        C.memmove(C.byref(out, g*n*width*C.sizeof(C.c_float)), C.byref(scratch, g*stride), stride)
                if rep >= 2:
                    waits[arm].append(wait)
                    paths[arm].append(path)
            elif arm != 'cpu_graph':
                lib.expert_dot_grouped(kind, k, n, width, groups, 0, 8 if arm == 'cpu8' else 7, w, q, out)
            took = (time.perf_counter_ns() - start) / 1000
            cpu_us = (time.process_time_ns() - cpu_start) / 1000
            # Compare before reusing input/output or reporting an accelerator result.
            err = check(out, refs[rep % 2])
            errors[arm] = [max(a, b) for a, b in zip(errors[arm], err)]
            if rep >= 2:
                elapsed[arm].append(took)
                cpu[arm].append(cpu_us)

    name = TYPES[kind][0]
    print(f'{name} K={k} N={n} width={width} groups={groups} hybrid_npu_rows={split if devices else 0}', flush=True)
    for arm in arms:
        vals = elapsed[arm]
        err, rms = errors[arm]
        print(f'  {arm}: median_us={statistics.median(vals):.1f} range_us={min(vals):.1f}..{max(vals):.1f}'
              f' cpu_us={statistics.median(cpu[arm]):.1f} max_abs={err:.3g} rel_rms={rms:.3g}', flush=True)
        if arm in devices:
            dev = devices[arm]
            # Skip if the output buffer cannot hold one cache line per task.
            floor = (statistics.median(pool.submit(dev.dispatch_us).result() for _ in range(reps + 2))
                     if dev.n_out >= 16*dev.tasks else float('nan'))
            print(f'    submissions={groups if arm == "serial_split" else 1}'
                  f' staging_bytes={dev.bytes} staging_us={dev.stage_us:.1f} empty_wait_us={floor:.1f}'
                  f' wait_us={statistics.median(waits[arm]):.1f} device_path_us={statistics.median(paths[arm]):.1f}', flush=True)


def main():
    p = argparse.ArgumentParser(description='Screen one deployed Qwen4 expert. CPU only unless --npu and Zhouyi is bound.')
    p.add_argument('--library', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--layer', type=int, default=1)
    p.add_argument('--expert', type=int, default=0)
    p.add_argument('--groups', type=int, choices=(1, 4, 8), default=1,
                   help='use distinct expert IDs spaced by seven, with independent activations')
    p.add_argument('--width', type=int, choices=(1, 2, 8, 32), action='append')
    p.add_argument('--tensor', choices=('all', 'iq4_xs', 'q4_k'), default='all')
    p.add_argument('--reps', type=int, choices=range(3, 21), default=7)
    p.add_argument('--npu', action='store_true')
    p.add_argument('--require-npu', action='store_true', help='fail fast instead of running only CPU controls')
    args = p.parse_args()
    experts = [args.expert + 7*g for g in range(args.groups)]
    if experts[0] < 0 or experts[-1] >= 256:
        p.error('expert IDs must be in [0, 255]')
    if args.require_npu and not args.npu:
        p.error('--require-npu requires --npu')
    use_npu = args.npu and available()
    if not use_npu and args.require_npu:
        p.exit(2, 'Zhouyi unavailable: need a bound and accessible /dev/aipu\n')
    route = 'CPU+ZHOUYI' if use_npu else 'CPU (Zhouyi unavailable)' if args.npu else 'CPU'
    print(f'route={route} layer={args.layer} experts={experts}', flush=True)
    if not set(CPUS).issubset(os.sched_getaffinity(0)):
        p.error(f'A720 controls need CPUs {CPUS} accessible')
    os.sched_setaffinity(0, CPUS)
    os.environ.update(OMP_PLACES=','.join(f'{{{cpu}}}' for cpu in CPUS), OMP_PROC_BIND='close',
                      OMP_DYNAMIC='FALSE', OMP_WAIT_POLICY='PASSIVE')
    if use_npu:
        os.environ.update(DEV='ZHOUYI', ZHOUYI_CORES='3', ZHOUYI_CHAIN_MAX='1', AIPU_JOB_TIMEOUT='3', CACHELEVEL='0')
    lib = library(args.library)
    with ThreadPoolExecutor(max_workers=1) as pool:
        for kind, (name, _, _) in TYPES.items():
            if args.tensor not in ('all', name.lower()):
                continue
            loaded = [read_expert(lib, args.model, args.layer, kind, e) for e in experts]
            _, k, n = loaded[0]
            if any((kk, nn) != (k, n) for _, kk, nn in loaded):
                raise RuntimeError('expert shape mismatch')
            for width in args.width or (1, 2, 8):
                with ExitStack() as cleanup:
                    screen(lib, [w for w, _, _ in loaded], kind, k, n, width, use_npu, args.reps, pool, cleanup)


if __name__ == '__main__':
    main()
