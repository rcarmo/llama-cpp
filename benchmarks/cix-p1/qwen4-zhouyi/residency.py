#!/usr/bin/env python3
"""Measure the 32-expert/layer backing-store budget without submitting a job."""

import os
import statistics
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from screen import available


def mem_available():
    with Path('/proc/meminfo').open() as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) * 1024
    raise RuntimeError('MemAvailable missing')


def main():
    if not available():
        sys.exit('Zhouyi unavailable: need a bound and accessible /dev/aipu')
    from tinygrad.runtime.support.zhouyi.dev import RawDevice

    layers, payload = 40, 32 * 660480
    chunk = RawDevice.WSLOT_CHUNK
    span = (payload + chunk - 1) // chunk * chunk
    size = layers * span
    # Keep 8 GiB beyond the probe allocation; kernel pages may bypass MemoryMax.
    start_mem = mem_available()
    if start_mem < size + (8 << 30):
        sys.exit('insufficient available host memory for the residency probe')
    with ExitStack() as cleanup:
        raw = RawDevice()
        cleanup.callback(os.close, raw.fd)
        raw.require_zero_copy('Qwen4 residency diagnostic')
        start = time.perf_counter_ns()
        wid, backing = raw.wbuf_alloc(size)
        alloc = (time.perf_counter_ns() - start) / 1e6
        cleanup.callback(raw.wbuf_free, wid)
        cleanup.callback(backing.close)
        after_mem = mem_available()
        sid, _ = raw.slot_alloc(span)
        cleanup.callback(raw.slot_free, sid)
        timings = []
        for i in range(3 * layers):
            layer = (i * 13) % layers
            start = time.perf_counter_ns()
            raw.slot_map(sid, wid, layer * span, span)
            timings.append((time.perf_counter_ns() - start) / 1000)
        timings.sort()
        print(f'layers={layers} payload_per_layer={payload} window_bytes={span} backing_bytes={size}'
              f' alloc_ms={alloc:.3f} map_us_median={statistics.median(timings):.1f}'
              f' map_us_p95={timings[113]:.1f} map_us_max={timings[-1]:.1f}', flush=True)
    print(f'MemAvailable bytes before={start_mem} allocated={after_mem} released={mem_available()}', flush=True)


if __name__ == '__main__':
    main()
