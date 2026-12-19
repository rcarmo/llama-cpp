#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "../ggml/src/ggml-backend-impl.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <vector>

// CPU-backed fake device. Defer the transfer until a stream wait or drain so
// a missing ready wait fails even though CPU graph execution is synchronous.
static ggml_backend_buffer_type device_buft, pinned_buft;
static ggml_backend_device device;
static ggml_backend_reg registry;
static ggml_backend_t compute, transfer;
static ggml_status (*cpu_compute)(ggml_backend_t, ggml_cgraph *);
static bool (*cuda_copy)(ggml_backend_t, ggml_backend_t, const ggml_tensor *, ggml_tensor *);
static int cuda_copies;
static std::vector<char> calls;
static std::vector<void *> slots;
static int fail_alloc, allocs, reject_copy, fail_consumer;
static bool no_events, legacy;
static const void * expected_dst;
static struct pending_upload {
    void * dst;
    const void * src;
    size_t size;
} pending;

static void drain_upload() {
    if (pending.dst) {
        std::memcpy(pending.dst, pending.src, pending.size);
        pending = {};
    }
}

static void set_async(ggml_backend_t backend, ggml_tensor * dst, const void * src, size_t offset, size_t size) {
    GGML_ASSERT(backend == transfer && !pending.dst && offset == 0);
    calls.push_back('U');
    if (std::find(slots.begin(), slots.end(), dst->data) == slots.end()) {
        slots.push_back(dst->data);
    }
    pending = {dst->data, src, size};
}

static bool copy_async(ggml_backend_t from, ggml_backend_t to, const ggml_tensor * src, ggml_tensor * dst) {
    if (from != compute || to != compute) {
        return false;
    }
    calls.push_back('D');
    GGML_ASSERT(!pending.dst && src->type == dst->type && ggml_nbytes(src) == ggml_nbytes(dst));
    GGML_ASSERT(src->data != dst->data && dst->data == expected_dst);
    if (reject_copy) {
        return false;
    }
    std::memcpy(dst->data, src->data, ggml_nbytes(src));
    return true;
}

static ggml_status graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    const ggml_tensor * node = ggml_graph_node(graph, 0);
    if (node->op == GGML_OP_MUL_MAT_ID) {
        calls.push_back('M');
        GGML_ASSERT(legacy ? node->src[0]->data != expected_dst : node->src[0]->data == expected_dst);
        if (fail_consumer) {
            return GGML_STATUS_FAILED;
        }
    } else {
        calls.push_back('P');
    }
    return cpu_compute(backend, graph);
}

static void record(ggml_backend_t backend, ggml_backend_event_t event) {
    calls.push_back(backend == transfer ? 'R' : 'F');
    event->context = backend;
}

static void wait(ggml_backend_t backend, ggml_backend_event_t event) {
    if (backend == transfer) {
        GGML_ASSERT(event->context == compute);
        calls.push_back('W');
    } else {
        GGML_ASSERT(event->context == transfer);
        calls.push_back('J');
        drain_upload();
    }
}

static ggml_backend_t new_stream() {
    auto backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend, 1);
    cpu_compute = backend->iface.graph_compute;
    backend->device = &device;
    backend->iface.set_tensor_async = set_async;
    backend->iface.cpy_tensor_async = copy_async;
    backend->iface.graph_compute = graph_compute;
    backend->iface.event_record = record;
    backend->iface.event_wait = wait;
    backend->iface.synchronize = [](ggml_backend_t b) {
        calls.push_back(b == transfer ? 't' : 's');
        if (b == transfer) { drain_upload(); }
    };
    return backend;
}

static ggml_backend_buffer_t alloc(ggml_backend_buffer_type_t buft, size_t size) {
    if (buft == &device_buft && fail_alloc && ++allocs == fail_alloc) {
        return nullptr;
    }
    auto buffer = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    buffer->buft = buft;
    return buffer;
}

static bool ordinary_copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph *, void *) {
    calls.push_back('C');
    // Models the existing selective copy callback's role; writes result on the consumer.
    GGML_ASSERT(backend == compute && dst->data == expected_dst);
    ggml_backend_tensor_set(dst, src->data, 0, ggml_nbytes(src));
    return true;
}

int main(int argc, char ** argv) {
    const char * mode = argc >= 2 ? argv[1] : "normal";
    const bool cuda_lookahead = std::strcmp(mode, "cuda") == 0;
    const bool real_cuda = cuda_lookahead || std::strcmp(mode, "cuda-control") == 0;
    const bool quantized = argc == 3 && std::strcmp(argv[2], "q8") == 0;
    ggml_backend_dev_t cuda_dev = nullptr;
    if (real_cuda) {
        ggml_backend_load_all();
        auto reg = ggml_backend_reg_by_name("CUDA");
        if (reg && ggml_backend_reg_dev_count(reg)) {
            cuda_dev = ggml_backend_reg_dev_get(reg, 0);
        }
        if (!cuda_dev || ggml_backend_dev_type(cuda_dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            std::puts("discrete CUDA device unavailable: skipped");
            return 77;
        }
    }
    auto cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 1);
    device = *cpu->device;
    device.reg = &registry;
    registry.iface.get_name = std::strcmp(mode, "other") == 0
        ? +[](ggml_backend_reg_t) { return "ROCm"; }
        : +[](ggml_backend_reg_t) { return "CUDA"; };
    device.iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
    device.iface.get_props = [](ggml_backend_dev_t, ggml_backend_dev_props * p) {
        p->type = GGML_BACKEND_DEVICE_TYPE_GPU;
        p->memory_free = p->memory_total = size_t(1024) * 1024 * 1024;
        p->caps.async = p->caps.events = p->caps.host_buffer = true;
    };
    device.iface.get_buffer_type = [](ggml_backend_dev_t) { return &device_buft; };
    device.iface.get_host_buffer_type = [](ggml_backend_dev_t) { return &pinned_buft; };
    device.iface.supports_buft = [](ggml_backend_dev_t, ggml_backend_buffer_type_t buft) { return buft == &device_buft; };
    device.iface.init_backend = [](ggml_backend_dev_t, const char *) { return transfer = new_stream(); };
    device.iface.event_new = [](ggml_backend_dev_t dev) -> ggml_backend_event_t {
        return no_events ? nullptr : new ggml_backend_event{dev, nullptr};
    };
    device.iface.event_free = [](ggml_backend_dev_t, ggml_backend_event_t event) { delete event; };
    device.iface.event_synchronize = [](ggml_backend_dev_t, ggml_backend_event_t) { GGML_ABORT("Unexpected event sync"); };
    device_buft = pinned_buft = *ggml_backend_cpu_buffer_type();
    device_buft.device = &device;
    device_buft.iface.alloc_buffer = pinned_buft.iface.alloc_buffer = alloc;
    device_buft.iface.is_host = [](ggml_backend_buffer_type_t) { return false; };

    compute = real_cuda ? ggml_backend_dev_init(cuda_dev, nullptr) : new_stream();
    GGML_ASSERT(compute);
    if (real_cuda) {
        cuda_copy = compute->iface.cpy_tensor_async;
        GGML_ASSERT(cuda_copy);
        compute->iface.cpy_tensor_async = [](ggml_backend_t from, ggml_backend_t to, const ggml_tensor * src, ggml_tensor * dst) {
            const bool copied = cuda_copy(from, to, src, dst);
            if (copied && from == compute && to == compute && dst->data == expected_dst) {
                ++cuda_copies;
            }
            return copied;
        };
    }
    ggml_backend_t backends[] = {compute, cpu};
    auto sched = ggml_backend_sched_new(backends, nullptr, 2, 64, false, true);
    auto ctx = ggml_init({1024 * 1024, nullptr, true});
    const bool short_batch = std::strcmp(mode, "short") == 0;
    auto w = ggml_new_tensor_3d(ctx, quantized ? GGML_TYPE_Q8_0 : GGML_TYPE_F32, 32, 1, short_batch ? 3 : 2);
    const auto host_buft = real_cuda ? ggml_backend_dev_host_buffer_type(cuda_dev) : &pinned_buft;
    auto weights = ggml_backend_buft_alloc_buffer(std::strcmp(mode, "pageable") == 0 ? ggml_backend_cpu_buffer_type() : host_buft, ggml_nbytes(w));
    if (real_cuda && (!weights || ggml_backend_buffer_get_type(weights) != host_buft)) {
        ggml_backend_buffer_free(weights);
        ggml_backend_sched_free(sched);
        ggml_free(ctx);
        ggml_backend_free(compute);
        ggml_backend_free(cpu);
        std::puts("pinned host buffer unavailable: skipped");
        return 77;
    }
    GGML_ASSERT(ggml_backend_tensor_alloc(weights, w, ggml_backend_buffer_get_base(weights)) == GGML_STATUS_SUCCESS);
    ggml_backend_buffer_set_usage(weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    auto x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 32, 1, 4);
    auto ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, 4);
    ggml_set_input(x);
    ggml_set_input(ids);
    auto activations = ggml_scale(ctx, x, 2.0f);
    auto out = ggml_mul_mat_id(ctx, w, activations, ids);
    ggml_set_output(out);
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_sched_set_tensor_backend(sched, activations, compute);
    ggml_backend_sched_set_tensor_backend(sched, out, compute);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, graph));
    GGML_ASSERT(ggml_backend_sched_get_n_splits(sched) == 2);
    expected_dst = out->src[0]->data;
    GGML_ASSERT(out->src[0] != w && expected_dst);
    if (!real_cuda) {
        ggml_backend_sched_set_copy_callback(sched, ordinary_copy, nullptr);
    }
    legacy = std::strcmp(mode, "legacy") == 0 || std::strcmp(mode, "other") == 0;
    fail_alloc = std::strcmp(mode, "alloc-first") == 0 ? 1 : std::strcmp(mode, "alloc") == 0 ? 2 : 0;
    reject_copy = std::strcmp(mode, "reject") == 0;
    no_events = std::strcmp(mode, "events") == 0;
    if (std::strcmp(mode, "callback") == 0) {
        ggml_backend_sched_set_eval_callback(sched, [](ggml_tensor *, bool, void *) { return true; }, nullptr);
    }
    if (std::strcmp(mode, "cap") == 0) {
        ggml_backend_sched_set_prefetch_cap(sched, ggml_nbytes(w) - 1);
    }
    const bool fallback = std::strcmp(mode, "normal") != 0 && !reject_copy && !legacy;
    std::vector<float> w_data(ggml_nelements(w), 1.0f);
    std::array<float, 128> x_data;
    std::array<int32_t, 4> selected = {0, 1, 0, 1};
    std::fill(w_data.begin() + 32, w_data.end(), 3.0f);
    if (quantized) {
        std::vector<uint8_t> packed(ggml_nbytes(w));
        GGML_ASSERT(ggml_quantize_chunk(w->type, w_data.data(), packed.data(), 0, w->ne[2], w->ne[0], nullptr) == packed.size());
        // Use the represented values for the reference, including the FP16 scale.
        const auto * traits = ggml_get_type_traits(w->type);
        traits->to_float(packed.data(), w_data.data(), w_data.size());
        ggml_backend_tensor_set(w, packed.data(), 0, packed.size());
    } else {
        ggml_backend_tensor_set(w, w_data.data(), 0, ggml_nbytes(w));
    }
    for (int repeat = 0; repeat < 6; ++repeat) {
        x_data.fill(float(repeat + 1));
        ggml_backend_tensor_set(x, x_data.data(), 0, sizeof(x_data));
        ggml_backend_tensor_set(ids, selected.data(), 0, sizeof(selected));
        calls.clear();
        fail_consumer = !fallback && repeat == 3;
        const auto result = ggml_backend_sched_graph_compute_async(sched, graph);
        GGML_ASSERT(result == (fail_consumer ? GGML_STATUS_FAILED : GGML_STATUS_SUCCESS));
        auto pos = [&](char c) { return std::find(calls.begin(), calls.end(), c); };
        if (real_cuda) {
            GGML_ASSERT(out->src[0]->data == expected_dst && cuda_copies == (cuda_lookahead ? repeat + 1 : 0));
        } else if (fallback) {
            GGML_ASSERT(pos('U') == calls.end() && pos('D') == calls.end() && pos('C') < pos('M'));
        } else if (legacy) {
            GGML_ASSERT(pos('P') < pos('U') && pos('U') < pos('J') && pos('J') < pos('M') && pos('M') < pos('F'));
            GGML_ASSERT(pos('D') == calls.end() && pos('C') == calls.end() && out->src[0]->data == expected_dst);
        } else {
            const auto sync = std::find(pos('U'), calls.end(), 's');
            GGML_ASSERT(pos('P') < pos('U') && pos('U') < pos('R') && pos('R') < sync && sync < pos('J'));
            GGML_ASSERT(pos('J') < pos('D') && pos('D') < pos('F') && pos('F') < pos('M'));
            GGML_ASSERT(reject_copy ? pos('F') < pos('C') && pos('C') < pos('M') : pos('C') == calls.end());
            const bool expect_wait = repeat == 2 || repeat == 3;
            GGML_ASSERT(expect_wait ? pos('P') < pos('W') && pos('W') < pos('U') : pos('W') == calls.end());
        }
        ggml_backend_sched_synchronize(sched);
        if (!fail_consumer) {
            std::array<float, 4> actual;
            ggml_backend_tensor_get(out, actual.data(), 0, sizeof(actual));
            for (size_t i = 0; i < actual.size(); ++i) {
                const float expected = (repeat + 1)*64*w_data[selected[i]*32];
                const float tolerance = quantized ? 0.001f*expected : 0.0f;
                GGML_ASSERT(actual[i] >= expected - tolerance && actual[i] <= expected + tolerance);
            }
        }
        if (repeat == 3) {
            ggml_backend_sched_release_prefetch(sched);
            GGML_ASSERT(!pending.dst);
            slots.clear();
        }
        GGML_ASSERT(slots.size() <= 2);
    }
    calls.clear();
    ggml_backend_sched_free(sched);
    if (!fallback && !legacy) {
        GGML_ASSERT(!calls.empty() && calls.front() == 's');
    }
    ggml_backend_buffer_free(weights);
    ggml_free(ctx);
    ggml_backend_free(compute);
    ggml_backend_free(cpu);
    std::printf("prefetch lookahead %s: passed\n", mode);
}
