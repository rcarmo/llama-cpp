// Count actual Q4_K down-projection routes on a CPU-only Qwen4 prompt pass.
#include "llama.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

using expert_tiles = std::array<uint64_t, 256>;
using layer_tiles = std::map<std::string, expert_tiles>;

struct counts {
    uint64_t ops = 0, rows = 0, eligible = 0, grouped = 0, partial = 0;
    int peak = 0;
    std::array<uint64_t, 5> occupancy{};
    std::array<uint64_t, 3> profiled_rows{};
    layer_tiles observed;
    const layer_tiles * train = nullptr;
    std::vector<char> buf;
    bool invalid = false;
    std::ostream * fixture = nullptr;
    bool captured = false;
};

static bool route_cb(ggml_tensor * t, bool ask, void * data) {
    const auto * w = t->src[0];
    const bool match = t->op == GGML_OP_MUL_MAT_ID && w && w->type == GGML_TYPE_Q4_K &&
                       std::strstr(w->name, ".ffn_down_exps.weight") != nullptr;
    if (ask) return match;
    if (!match) return true;
    auto & c = *static_cast<counts *>(data);
    const auto * ids = t->src[2];
    if (!ids || ids->type != GGML_TYPE_I32 || w->ne[0] != 512 || w->ne[1] != 2048 ||
            w->ne[2] != 256 || ids->ne[0] != 8 || ids->ne[1] <= 0 || ids->ne[1] > 1024) {
        c.invalid = true;
        return false;
    }
    c.buf.resize(ggml_nbytes(ids));
    ggml_backend_tensor_get(ids, c.buf.data(), 0, c.buf.size());
    std::array<int, 256> per{};
    for (int j = 0; j < ids->ne[1]; ++j) {
        for (int k = 0; k < ids->ne[0]; ++k) {
            int32_t id;
            const size_t off = j*ids->nb[1] + k*ids->nb[0];
            if (off > c.buf.size() || c.buf.size() - off < sizeof(id)) {
                c.invalid = true;
                return false;
            }
            std::memcpy(&id, c.buf.data() + off, sizeof(id));
            if (id < 0 || id >= int(per.size())) {
                c.invalid = true;
                return false;
            }
            ++per[id];
        }
    }
    if (c.fixture && !c.captured && std::strcmp(w->name, "blk.1.ffn_down_exps.weight") == 0) {
        const auto * x = t->src[1];
        if (!x || x->type != GGML_TYPE_F32 || x->ne[0] != 512 || x->ne[1] != ids->ne[0] || x->ne[2] != ids->ne[1] || x->nb[0] != sizeof(float)) {
            c.invalid = true;
            return false;
        }
        std::array<int32_t, 4> selected{};
        int n_selected = 0;
        for (int32_t e = 0; e < int32_t(per.size()) && n_selected < int(selected.size()); ++e) {
            if (per[e] >= 24) selected[n_selected++] = e;
        }
        if (n_selected == int(selected.size())) {
            auto & out = *c.fixture;
            out.write(reinterpret_cast<const char *>(selected.data()), sizeof(selected));
            std::array<float, 512> row;
            for (int32_t e : selected) {
                int gathered = 0;
                for (int j = 0; j < ids->ne[1] && gathered < 24; ++j) {
                    for (int k = 0; k < ids->ne[0] && gathered < 24; ++k) {
                        int32_t id;
                        std::memcpy(&id, c.buf.data() + j*ids->nb[1] + k*ids->nb[0], sizeof(id));
                        if (id != e) continue;
                        ggml_backend_tensor_get(x, row.data(), j*x->nb[2] + k*x->nb[1], sizeof(row));
                        out.write(reinterpret_cast<const char *>(row.data()), sizeof(row));
                        ++gathered;
                    }
                }
            }
            c.captured = bool(out);
            if (!c.captured) {
                c.invalid = true;
                return false;
            }
        }
    }
    c.rows += ids->ne[0] * ids->ne[1];
    ++c.ops;
    int tiles = 0;
    auto & observed = c.observed[w->name];
    for (size_t id = 0; id < per.size(); ++id) {
        const int n = per[id];
        if (!n) continue;
        // Large groups can be tiled without padding. A remainder stays on CPU.
        const int to_npu = (n/24)*24;
        observed[id] += n/24;
        tiles += n/24;
        c.eligible += to_npu;
        c.peak = std::max(c.peak, n);
        c.occupancy[n < 12 ? 0 : n < 24 ? 1 : n < 48 ? 2 : n < 96 ? 3 : 4] += n;
    }
    c.grouped += (tiles/4)*4*24;
    c.partial += tiles%4*24;
    if (c.train) {
        const auto it = c.train->find(w->name);
        if (it != c.train->end()) {
            std::array<int, 256> order;
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return it->second[a] > it->second[b]; });
            int selected = 0;
            for (int rank = 0; rank < 128; ++rank) {
                const int id = order[rank];
                // A zero in the training prompt supplied no reason to pack this expert.
                if (it->second[id]) selected += per[id]/24;
                if (rank == 31 || rank == 63 || rank == 127) {
                    const size_t budget = rank == 31 ? 0 : rank == 63 ? 1 : 2;
                    c.profiled_rows[budget] += (selected/4)*4*24;
                }
            }
        }
    }
    return true;
}

static bool run(llama_context * ctx, std::vector<llama_token> & tokens, int end, counts & c, const char * label, const layer_tiles * train, std::ostream * fixture) {
    c = {};
    c.train = train;
    c.fixture = fixture;
    for (int i = 0; i < end; i += 1024) {
        auto batch = llama_batch_get_one(tokens.data() + i, std::min(1024, end - i));
        if (llama_decode(ctx, batch) != 0 || c.invalid) return false;
        llama_synchronize(ctx);
    }
    if (!c.ops || !c.rows || (fixture && !c.captured)) return false;
    size_t unique = 0;
    for (const auto & layer : c.observed) unique += std::count_if(layer.second.begin(), layer.second.end(), [](uint64_t t) { return t > 0; });
    std::printf("%s tokens=%d ops=%llu assignments=%llu unpadded24=%llu grouped4=%llu leftover_tiles=%llu peak=%d bucket_rows=%llu,%llu,%llu,%llu,%llu\n",
            label, end, (unsigned long long)c.ops, (unsigned long long)c.rows,
            (unsigned long long)c.eligible, (unsigned long long)c.grouped, (unsigned long long)c.partial, c.peak,
            (unsigned long long)c.occupancy[0], (unsigned long long)c.occupancy[1], (unsigned long long)c.occupancy[2],
            (unsigned long long)c.occupancy[3], (unsigned long long)c.occupancy[4]);
    std::printf("%s layers=%zu unique_tile_experts=%zu profiled32=%llu profiled64=%llu profiled128=%llu\n", label, c.observed.size(), unique,
            (unsigned long long)c.profiled_rows[0], (unsigned long long)c.profiled_rows[1], (unsigned long long)c.profiled_rows[2]);
    std::fflush(stdout);
    return true;
}

int main(int argc, char ** argv) {
    const bool fixture_only = argc == 6 && std::strcmp(argv[3], "--fixture-only") == 0;
    if (argc != 6 && argc != 7) return 2;
    std::ofstream fixture;
    if (fixture_only || argc == 7) {
        fixture.open(argv[fixture_only ? 5 : 6], std::ios::binary);
        if (!fixture) return 1;
    }
    llama_backend_init();
    auto mp = llama_model_default_params();
    ggml_backend_dev_t none[] = {nullptr};
    mp.devices = none;
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1], mp), llama_model_free);
    if (!model) return 1;
    auto * adapter = llama_adapter_lora_init(model.get(), argv[2]);
    if (!adapter) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = cp.n_ubatch = 1024;
    cp.n_threads = cp.n_threads_batch = 8;
    cp.type_k = cp.type_v = GGML_TYPE_Q8_0;
    cp.offload_kqv = cp.op_offload = false;
    counts c;
    cp.cb_eval = route_cb;
    cp.cb_eval_user_data = &c;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
    float scale = 1;
    if (!ctx || llama_set_adapters_lora(ctx.get(), &adapter, 1, &scale)) return 1;
    layer_tiles train;
    for (int p = fixture_only ? 4 : 3; p < (fixture_only ? 5 : 6); ++p) {
        std::ifstream in(argv[p]);
        const std::string text((std::istreambuf_iterator<char>(in)), {});
        if (text.empty() || text.size() > 262144) return 1;
        auto * vocab = llama_model_get_vocab(model.get());
        const int size = -llama_tokenize(vocab, text.data(), text.size(), nullptr, 0, p != 5, false);
        if (size <= 0) return 1;
        std::vector<llama_token> tokens(size);
        if (llama_tokenize(vocab, text.data(), text.size(), tokens.data(), size, p != 5, false) != size) return 1;
        if (p != 5) llama_memory_clear(llama_get_memory(ctx.get()), true);
        const int n = std::min(size, fixture_only || p == 3 ? 1024 : p == 4 ? 2048 : 192);
        if (!run(ctx.get(), tokens, n, c, p == 3 ? "cold_prose" : p == 4 ? "cold_code" : "warm_append",
                    !fixture_only && p > 3 ? &train : nullptr,
                    fixture.is_open() && p == 4 ? &fixture : nullptr)) return 1;
        if (p == 3) train = std::move(c.observed);
    }
    if (fixture.is_open()) {
        fixture.close();
        if (!fixture) return 1;
    }
    return 0;
}
