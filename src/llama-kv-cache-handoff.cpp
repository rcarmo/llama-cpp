#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-impl.h"
#include "llama-model.h"
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <typeinfo>

namespace {
struct binding {
    ggml_tensor * tensor;
    ggml_backend_buffer_t buffer;
    void * data;
};
void bind(const binding & b) noexcept {
    b.tensor->buffer = b.buffer;
    b.tensor->data = b.data;
    b.tensor->extra = nullptr;
}
bool same_tensor(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b) return a == b;
    return a->type == b->type && std::memcmp(a->ne,b->ne,sizeof(a->ne)) == 0 &&
           std::memcmp(a->nb,b->nb,sizeof(a->nb)) == 0 && ggml_is_contiguous(a) && ggml_is_contiguous(b);
}
void add_bytes(size_t & total, size_t n) {
    if (n > std::numeric_limits<size_t>::max()-total) throw std::overflow_error("KV byte count");
    total += n;
}
}

void llama_kv_cache::init_cpu_shared(const llama_memory_alloc_cb & alloc) {
    if (other || ctxs_bufs.no_alloc) return;
    for (auto & cb : ctxs_bufs) {
        auto old = cb.second.get();
        if (!old || ggml_backend_buffer_is_host(old)) continue;
        // Context allocation may use a multi-buffer with no single address range.
        auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(old));
        if (!dev || std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "Vulkan") != 0 ||
            ggml_backend_buffer_get_size(old) > ggml_backend_buft_get_max_size(ggml_backend_buffer_get_type(old))) continue;
        ggml_backend_buffer_ptr replacement(alloc(ggml_backend_buffer_get_type(old), ggml_backend_buffer_get_size(old)));
        if (!replacement) continue;
        if (ggml_backend_buffer_get_type(old) != ggml_backend_buffer_get_type(replacement.get())) {
            throw std::runtime_error("shared KV allocator changed buffer type");
        }
        const uintptr_t base_old = (uintptr_t) ggml_backend_buffer_get_base(old);
        const uintptr_t base_new = (uintptr_t) ggml_backend_buffer_get_base(replacement.get());
        std::vector<binding> bindings;
        for (auto t = ggml_get_first_tensor(cb.first.get()); t; t = ggml_get_next_tensor(cb.first.get(), t)) {
            if (t->buffer != old || (uintptr_t)t->data < base_old) throw std::runtime_error("unsupported shared KV allocation");
            const size_t off = (uintptr_t)t->data-base_old;
            const size_t size = ggml_backend_buffer_get_size(replacement.get());
            if (off > size || ggml_nbytes(t) > size-off) throw std::runtime_error("shared KV range");
            bindings.push_back({t,replacement.get(),(void *)(base_new+off)});
        }
        ggml_backend_buffer_clear(replacement.get(),0);
        for (const auto & b : bindings) bind(b);
        cb.second = std::move(replacement);
    }
}

struct llama_kv_cache::handoff : llama_memory_transfer_i {
    llama_kv_cache & dst;
    std::vector<ggml_backend_buffer_ptr> buffers;
    std::vector<std::pair<size_t, ggml_backend_buffer_ptr *>> host_moves;
    std::vector<binding> bindings;
    llama_kv_cells_vec cells;
    std::vector<uint32_t> heads;
    std::vector<uint32_t> streams;
    handoff(llama_kv_cache & dst, const llama_kv_cache & src) : dst(dst), cells(src.v_cells), heads(src.v_heads), streams(src.seq_to_stream) {}
    void commit() noexcept override {
        for (const auto & move : host_moves) buffers[move.first] = std::move(*move.second);
        for (const auto & b : bindings) bind(b);
        dst.v_cells.swap(cells);
        dst.v_heads.swap(heads);
        dst.seq_to_stream.swap(streams);
        dst.handoff_buffers.swap(buffers);
        dst.handoff_deferred = false;
        for (auto & cb : dst.ctxs_bufs) cb.second.reset();
    }
};

llama_memory_transfer_ptr llama_kv_cache::prepare_handoff(llama_memory_i & source, const llama_memory_view_cb & view, bool allow_copy, size_t & shared, size_t & copied) {
    auto src = dynamic_cast<llama_kv_cache *>(&source);
    if (!src || typeid(*src)!=typeid(llama_kv_cache) || typeid(*this)!=typeid(llama_kv_cache) || src == this || other || src->other || v_cells_impl.use_count()!=1 || src->v_cells_impl.use_count()!=1 ||
        ctxs_bufs.no_alloc || src->ctxs_bufs.no_alloc || !handoff_buffers.empty() ||
        v_trans!=src->v_trans || is_indexer!=src->is_indexer || n_seq_max!=src->n_seq_max || n_stream!=src->n_stream ||
        n_swa!=src->n_swa || swa_type!=src->swa_type || get_size()!=src->get_size() ||
        n_rot_k!=src->n_rot_k || n_rot_v!=src->n_rot_v || map_layer_ids!=src->map_layer_ids ||
        layers.size()!=src->layers.size() || !sc_info.empty() || !src->sc_info.empty() || get_has_shift() || src->get_has_shift()) return nullptr;
    for (const auto & c : v_cells) if (c.get_used()) return nullptr;
    // Check every layout before acquiring buffers or copying payloads.
    for (size_t i=0;i<layers.size();++i) {
        const auto & d=layers[i]; const auto & s=src->layers[i];
        if (d.il!=s.il || !same_tensor(d.k,s.k) || !same_tensor(d.v,s.v) ||
            get_k_scale(d.il)!=src->get_k_scale(s.il) || get_v_scale(d.il)!=src->get_v_scale(s.il)) return nullptr;
        for (auto t : {d.k,d.v}) if (t && !handoff_deferred && (!t->buffer || !ggml_backend_buffer_is_host(t->buffer))) return nullptr;
    }
    auto result = std::make_unique<handoff>(*this,*src);
    size_t n_shared=0,n_copied=0;
    std::vector<uint8_t> scratch;
    // One visibility acquisition per allocation; null entries also cache unsupported allocations.
    // result owns the acquired buffers, while every tensor keeps its checked allocation-relative offset.
    std::map<ggml_backend_buffer_t, ggml_backend_buffer_t> allocations;
    for (size_t i=0;i<layers.size();++i) for (int v=0;v<2;++v) {
        auto s=v?src->layers[i].v:src->layers[i].k;
        auto d=v?layers[i].v:layers[i].k;
        if (!s) continue;
        const size_t n=ggml_nbytes(s);
        if (!s->buffer) return nullptr;
        const uintptr_t base=(uintptr_t)ggml_backend_buffer_get_base(s->buffer);
        if ((uintptr_t)s->data<base) return nullptr;
        const size_t offset=(uintptr_t)s->data-base;
        const size_t allocation_size=ggml_backend_buffer_get_size(s->buffer);
        if (offset>allocation_size || n>allocation_size-offset) return nullptr;
        auto entry=allocations.find(s->buffer);
        if (entry==allocations.end()) {
            ggml_backend_buffer_t retained = nullptr;
            // Gemma split prefill keeps some K/V on CPU. Move the owned allocation only at commit.
            if (src->model.arch == LLM_ARCH_GEMMA4 && src->model.n_devices() > 0 && src->model.n_gpu_layers() > 0 &&
                    ggml_backend_buffer_get_type(s->buffer) == ggml_backend_cpu_buffer_type()) {
                for (auto & cb : src->ctxs_bufs) {
                    if (cb.second.get() == s->buffer) {
                        result->host_moves.emplace_back(result->buffers.size(), &cb.second);
                        result->buffers.emplace_back();
                        retained = s->buffer;
                        break;
                    }
                }
            }
            if (!retained) {
                ggml_backend_buffer_ptr acquired(view(s->buffer,0,allocation_size));
                if (acquired && (!ggml_backend_buffer_is_host(acquired.get()) ||
                    ggml_backend_buffer_get_size(acquired.get())<allocation_size ||
                    !ggml_backend_buffer_get_base(acquired.get()))) return nullptr;
                retained=acquired.get();
                if (acquired) {
                    ggml_backend_buffer_set_usage(acquired.get(), GGML_BACKEND_BUFFER_USAGE_ANY);
                    result->buffers.push_back(std::move(acquired));
                }
            }
            entry=allocations.emplace(s->buffer,retained).first;
        }
        ggml_backend_buffer_t binding_buffer=entry->second;
        uint8_t * ptr=nullptr;
        if (binding_buffer) {
            ptr=(uint8_t *)ggml_backend_buffer_get_base(binding_buffer)+offset;
            if ((uintptr_t)ptr % ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type())!=0) return nullptr;
            add_bytes(n_shared,n);
        } else {
            ggml_backend_buffer_ptr buffer;
            if (!allow_copy) return nullptr;
            buffer.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(),n));
            if (!buffer) throw std::bad_alloc();
            scratch.resize(std::min(n,size_t(1)<<20));
            auto out=(uint8_t *)ggml_backend_buffer_get_base(buffer.get());
            for(size_t pos=0;pos<n;) {
                const size_t len=std::min(scratch.size(),n-pos);
                ggml_backend_tensor_get(s,scratch.data(),pos,len);
                std::memcpy(out+pos,scratch.data(),len);
                pos+=len;
            }
            add_bytes(n_copied,n);
            ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_ANY);
            binding_buffer=buffer.get();
            ptr=(uint8_t *)ggml_backend_buffer_get_base(buffer.get());
            result->buffers.push_back(std::move(buffer));
        }
        result->bindings.push_back({d,binding_buffer,ptr});
        for (auto t : v?layers[i].v_stream:layers[i].k_stream) {
            if (t->view_src!=d || t->view_offs>n || ggml_nbytes(t)>n-t->view_offs) return nullptr;
            result->bindings.push_back({t,binding_buffer,ptr+t->view_offs});
        }
    }
    add_bytes(shared,n_shared); add_bytes(copied,n_copied);
    return result;
}

void llama_kv_cache_iswa::init_cpu_shared(const llama_memory_alloc_cb & alloc) {
    kv_base->init_cpu_shared(alloc);
    kv_swa->init_cpu_shared(alloc);
}

llama_memory_transfer_ptr llama_kv_cache_iswa::prepare_handoff(llama_memory_i & source, const llama_memory_view_cb & view, bool allow_copy, size_t & shared, size_t & copied) {
    auto src=dynamic_cast<llama_kv_cache_iswa *>(&source);
    if (!src || typeid(*src)!=typeid(llama_kv_cache_iswa) || typeid(*this)!=typeid(llama_kv_cache_iswa) || src==this) return nullptr;
    struct pair_transfer : llama_memory_transfer_i {
        llama_memory_transfer_ptr base,swa;
        void commit() noexcept override { base->commit(); swa->commit(); }
    };
    auto result=std::make_unique<pair_transfer>();
    size_t n_shared=0,n_copied=0;
    result->base=kv_base->prepare_handoff(*src->kv_base,view,allow_copy,n_shared,n_copied);
    if (!result->base) return nullptr;
    result->swa=kv_swa->prepare_handoff(*src->kv_swa,view,allow_copy,n_shared,n_copied);
    if (!result->swa) return nullptr;
    add_bytes(shared,n_shared); add_bytes(copied,n_copied);
    return result;
}
