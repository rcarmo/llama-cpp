#pragma once

#include "ggml-cpu.h"

#include <cstddef>

// Scope the CPU callback to one synchronous server prompt batch.
class server_zhouyi_scope {
public:
    server_zhouyi_scope(bool prompt_only);
    ~server_zhouyi_scope();
    server_zhouyi_scope(const server_zhouyi_scope &) = delete;
    server_zhouyi_scope & operator=(const server_zhouyi_scope &) = delete;

private:
    ggml_cpu_q4_tile_set_fn set = nullptr;
};
