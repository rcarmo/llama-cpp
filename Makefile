# Local operational wrapper; upstream uses CMake directly.
SHELL := /bin/bash
.DEFAULT_GOAL := build
.PHONY: paths configure build install clean
paths:
	@source tools/local/env.sh; printf '%s\n' "PROJECT_TMP_ROOT=$$PROJECT_TMP_ROOT" "TMPDIR=$$TMPDIR" "CCACHE_DIR=$$CCACHE_DIR" "CUDA_CACHE_PATH=$$CUDA_CACHE_PATH" "HF_HOME=$$HF_HOME"
configure:
	@source tools/local/env.sh; cmake -S . -B "$$PROJECT_TMP_ROOT/build/cuda" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=86 -DGGML_CCACHE=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
build: configure
	@source tools/local/env.sh; cmake --build "$$PROJECT_TMP_ROOT/build/cuda" --target llama-server -j 4
install: build
	@source tools/local/env.sh; dest="$$HOME/.local/lib/llama-cpp/$$(git rev-parse --short=12 HEAD)"; mkdir -p "$$dest"; cp -a "$$PROJECT_TMP_ROOT/build/cuda/bin/llama-server" "$$PROJECT_TMP_ROOT/build/cuda/bin/"*.so* "$$dest/"; echo "Installed $$dest"
clean:
	@source tools/local/env.sh; if systemctl --user is-active --quiet llama-cpp-build.service || systemctl --user is-active --quiet llama-qwen4.service; then echo 'Refusing clean while project service is active' >&2; exit 1; fi; rm -rf -- "$$PROJECT_TMP_ROOT/build/cuda"
