# Prior-feature reuse checklist

- [x] Feature: independent MTP device selection
  - Source: `--spec-draft-device`, `--n-gpu-layers-draft`
  - Applicability: tests whether the draft model can overlap the CPU target model
  - Status: applied
  - Implementation: campaign scripts; PanVK ballot guard in `ggml/src/ggml-vulkan/ggml-vulkan.cpp`
  - Evidence: Vulkan draft remained correct at 42/52 acceptance but measured 3.326 tok/s against 12.130 tok/s on CPU

- [x] Feature: profile-selected hot MoE residency
  - Source: `src/llama-model.cpp::init_moe_expert_cache`, `tools/moe-trace`
  - Applicability: pins the frequently routed experts to Vulkan while cold experts remain CPU-resident
  - Status: adapted
  - Implementation: fused `gate_up` cache tensors and per-expert `MUL_MAT_ID` submission in `src/llama-graph.cpp`
  - Evidence: 16 static slots uploaded 1201 MiB and produced identical text, but 9.879 tok/s versus 9.858 tok/s baseline is noise

- [x] Feature: general SLRU MoE cache
  - Source: `src/llama-moe-cache.cpp`
  - Applicability: supports online expert replacement when the routing distribution shifts
  - Status: adapted
  - Implementation: CPU-assigned layers can now use an explicitly selected accelerator cache device
  - Evidence: 2,400 MiB reached 67.15% decode hits but uploaded 26,104.45 MiB and ran at 1.705 tok/s

- [x] Feature: async CPU scheduler
  - Source: `--sched-async-cpu`, six `test-sched-async-cpu*` tests
  - Applicability: lets independent accelerator and CPU graph splits overlap
  - Status: applied
  - Implementation: used by static and SLRU candidates
  - Evidence: all six scheduler tests passed; uploads and synchronization still dominated the SLRU case

- [x] Feature: CPU host-buffer separation
  - Source: `--no-host`, `make_cpu_buft_list`
  - Applicability: prevents CPU compute from being scheduled through Vulkan host-buffer ownership
  - Status: adapted
  - Implementation: `llama_context` now consults the model's `no_host` state
  - Evidence: CPU baseline restored from about 0.5 tok/s with host-buffer ownership to 9.858 tok/s

- [x] Feature: lower-memory quantization
  - Source: prior Q2_K_XL comparison and Unsloth model release
  - Applicability: lower weight traffic can improve the memory-bandwidth-bound decode path
  - Status: applied
  - Implementation: UD-IQ4_XS downloaded and run as a target-only candidate with the existing Q8_0 MTP draft
  - Evidence: 11.817 tok/s median across 288 generated tokens versus 11.007 tok/s for UD-Q4_K_M

- [ ] Feature: NPU hot-expert placement
  - Source: kernel ACPI NPU0 resources; `GGML_BACKEND_DEVICE_TYPE_ACCEL`
  - Applicability: CIX P1 advertises an NPU
  - Status: deferred
  - Implementation: cache selection accepts ACCEL devices, but no NPU backend exists in this build
  - Evidence: no NPU kernel module or userspace device is exposed; OpenVINO reports no CIX NPU
