# Slime PPU (SAIL) Patch Stack — sglang v0.5.15.post1 / slime v0.4.0

PPU counterpart of `docker/amd_patch/` and `docker/npu_patch/`, used by
`docker/Dockerfile.ppu`. The design goal is to **reuse the community patches
verbatim**: the five official sglang patches and both Megatron patches under
`docker/patch/v0.5.15.post1/` are applied unchanged in content. Where the PPU
sglang fork has line-number/context drift, a small `*.fixup.patch` corrects the
community patch file itself (patch-the-patch) before it is applied. PPU-only
changes live in separate additive patches.

## Component version mapping

| Component        | Version/Commit                                              | Source                                                                 |
| ---------------- | ----------------------------------------------------------- | ---------------------------------------------------------------------- |
| Slime            | v0.4.0 (`0b0c277d`)                                         | [THUDM/slime](https://github.com/THUDM/slime/tree/v0.4.0)               |
| SGLang (PPU)     | `archived/v0.5.15.post1` (`808375f03c023b6c38e7175a2f351c3617d79229`) | [flytiger-eco/sglang-for-sail](https://github.com/flytiger-eco/sglang-for-sail) |
| sgl-kernel       | `0.4.4+v0.2.0.ppu2.2.1` (sgl-kernel 0.4.4), flytiger prebuilt PPU wheel | flytiger PyPI index (`sglang_kernel==0.4.4+v0.2.0.ppu2.2.1`), same approach as miles-for-sail |
| Megatron-LM      | `4b4acac9a1d28ea6829c8d4f566d75698a21249d` (core v0.19.2)   | [NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM)             |
| fla (PPU fork)   | `e992aa4ffc0f062d3b2c618553941a094383d7bf` + `pla==1.0.0`   | [t-head/flash-linear-attention-for-sail](https://github.com/t-head/flash-linear-attention-for-sail) |
| torch_memory_saver | `4d525cf378fdbfe7eb044909b8e66e112a508624`                | [zhuzilin/torch_memory_saver](https://github.com/zhuzilin/torch_memory_saver) |
| Base image       | `pkg.flytiger-eco.com/docker_release/pytorch:sdk2.2.1-2.11.0-ubuntu24.04-cuda13.0-py312-20261110` | flytiger registry (torch 2.11.0 / CUDA 13.0 / PPU SDK 2.2.1) |
| Reference image  | `pkg.flytiger-eco.com/docker_release/pytorch:sdk2.2.1-2.11.0-ubuntu24.04-cuda13.0-slime0.4.0-py312-20261111` | built from the monolithic `ppu-sglang0.5.15.post1_slime0.4.0.patch` |

## Files

| File | Role |
| ---- | ---- |
| `sglang.patch.fixup.patch` | Corrects `docker/patch/v0.5.15.post1/sglang.patch` for the PPU tree (5 relocated hunks: `dsa_indexer.py` x3, `memory_pool.py`, `model_runner.py`). |
| `sglang-top_p.patch.fixup.patch` | Corrects `sglang-top_p.patch` (1 relocated hunk: `disaggregation/utils.py`). |
| `sglang-deterministic.patch.fixup.patch` | Corrects `sglang-deterministic.patch`: relocates the `dsa_backend.py` hunk, rewrites the `moe_runner/deep_gemm.py` and `token_dispatcher/deepep.py` sections to the PPU layout (re-nested branches / pre-existing `_masked_m_cache` line), and drops the 4 sections listed below. |
| `sglang-ppu-extra.patch` | PPU-only sglang fixes applied after the community stack (9 files): `is_ppu` guards in `jit_kernel/dsa/__init__.py` and `eagle_worker_v2.py`, SAIL FLA routing to `pla.decode` (2 files), `Buffer/Config = None` ImportError placeholders in `deepep.py`, flashinfer import try/except in `flashinfer_utils.py`, DeepEP low-latency capability probe in `moe/utils.py` (both `resolve()` and `enable_low_latency()`), namespace-package `resolve_name` fix in `hook_registry.py`, and repeated-query head-gate expansion in `attention/dsa/dsa_indexer.py` (PPU fused/graph/no-q-scale gate paths, including the scalar `q_scale = 1` BF16 path and the no-q-scale graph fake signature). |
| `slime.patch` | PPU-only slime fixes on v0.4.0: barrier on each IPC gather group before `accelerator.ipc_collect()` (PP teardown race), empty `ASCEND_RT_VISIBLE_DEVICES` no longer misdetects NPU (Ray injects it empty), and `--rollout-health-check-timeout 10 -> 300` in the two quick-start cases. |
| `sglang-ppu-810e-deepep-ll-gate.patch` | 810E fix PPU-SGL-10: DeepEP low-latency is unsupported below compute capability 8.9 (810E reports 8.0); `auto`/`low_latency` resolve to normal dispatch, the deepep backend disables CUDA graphs, and an explicit `--deepep-mode low_latency` is changed to `normal` for the deepep backend (see PATCH-LOG.md, PPU-SGL-10). |
| `sglang-ppu-810e-health-check-timeout.patch` | 810E fix PPU-SGL-11: `SGLANG_HEALTH_CHECK_TIMEOUT` defaults to 300 s on 810E and the flashinfer sampling module is built in `Sampler.__init__` there (first-batch JIT builds exceeded the 20 s health check); 890 keeps the 20 s default and the first-batch build. |
| `sglang-ppu-810e-memsaver-cuda-graph.patch` | 810E fix PPU-SGL-12: on 810E `SGLANG_MEMORY_SAVER_CUDA_GRAPH` is ignored; CUDA graph memory stays outside torch_memory_saver (graph replay through its VMM hooks segfaulted in the PD decode engine). 890 keeps the switch. |
| `sglang-ppu-810e-fp8-marlin-prebuild.patch` | 810E fix PPU-SGL-13: the Marlin JIT module used by FP8 linear layers is built while the model is constructed instead of on the first batch (the build takes about 8 minutes on 810E and exceeded the scheduler watchdog). |
| `sglang-ppu-810e-ep-scatter-fp8-view.patch` | 810E fix PPU-SGL-14: `ep_scatter_sail` hands FP8 tensors to its Triton kernel as `uint8` views, because the PPU Triton compiler rejects FP8 pointer arguments on 810E (first batch of the DeepEP normal dispatch path). |
| `PATCH-LOG.md` | Ledger of every PPU patch ID: target files, problem solved, hardware, date, removal condition and verification history. Read it before adding or changing a patch. |

`sglang-release_hicache.patch` and `sglang-pull_weights.patch` apply to the PPU
tree without any fixup. Both Megatron patches apply without drift (verified
with plain `git apply`, no `--3way` needed); the Dockerfile still uses `--3way`
plus the conflict-marker gate, matching the community Dockerfile.

## Apply order (as in Dockerfile.ppu)

The source trees (sglang-for-sail, Megatron-LM, slime) are cloned and installed
editable in their pristine state first, together with every pip install; none of
those layers depends on the patch files. All patches are applied afterwards in
the Dockerfile's final "Patches" stage, so a patch change only rebuilds the last
few layers. The order inside that stage is:

1. Stage `docker/patch/v0.5.15.post1/sglang*.patch` and `megatron*.patch`, plus
   this directory, into scratch directories.
2. Apply every `*.fixup.patch` there (`git apply`, targets the `.patch` files).
3. In the sglang-for-sail checkout apply, in order: `sglang.patch`,
   `sglang-top_p.patch`, `sglang-release_hicache.patch`,
   `sglang-pull_weights.patch`, `sglang-deterministic.patch`, then
   `sglang-ppu-extra.patch`, then the `sglang-ppu-810e-*.patch` files in
   `PATCH-LOG.md` ID order. Each step is gated by `git apply --check` and a
   conflict-marker grep.
4. `slime.patch` on slime; then the Megatron patches (`--3way`) on Megatron-LM.
5. Gate the result with `compileall` on the three patched trees and imports of
   the patched sglang modules.

sgl-kernel is not built from this tree: the Dockerfile installs the flytiger
prebuilt wheel `sglang_kernel==0.4.4+v0.2.0.ppu2.2.1`. (The reference image's
source build needed a PPU nvcc `typename` fix in
`sgl-kernel/csrc/moe/fp8_blockwise_moe_kernel.cu`; a compile-only fix like that
is not relevant to the prebuilt wheel.)

## Sections dropped from sglang-deterministic.patch (and why)

| Section | Reason |
| ------- | ------ |
| `sgl-kernel/csrc/gemm/per_token_group_quant_8bit_v2.cu` | CUDA-only quantizer kernel; the PPU tree has a diverged variant and the PPU build does not use this path. The equivalent JIT kernel change (`python/sglang/jit_kernel/csrc/gemm/per_token_group_quant_8bit_v2.cuh`) IS applied. |
| `sgl-kernel/tests/test_per_token_group_quant_8bit.py` | Test for the skipped CUDA kernel behavior (SM90-gated). |
| `test/registered/debug_utils/test_tensor_dump_forward_hook.py` | Registered-test rewrite not ported by the original PPU build; the runtime change in `python/sglang/srt/debug_utils/tensor_dump_forward_hook.py` IS applied. |
| `test/registered/moe/test_deepep_ll_prefill_staging.py` | New registered test; the PPU tree lacks the community registered-test layout. The function it tests (`compute_deepep_ll_prefill_staging_slices`) IS added to `fused_moe_triton/layer.py`. |

## Equivalence guarantee and regeneration

The stack was generated and verified offline against the reference image
`...slime0.4.0-py312-20261111` (image id `e6f2d9a9dd8e`): applying fixups +
community patches + extra patches to the pristine PPU sglang tree
(`808375f`) reproduces the image's patched tree **byte-for-byte for all 70
modified files), with no other file touched; `slime.patch` (4 files) and the
Megatron patches (11 files) were verified the same way against the image layers.
The reference image built sgl-kernel from the sglang-for-sail tree; the Dockerfile
now installs flytiger's prebuilt wheel instead (see the version table above).

Review fixes after that verification intentionally diverge from the reference
image in three files: `moe/utils.py` (`enable_low_latency()` now also follows
the capability probe), `attention/dsa/dsa_indexer.py` (PPU gate helpers expand
heads after `_maybe_repeat_query_heads`), and slime's
`update_weight_from_tensor.py` (barrier scoped to `self._ipc_gather_group`). All
other files remain byte-identical.

The 810E-only patches (`sglang-ppu-810e-*.patch`, added 2026-12) are not part of
that equivalence: they change `moe/utils.py`, `server_args.py`, `http_server.py`,
`sampler.py`, `torch_memory_saver_adapter.py`, the three CUDA graph backends and
the two custom all-reduce modules on top of the verified tree. `PATCH-LOG.md`
lists them with their verification runs.

Working directory with the extraction/generation/verification scripts and
logs: `/cpfs/share/mentu.ljw/ppu-port-20261214/`

- `scripts/gen_fixups.py` — regenerates the fixups: extracts the pristine tree
  from the image's sglang-for-sail git (`git archive HEAD`), walks the community
  patches in apply order, relocates drifted hunks by unique-context anchoring,
  and emits `fixup = diff(original patch, adjusted patch)`.
- `scripts/verify_pipeline.sh` — end-to-end patch pipeline + byte-equivalence gate.
- `scripts/verify_dockerfile_flow.sh` — mirrors every patch RUN line of
  `Dockerfile.ppu` using the repo deliverables and gates sglang/slime/Megatron
  against the image layers.

When the community patch stack or the PPU sglang branch moves, rerun the
generation against the new reference and re-pass the equivalence gate before
updating this directory.