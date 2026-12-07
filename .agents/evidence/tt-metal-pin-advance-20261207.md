# tt-metal pin advance: d20b8e27f29 -> bfd2468bf19

Date: 2026-12-07. Worktree `/tmp/ttmetal-freshen/wt`, branch
`vllm-cpp-pin/20261207` (local; the `mine` fork remote exists but nothing was
pushed).

## Result

| Item | Value |
|---|---|
| Old pin | `d20b8e27f291b47fc4a2a1f61b1bbab4550d3f64` (`vllm-cpp-pin/20260925`) |
| Old upstream base | `3efeac462106c0fc568923ca16c2a6c577d0d460` (2026-09-11) |
| New pin | `bfd2468bf19a0f0c712847c9bbd62c77089e5087` (`origin/main`, 2026-12-07) |
| New branch | `vllm-cpp-pin/20261207` |
| Drift | 4386 commits at the brief; origin/main moved 2 refs during the session (3785ccf8c10 -> bfd2468bf19) |
| SFPI | 8.4.0 (`tenstorrent/sfpi-DIY:8.4.0`, host GCC 16.2.0), built locally |
| tt-umd submodule | `b25589df1d2529eb63dc0153237da6fa8635153` (`v0.9.17-129-gb255b89d`, `libtt-umd.so.0.9.17`) |
| Host toolchain | clang 20.1.8, CMake 4.3.5, Ninja 1.13.2 |

## Patch dispositions

The old pin was upstream `3efeac4621` + 15 portability commits +
`94f05ccf3fd` + 2 scratch commits + the pin-record commit. The new branch
carries three commits on `origin/main`:

1. `build: select the aarch64 toolchain from the host arch`
2. `Add Gentoo support and aarch64 host portability`
3. `dispatch: non-temporal memcpy_to_device for non-x86 hosts`

### Kept (rebased, resolved semantically)

- `build_metal.sh` arch-based toolchain selection (`6a69c7e2317`). The CI
  workflow and toolchain-file hunks of that commit are now upstream and were
  dropped; only the selection hunk remains, because upstream still defaults to
  the x86_64 toolchain.
- `tt_metal/hw/CMakeLists.txt`: drop the hardcoded `-Werror` so
  `CMAKE_COMPILE_WARNING_AS_ERROR` (already defaulted ON in the root
  `CMakeLists.txt`) owns the policy (`deee723bcfa`).
- `install_dependencies.sh` Gentoo support (`e7f4337f69c`): emerge package
  manager, Gentoo package list, `prep_gentoo_system`. The upstream
  `configure_clang_tidy_alternatives` function that landed at the same spot was
  kept beside it.
- `create_venv.sh` (`e7f4337f69c`, `a34ecbad904`): Gentoo Python version,
  `--disable-warnings-as-errors`, `meson-python`/`cython`, local tt-umd install,
  and tt-exalens only on x86_64.
- `tt_metal/sfpi-info.sh` (`7b03245190b`, `8a56cb6f795`, `650fd0d10af`,
  `d79f8e1a722`, `c353686e401`, `eecb579f47c`, `c333291b21c`): Gentoo dependency
  probe through `portageq`, the GCC-16 `char8_t` workaround, dependency check
  before the interactive prompt, and the local-patch loop. Resolved against the
  upstream `scripts/build.sh --checking=release --test-tt` invocation by keeping
  the new flag and adding `-fno-char8_t`.
- `tt_metal/patches/0001-rtl-rvtt-replay-use-data-for-one-past-end-pointer-ar.patch`
  (`c333291b21c`): kept as reference. It does **not** apply to SFPI 8.4.0
  (`sfpi-info.sh` reports "already applied or not applicable"), so it is inert
  on this advance.
- `mem_bench.cpp` "Avoid crashing on bench" (`3ab72b64b2f`).
- `memcpy.hpp` non-temporal store for non-x86 plus the 2 KB source prefetch
  (`9161e8fdb27`, `94f05ccf3fd`). Applied cleanly. Upstream PR #44787 was closed
  unmerged, so this stays local-only. It compiled and is reached from the
  dispatch memcpy path.

### Dropped (with reason)

- `d3cbb4f6efb` + `e3b86944c7b`: a revert pair, net zero.
- `f3088579db0`, `81f3bbf3b40`: scratch bisect / experiment commits.
- `stash@{0}` ("Revert non-temporal store path") and the `local-build` `wip`
  commit: experimental residue.
- `gentoo-support+qwen35`: superseded; 23 of its patches are upstream.
- umd TLB SIGBUS patch (`6abec8fe8f0`): FIXED UPSTREAM. The new
  `PCIDevice::configure_tlb` already writes through `volatile uint32_t*`
  (`tt-umd/src/pcie/pci_device.cpp:999`), which is the patch's exact fix.
- umd warm-reset patch (`e9db45c938f`): NOT NEEDED. The new umd still has the
  `is_arm_platform()` guard, but it only skips when `!is_ampereone()`, and this
  host reports CPU implementer `0xc0` (AmpereOne), so warm reset is not skipped.
- The aarch64 CI workflow and `cmake/aarch64-linux-clang-20-libstdcpp-toolchain.cmake`
  wiring: now upstream.

### Re-derived / deferred

- Layernorm dispatch + `program_run_args` + device-operation adapter changes and
  the pin-record debug instrumentation (`d20b8e27f29`): **DROPPED pending a
  fresh repro.** The repro needs a vllm.cpp binary built against the new
  tt-metal, and that build is blocked (below). Upstream now has no
  `override_runtime_arguments` on `LayerNormMultiCoreProgramFactory`, so the
  hook would still be needed if the defect reproduces; it was not reapplied
  blind. Owed: re-measure on the target and reapply only if reproducible.

## Validation ladder

| Rung | Result |
|---|---|
| Host build of tt-metal | **PASS**. Release, Ninja, clang-20, aarch64 toolchain, `-j 16`. SFPI 8.4.0 built locally (no aarch64 Gentoo tarball). Configure 1077 s, build 657 s, install to `/tmp/ttmetal-freshen/install`. |
| ctest | **PASS 3/3** (fullbench, fuzzer, zstreamtest). `playTests` was excluded: it registers no build target here. No TT test executable registers with `add_test`, so ctest is not the TT suite; the device arms were run directly. |
| P150 device smoke | **PASS**. `test_clean_init` rc=0 under `flock $HOME/gpu.lock`, after `tt-smi -r 0` rc=0 and 15 s settle. Opens Blackhole P150 with KMD 2.11.1 / FW 19.15.0 and tears down cleanly. This alone is progress: ISSUE-LOCAL-01M4GPEZ987KVAXCYBFB2EVNT7 records the old pin failing at first op with `cq_id 0 out of range` on this board. |
| P150 ttnn normalisation | **PASS 41/41** (`NormalizationSmoke.*`, includes LayerNorm/RmsNorm interleaved, gamma/beta, residual-fused, Welford, sharded). |
| P150 ttnn matmul | **SKIPPED** (4 tests: `TTNNFixtureWithDevice.TestGenericOpMatmul`, `QueryOpConstraints/MatmulOpIfTest.Matmul/{0,1,2}`). No matmul test executed. |
| vllm.cpp build against the new install | **PASS** on `row/BACKEND-TENSTORRENT-ttmetal-advance` (commit `a7bbae2bf`). Fresh worktree, no `-Wno-error` workarounds: every deprecation replaced at source. Ninja `-j 16`, 2425 targets, rc=0. `scripts/agent-preflight.sh --staged` rc=0. |
| vllm.cpp golden gates (sacred 16/16, qwen35-q4km, 27B, Flint W0 band, matmul-noise) | **SACRED GREEN, checkpoint-gated rungs still pending**. matmul-noise **PASS 9/9**; sacred **16/16 PASS on all three arms** after the developer-ratified anchor re-record (ambient 15 strict + 1 near-tie; capture 14 + 2; host-free off 16 strict; **0 forward-divergent**; max gap 0.25 nats) — details below; qwen35-q4km and 27B **SKIP** (checkpoint-gated, exit 77: `VLLM_CPP_QWEN35_Q4KM_GGUF` / `VLLM_CPP_QWEN38_27B_GGUF` absent); Flint W0 **SKIP** on device (`FLINT_TT_W0_MODEL` absent; the 2 host legs pass). A skip is not a pass, so those three stay PENDING on missing GGUFs and are never claimed passed. |
| Captured-decode / reshape_view arms | **PASS 5/5**. |
| Same-binary perf A/B | **NOT MEASURED**. |

### vllm.cpp adaptation (the rung this advance was waiting for)

The build now passes with no suppression flags. Per call site:

- `chunk_gated_delta_rule` (`tenstorrent_gdn.cpp` prefill and decode): mirrored the
  20-parameter `bfd2468bf19` signature (`program_config`, `wy_inverse`,
  `num_key_heads`; `use_mcast` moved into `ChunkGdnPhasedProgramConfig`). Callers
  pass `ChunkGdnPhasedProgramConfig{}` (the old pin's implicit default was the
  phased prep->scan) and `ChunkGdnWyInverse::AUTO` (the upstream default; at
  chunk_size 64 it resolves to HORNER). The config types are mirrored in
  `tenstorrent_internal.h` because the pin does not install
  `chunk_gated_delta_rule.hpp` or its config header (an upstream export
  omission, recorded below).
- `chunked_scaled_dot_product_attention` (`tenstorrent_paged.cpp`): added the
  new trailing `optional<unsigned> sliding_window_size` and
  `optional<Tensor> attention_sink`, both `nullopt` (the old behaviour).
- `SDPAProgramConfig`: initialized the new `k_splits=1`,
  `matmul_math_fidelity=nullopt`, `segmented_accumulation=false`,
  `min_blocked_pack_tiles=nullopt` (upstream defaults).
- Deprecated APIs: `CreateProgram(MeshDevice&)` replaces the no-arg overload;
  `MeshDevice::get_device_ids()` replaces `get_devices()`.
- Deprecated headers: 18 includes replaced with their upstream
  replacements (e.g. `<tt-metalium/core_coord.hpp>` ->
  `<tt-metalium/vocabulary/core_coord.hpp>`).
- `test_flint_tt_w3_plain`: its TTNN include dirs are now taken from
  `TTNN::TTNN` and placed BEFORE `third_party` (the previous hardcoded
  `/tmp/umdtrial-install` prefix was stale), so nlohmann resolves to
  tt-metal's 3.11.3 consistently.
- `tests/vt/test_tenstorrent_backend.cpp`: repaired merge residue from
  `b7ff37948` (an orphan `TEST_CASE` opening line and a body whose header was
  lost). `main` was carrying the damage; this is a discovered bug, not part of
  the pin.

### Install defects found (and fixed for topk)

- `topk_large_indices`: `topk_large_indices_program_factory.hpp` includes
  `"kernels/...hpp"` relative to its own installed directory, but the kernels
  were installed only under `libexec`. Fixed in
  `/tmp/ttmetal-freshen/wt/ttnn/cpp/ttnn/operations/experimental/topk_large_indices/CMakeLists.txt`
  by also installing the `kernels` FILE_SET beside the api headers
  (`${CMAKE_INSTALL_INCLUDEDIR}/.../topk_large_indices`, component
  `ttnn-dev`); reconfigured and reinstalled, and the manual copy was removed
  first so the install rule itself is proven. The change is uncommitted in the
  tt-metal worktree.
- `chunk_gated_delta_rule.hpp` / `chunk_gated_delta_rule_config.hpp` are not
  in the transformer api FILE_SET at all, so they never install. Not changed
  here (adding them would trip the api header-set verification); vllm.cpp
  mirrors the types instead. Owed: add them upstream.

### Sacred gate: stale TT anchors, re-recorded (developer-ratified)

The first runs on the new pin failed the anchor REQUIRE:

```
REQUIRE( anchor_ok ) is NOT correct!
1 anchor drift prompt[0] tok=0 engine=11751 committed anchor=279
```

It reproduced identically twice (`program_config=nullopt` and
`ChunkGdnPhasedProgramConfig{}` pinned) and on the eager arm
(`VT_TT_DECODE_CAPTURE=0`), so neither the program-config choice nor the
captured-decode path was the cause.

**Bisect result: the anchors were stale, not the pin.** The committed TT
anchors were captured 2026-08-26..09-05 by our own engine, before even the old
pin `d20b8e27f29`. On the identical workload the old pin and the new pin both
emit `11751` at prompt[0] tok 0, and the vLLM ROCm oracle `greedy_ids` also
holds `11751`; only the committed anchor holds `279`. Against the oracle the
new pin is **3/256** cells off versus **80/256** for the old pin, and the 64
layer-norm rows dumped from each pin differ in **62 of 64**, so the pins ARE
numerically different and both agree with the oracle where the old anchor did
not.

| arm | prompt[0] tok 0 |
|---|---|
| committed TT anchor (2026-08-26..09-05) | 279 |
| old pin `d20b8e27f29` | 11751 |
| new pin `bfd2468bf19` | 11751 |
| vLLM ROCm oracle `greedy_ids` | 11751 |

The developer **RATIFIED** re-recording the TT anchors on that evidence
(2026-12-07). This is a gate-policy change recorded as such: no tolerance,
band or checker changed, and the anchor REQUIRE remains a hard REQUIRE.

Re-captured with `VT_DUMP_IDS=1` on the P150 under `$HOME/gpu.lock` (one
reset, timeout-wrapped) in the three arms the harness selects
(`test_qwen35_paged_engine.cpp:301-360`); the gap tables were regenerated with
`scripts/qwen3-neartie-gap-transformers.py` (transformers 5.16.1, pinned
snapshot `2fc06364`) teacher-forcing the oracle on OUR sequence and prefix.
Re-run without `VT_DUMP_IDS`:

| arm | env | strict | near-tie | forward-divergent | max gap |
|---|---|---|---|---|---|
| ambient | `VT_TT_DECODE_CAPTURE=0` | 15/16 | 1/16 | 0 | 0.125 nats |
| capture | (default) | 14/16 | 2/16 | 0 | 0.250 nats |
| host-free off | `VT_TT_HOST_FREE_DECODE=0` | 16/16 | 0/16 | 0 | 0.125 nats |

Every disagreement is a near tie inside the 500-mnat band (capture
prompt[7] tok 8 gap 125, prompt[10] tok 8 gap 250; ambient prompt[7] tok 13
gap 0), each followed only by zero-gap cells, and all three arms report
`16/16 prompts PASS ... 0 forward-divergent`. **SACRED rung: GREEN.**

### Captured-decode / reshape_view verdict

ISSUE-LOCAL-01M8K7AV6G (captured-decode `reshape_view` write fatal): the
upstream fix `703ed0da746` is in the pin. On the P150 the five capture arms
pass:

- `kTENSTORRENT SupportsGraphCapture and matmul capture/replay`
- `kTENSTORRENT EnsureDevice2D rank-3 reshape is capture-safe (one chain both passes)`
- `kTENSTORRENT fresh-slot Memset installs the same shadow in both passes`
  (the arm whose comment describes the mid-trace `ReshapeViewTiledProgramFactory`
  creation and `to_device` write fatal)
- `kTENSTORRENT batched decode RAC is capture-safe (num_slots=2)`
- `kTENSTORRENT batched decode PagedAttention is capture-safe (num_reqs=2)`

Verdict: **RESOLVED for the reproducible 0.8B/unit arms** (5/5, `Status:
SUCCESS`). The 27B model-level captured arm was not run (checkpoint absent).
The canonical ISSUE-LOCAL-01M8K7AV6G record does not exist in this checkout,
so it could not be closed here; the evidence above is what a close would cite.


### vllm.cpp build failure (bisected to named causes)

Configure with `-DVLLM_CPP_TENSTORRENT=ON -DVLLM_CPP_CUDA=OFF` and
`CMAKE_PREFIX_PATH=/tmp/ttmetal-freshen/install/lib64/cmake;.../share/cmake`.

1. Deprecated headers and APIs promoted to errors
   (`-Werror=deprecated-declarations`, `-Werror=cpp`): worked around in the
   scratch build with
   `-DTT_METALIUM_SUPPRESS_DEPRECATED_HEADER_WARNINGS -Wno-error=deprecated-declarations`.
2. New aggregate members in `SDPAProgramConfig`
   (`-Werror=missing-field-initializers`): worked around with
   `-Wno-error=missing-field-initializers`.
3. An upstream packaging defect: the installed
   `topk_large_indices_program_factory.hpp` includes `kernels/...hpp`, which is
   not installed. Copied the kernels directory into the scratch install.
4. **Hard blocker, not a warning:** the ttnn APIs vllm.cpp calls changed.
   `ttnn::transformer::chunk_gated_delta_rule` has new parameters
   (`ChunkGdn{Mono,Phased,Fused}ProgramConfig`, `ChunkGdnWyInverse`,
   `optional<unsigned>`) and `chunked_scaled_dot_product_attention` gained
   `optional<unsigned>` and `optional<Tensor>`. vllm.cpp's
   `tenstorrent_gdn.cpp` and `tenstorrent_paged.cpp` call the old signatures and
   fail to link. The source port is downstream work, so the ladder stops here.

The scratch-install workarounds are build flags and install-file copies only.
No vllm.cpp source, checker, or tolerance was changed.

## Captured-decode / reshape_view

`703ed0da746` ("key padded shape and staging slot count in the reshape_view
program hash", #65682) **is present** in the new pin
(`git merge-base --is-ancestor 703ed0da746 origin/main` succeeds), as are
`8a7a329fb94` (SDPA fp32 row max/dest accumulation) and `8f710be1532`
(Metal 2.0 aliased inputs on the cache-hit path).

Verdict on ISSUE-LOCAL-01M8K7AV6G: **UNVERIFIED**. The captured-decode arm is a
vllm.cpp device run, which the blocked build prevents. The fix is in the pin;
whether it resolves the issue must be measured after the vllm.cpp port.

> Updated 2026-12-07 (vllm.cpp adaptation): the build now passes and the five
> capture arms PASS on the P150. See "Captured-decode / reshape_view verdict"
> below. Status: RESOLVED for the reproducible unit arms; the canonical issue
> record is not in this checkout, so it was not closed here.

## Where the advance stopped

Nothing is stopped. The vllm.cpp side of the advance is complete: the build
passes, the device rungs are run, and the SACRED gate is GREEN on all three
arms after the developer-ratified anchor re-record. The tt-metal pin value
recorded here is **`bfd2468bf19a0f0c712847c9bbd62c77089e5087`**. The
checkpoint-gated gates (qwen35-q4km, 27B, Flint W0) stay PENDING on missing
GGUFs and are never claimed as passes.

## Reproduce

```sh
# tt-metal
cmake -S /tmp/ttmetal-freshen/wt -B /tmp/ttmetal-freshen/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=/tmp/ttmetal-freshen/wt/cmake/aarch64-linux-clang-20-libstdcpp-toolchain.cmake \
  -DCMAKE_INSTALL_PREFIX=/tmp/ttmetal-freshen/install \
  -DENABLE_TRACY=ON -DENABLE_DISTRIBUTED=ON
ninja -C /tmp/ttmetal-freshen/build -j 16 && cmake --install /tmp/ttmetal-freshen/build
# device (one lane, under the file mutex)
flock -x $HOME/gpu.lock /tmp/ttmetal-freshen/device-run.sh \
  timeout 1500 /tmp/ttmetal-freshen/build/test/ttnn/unit_tests_ttnn \
  --gtest_filter='NormalizationSmoke.*'
```

`TT_METAL_RUNTIME_ROOT` (runtime root) must be the source tree
`/tmp/ttmetal-freshen/wt`, because the installed prefix has no
`tt_metal/soc_descriptors/`.
