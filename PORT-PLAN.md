# Ergo Engine in Rust — Port Plan

Ordered by the King, 2026-12-20: "Lets spin it up" — following his questions on
Colibri (could it run Amazon Ergo on the desktop: no Ergo engine exists) and on
porting to Rust (counsel given and accepted: build it in Rust, build it ours).

## What we are building

A Rust inference engine for **Amazon Ergo** (1.1T-parameter MoE, ~55B active
per token, open weights) using **Colibri's design**: placement, not fitting.
The dense backbone (attention, embeddings, shared experts, the one dense
layer) stays resident in RAM; the routed experts live on NVMe and stream in
on demand behind a learning cache (per-layer LRU + measured hot set +
one-layer-ahead prefetch). The disk is the wall; the language is not.

Colibri itself (Apache-2.0, JustVugg/colibri) is the design reference — its
ideas and architecture, studied in the open. The code here is ours, written
in Rust, in the kingdom's house style, under the King's laws: local git from
day one, a vulnerability pass on every batch of new code, nothing called
done until it is proven in the running product.

## Public home (the King's order, 2026-12-20)

Public repository, so others can run Ergo without spending money:
**github.com/ironsword-crypto/ergo-engine-** — created by the King under
his account; the trailing hyphen in the name is his to keep ("It's fine
to leave it as is"). README and the full Apache-2.0 LICENSE are in and
verified on the public page. Pushes go from the King's desktop, whose
account SSH key GitHub already trusts.

## Granted permission: lossless compression (the King's word, 2026-12-20)

"If you need too you can also implement quantum compression as long as
its lossless." Recorded as granted scope, with the plain facts laid
before him: no technique by that name beats entropy on classical files —
lossless size is bounded by the data's own information content, and
MXFP4 weights are already near-random (expected entropy-coding gain:
a few percent at most). What the permission therefore covers in
practice: entropy coding of the weight stream (scales and nibbles),
adopted only if it is (1) **bit-exact lossless** — proven by round-trip
hash and dequant equality in tests, and (2) **measured** to be worth
its decompression cost. Any gain will be reported as measured, never
as advertised.

## The CPU law (the King's word, 2026-12-20)

"As long as we can run it with out a GPU." The engine is **CPU-only by
design** — the full road (every milestone, every gate) must run on a
machine with no GPU at all. This is also Colibri's own premise. Any GPU
tier (M6, the Vulkan hot-expert cache) is an optional accelerator for
those who have one, never a dependency: nothing in the engine may
require it, and the gates are all proven without it. Stated plainly,
CPU-only is the slow lane — the pace already reported to the King
(~1 tok/s order) is the CPU pace, not a GPU promise.

## The memory law (the King's word, 2026-12-20)

"Optimize ergo so it doesn't use all the memory usage as once." The engine
never holds the model. Concretely:

- **A declared RAM ceiling, set before anything loads** — the engine is
  designed to run inside 16 GB and must refuse, not thrash, past its cap.
- **Weights are memory-mapped from NVMe, never read in whole.** Only the
  dense backbone is pinned resident, and only within the ceiling.
  **Measured 2026-12-20 from the real checkpoint headers:** the backbone
  (attention, shared experts, embeddings, output head) is stored in
  **BF16 and totals roughly 42 GB** — it does not fit a 16 GB ceiling
  whole. The design consequence, now part of the plan: the backbone is
  itself streamed layer by layer (a token passes through the layers in
  order, so only the working layer's backbone need be resident), and the
  expert cache gets the memory the backbone flow leaves free. On a
  big-RAM machine the same code may pin more; the ceiling governs, not
  the hardware's generosity. The GGUF route (backbone pre-quantized)
  remains the alternative if flow-through proves too slow — measured at
  the forward-pass milestone, not guessed now.
- **Experts are visitors, not residents:** streamed per token through a
  cache with a hard size bound; eviction is LRU tempered by measured
  routing heat; a cold expert costs a disk read, never a memory blowout.
- **The KV cache is bounded by the architecture itself** — 48 of 64 layers
  attend over a 512-token window only; the 16 global layers' cache is
  budgeted and capped in the ceiling, not left to grow with the 1M context.
- **Streaming is the foundation, not a later optimisation.** Correctness
  proofs (the one-layer spike, the full forward pass) run through the same
  streaming path the desktop will use — there is no big-RAM resident build.

## Why Rust

- The hazardous machinery is the concurrent expert cache; Rust's ownership
  rules refuse whole families of those failures at compile time.
- Hugging Face's tokenizer and safetensors libraries are Rust-native —
  Ergo's tokenizer runs on its reference implementation.
- The kingdom's stack is Rust (node, wallet, miners). This engine is
  maintainable in-house, forever, by the same hand.

## Ergo's shape (from Amazon's published config and engineering post)

- 64 layers: layer 0 dense (ReLU² FFN, intermediate 32768); layers 1–63 MoE.
- MoE layer: 256 routed experts (non-gated ReLU², intermediate 4096),
  top-8 per token, sigmoid router with per-expert balancing bias
  (`sigmoid_topk`, deepseek-style balance), 1 shared expert (intermediate
  8192) always on, RMSNorm on each expert's output.
- Attention: GQA — 64 query heads, 8 KV heads, head dim 128; learned Q/K
  RMSNorm; 3:1 mix of sliding-window layers (512 tokens, RoPE) and global
  layers (NoPE, every 4th); gated residual blends (learned gates, not
  plain adds).
- Hidden 8192; vocab 262,144; context up to 1,048,576.
- Weights: experts in MXFP4 (4-bit, one scale per block of 32) — 626 GB
  checkpoint; BF16 2.22 TB; MXFP8 1.17 TB. A 622 GB MXFP4 GGUF exists
  (ggml-org) and llama.cpp ≥ v1.1.1 runs Ergo natively — our reference
  implementation for verification.
- DSpark 5-layer draft head: speculative decoding. Not in v1 — but
  named here as the largest single speed lever on the road (see the
  speed section); it joins as its own milestone once correctness stands.

## Verification ladder (the only road to "done")

1. **Kernel proofs** — MXFP4 dequantization and each kernel (matmul,
   RMSNorm, ReLU², sigmoid top-k router) against hand-computed and
   reference values on small tensors.
2. **One-layer spike** — a single Ergo MoE layer and a single attention
   layer, our Rust against the reference semantics (HF transformers Ergo
   code / llama.cpp), random small weights, outputs matched to tolerance.
   THIS IS THE FIRST PROOF GATE. Nothing larger is built until it passes.
3. **Full forward pass** on real weights for a short prompt, logits
   compared against llama.cpp's Ergo on the same prompt and weights.
4. **Coherent generation** on the King's desktop, on his screen.
5. **Hermes wire** — OpenAI-compatible serve mode; a staff-bot tool task
   through it (the standing test: a TOOL task, not a chat reply).

## Milestones

- M0: scaffold, plan, references pinned (Colibri source for study, Ergo
  config + tokenizer files). ✓ 2026-12-20
- M1: MXFP4 + GGUF/safetensors readers; config parser; tokenizer wired.
  ✓ **COMPLETE 2026-12-20** — all five pieces landed and proven:
  config parser, MXFP4 kernel, checkpoint reader, tensor pager, and
  the tokenizer (Ergo's real tokenizer.json loads through the engine;
  vocab exactly 262,144; text round-trips). 15 tests + the real-file
  test pass. (Detail of the day's landings follows.)
  Config parser landed 2026-12-20, proven against the
  published config. MXFP4 kernel landed the same day, proven against
  hand-computed values. Checkpoint reader landed the same day: the real
  published index (65 shards, 1,275 tensors, 625,993,710,592 bytes) and
  real shard headers parsed — experts are fused per layer (one expert ≈
  33.5 MB, the streaming unit); headers are padded to 1 MiB. Remaining
  Tensor pager landed the same day: positioned reads behind an
  LRU cache with a hard byte budget — tests prove the resident bytes
  never exceed the budget under pressure, the coldest entry (not the
  warmest) is evicted, and oversized ranges are refused rather than
  admitted. Remaining in M1: the tokenizer (Ergo's real tokenizer.json
  is in hand — BPE, 262,144 vocab, 549,662 merges — wiring remains).

**Reporting law (the King's word, 2026-12-20): "Keep me reprised of mile
stones and progress as you work on it"** — every milestone and every proof
gate is reported to the King in the main chat as it lands, with what was
verified, in plain words. No silent stretches.
- M2: one-layer spike proven (gate). ✓ **COMPLETE 2026-12-20 — GATE 2
  PASSED.** The reference semantics were taken from the actual
  transformers `modeling_ergo.py` / `configuration_ergo.py` (fetched
  from source, not memory). MoE half: router indices and weights exact,
  outputs < 1e-9. Attention half (same day): sliding attention with
  interleaved RoPE and a biting window mask, full attention with NoPE,
  Q/K RMSNorms, grouped-query repeat, and the residual gate — all
  reproduced < 1e-9. The dense layer-0 MLP is the shared expert's shape
  minus its norm (same proven ops). 16 tests + the real-file test pass.
- M3: dense backbone + full 64-layer forward through the streaming path
  (per the memory law — correctness is proven in the same memory shape
  the desktop will run; there is no resident build).
  **✓ GATE 3 PASSED 2026-12-21.** The road there, honestly recorded:
  the first full run went against the checkpoint on the 5400rpm HDD
  and was disk-bound (~72 MB/s of forward reads); the King stopped it
  and the weights moved whole onto the emptied NVMe (byte-verified).
  The NVMe run completed — and produced only newline tokens. The bug
  hunt followed: a static audit of the engine came back clean, and a
  full independent numpy forward (tools/ref_france.py) cleared the
  output head — the final state itself arrived corrupted. **Root
  cause, found 2026-12-21: the shared expert's two matrices
  (shared_up_proj / shared_down_proj) are stored TRANSPOSED in the
  checkpoint**, like the routed experts and the gate kernel before
  them; being square (8192×8192), the transposition was invisible to
  shape checks, and it corrupted all 63 MoE layers while the dense
  layer stayed clean. The probe with the shared expert read flipped
  crowned token 9997 "▁Paris" top-1 (logit 41.428) with a coherent
  top-5 and calm layer norms end to end. The fix (commit 4ebda65)
  adds `matvec_bf16_t` and reads the shared path in its stored
  [in, out] layout; nothing else in the shared path changed, and the
  suite stands 20/20. Proof in the fixed engine on the desktop:
  forward on "The capital of France is" → top-1 token 9997 "▁Paris",
  logit 41.4277, generated text " Paris." — Ergo speaks.
  **Measured speed, stated plainly:** ~110 s/token on the King's
  desktop under load (a clean timing run measured 235 s for 2 steps).
  M3 is a correctness build; the speed road is M4 below (learning
  cache tuned by measured heat, tier sealing) and the DSpark
  speculative-decoding milestone named in the speed section.
- M4: the learning cache tuned (hot-set pinning, one-layer-ahead prefetch)
  and the RAM ceiling proven under load — the desktop build.
  **The NVMe tier (King's ruling, late 2026-12-20: "implement the nvme
  to act as the cache buffer"; ceiling set by the King 2026-12-21:
  200 GB)** — a planned staging shelf of up to 200 GB
  on the desktop's project-drive NVMe (Crucial P3 Plus 2 TB, ~269 GB
  free; live-checked 2026-12-20) between the RAM cache and the
  spinning-disk vault: the full backbone (~42 GB) plus the measured
  hottest experts are copied there once (hash-verified), and the pager
  promotes/demotes across three tiers — RAM → NVMe → HDD. This is
  planned placement by the pager, not an OS swap file (the engine is
  built to never swap; mmap file pages never touch swap). The lever it
  pulls is tokens/s: every byte not RAM-resident arrives ~30× faster
  off NVMe than off the 5400rpm disk (output head alone is ~4.3 GB
  read per token: ~29 s of waiting off rust, <1 s off NVMe). M4
  measures tokens/s with and without the tier and reports both.
  Pipe work started 2026-12-21 on the King's order: the staging tool
  (`stage-tier`) lays the backbone plus a strided first tranche of
  experts under the ceiling, checksum-verified, and the store serves
  staged tensors/experts from the NVMe transparently; the learning
  cache re-stages by measured heat as M4 proceeds.
  **The two-shelf design (the King, 2026-12-21):** the same morning
  the King emptied a second NVMe and moved the models themselves
  onto it — "The 2 nvme drives should carry the thinking load much
  faster" — so the vault itself now lives on fast storage, and the
  tier's role becomes the second reader: shelf one holds the models
  whole (the emptied Crucial), shelf two holds staged copies of the
  hottest pieces (the project drive), one index over both. Three
  changes carry it: (1) the tier manifest keys everything by tensor
  name with tier-relative paths only, so a tier staged against one
  vault home serves the same checkpoint at any home (the vault moved
  homes the same day; unit-tested invariant); (2) the MoE fetch is
  two-shelf: when a layer's experts are chosen, two fetcher threads
  walk the shelves in parallel — staged experts streaming off the
  tier drive, vault-resident experts off the vault drive — warming
  both devices ahead of the compute, advisory only (results cannot
  depend on the fetchers); (3) the 5400rpm disk leaves the thinking
  path entirely — it measured ~72 MB/s on forward reads and ~45 MB/s
  on a plain copy, and the King named it the wall: "I think the
  5400 rpm drive was holding ergo back."
- **M4 speed program (the King's orders, 2026-12-21 19:57 + 20:03:
  "optimize ergo as much as possible" / "Hours into days is not
  usable").** Measured first, then phased; Gate 3 exact and the
  suite green at every phase; the memory law and thread caps hold
  throughout (the desktop stays usable; the miners keep their
  share).

  *The per-token data budget* (cold, from the checkpoint facts —
  this is what one generated token must touch): attention backbone
  ≈ 19.3 GB (wqkv 160 MB + wo 128 MB per layer × 64), shared expert
  ≈ 16.9 GB (268 MB × 63 MoE layers), routed experts ≈ 18.0 GB
  (8 × 35.65 MB × 63), dense layer 0 ≈ 1.07 GB, output head
  4.295 GB — **≈ 59.6 GB per token**. At the M3 pace (~110 s/token)
  the engine sustained only ~0.54 GB/s of that: the wall was never
  arithmetic, it was how the bytes were fetched (millions of small
  positioned reads; single-stream fetch; no overlap).

  *Phase 0 — measured baseline (desktop, real weights, in-situ
  load), 2026-12-21:* France forward + 8 generated, 13 steps,
  **99.8 s/step average** (prompt steps 69–112 s rising, generation
  71–149 s noisy as caches warmed), profile split: routed experts
  462.7 s (36%), shared expert 280.5 s (22%), router 202.5 s (16% —
  flagged: the gate matvec itself reads only 4 MB/layer, so this
  bucket is suspected of carrying wait time the Phase 0 timers
  attributed loosely), attention projections + output 270.2 s
  (21%), head 51.6 s (4%), dense 13.5 s, attention scores 4.3 s.
  Drive ceilings measured the same evening (direct I/O): vault
  NVMe 0.78 GB/s single-stream → 1.47 GB/s at 8 streams; project
  NVMe 0.87 → 2.08 GB/s at 4 streams; two shelves together
  ~3.6 GB/s — a ~17 s/token I/O floor if fetch were perfect,
  before any caching.

  *Phase 1 — streaming wins (landed):* the expert path was
  rewritten from two positioned reads per matrix row (~12,288
  syscalls per expert, ~6.2M per token) to whole-range blocked
  reads (commit d239357); a heat-aware bounded expert cache
  (evict coldest-heat first, `ERGO_EXPERT_CACHE_MB`, default
  4096 MiB ≈ 112 experts; hit/miss/eviction counters on the
  forward API) (cf891e9); backbone prefetch overlap — layer N+1's
  ranges are touched while layer N computes, bounded 8 MiB
  scratch, advisory only (0971c0b). Tier sealing (the staged
  154.2 GB made manifest-true) is this phase's desktop half.

  *Phase 2 — batched prefill (landed):* prompt ingestion no longer
  steps token-by-token. Chunked forward (32 positions): backbone
  matrices are read once per chunk and applied to all positions;
  the MoE groups positions by expert so each needed expert is read
  once per chunk. Per-position accumulation order mirrors the
  per-token kernels exactly, and a synthetic-checkpoint equivalence
  test (M2 fixture style, non-square shared expert so transposed
  reads cannot hide) proves prefill ≡ sequential stepping,
  including mixed step+chunk paths and post-prefill stepping
  (commits 7b645b8, 2a5e5cd). This is the lever that makes
  Hermes-scale prompts (10.5k tokens) finite: ingestion cost falls
  from ~59.6 GB/token toward the chunk's distinct-weight footprint.

  *Phase 3 — speculative decoding (landed, engine + serve/CLI
  wiring):* DSpark proper is **blocked on the checkpoint**: it
  carries no draft-head tensors (1,275 tensors, backbone only) and
  the reference implements no draft path — recorded here as a
  named future milestone for if Amazon publishes draft weights.
  What landed instead: n-gram/prompt-lookup drafting over the
  token history + greedy-exact batched verification in one
  chunk_forward pass, with KV rollback to the verified prefix.
  The generated stream is identical to sequential greedy (proven
  on the synthetic checkpoint); gains scale with text
  repetitiveness (commits 6aa0a39, 2f479f8).

  *Phase 4 — GPU portion (M6, named milestone, scoped
  2026-12-21):* Vulkan compute for the head/backbone matmuls on
  the Arc A770 (16 GB — a portion of the working set; streaming
  continues), CPU-only operation intact. Feasibility facts: glslc
  + glslangValidator present on the desktop, Intel Vulkan ICDs
  present, the `ash` crate fetchable. Not yet landed; lands only
  if it measures faster without breaking the CPU law.

  **GPU lane build (the King's order, 2026-12-22 12:03: "The GPU
  lane needs to be implemented")** — an optional accelerator
  beside the complete CPU path: flag-gated (ERGO_GPU=1), silent
  CPU fallback, 12 GiB VRAM cap (the card also drives the King's
  display and Plex), and a lane carries traffic only where it
  reproduces the CPU path BIT-FOR-BIT. **M1 — device bring-up +
  head kernel proof (2026-12-22):** device = Arc A770 over ANV
  (Mesa 26.3.2, Vulkan 1.4); no Level Zero loader on the machine.
  Three deliveries of the same head matvec (real 4.29 GB head,
  real activation dumped from the engine's own forward, Gate 3
  call) were measured against the CPU engine's own logits:
  (1) wgpu + WGSL kernel — NOT EXACT: 170,449 of 262,144 lanes
  differ (max 1.5e-5), the FMA-contraction signature; 63.6 ms/call
  vs ~300 ms CPU in-situ, and worthless at that price: an inexact
  kernel does not ship. (2) wgpu + glslc `precise` SPIR-V
  (NoContraction) — NOT EXACT, bit-identical output to (1):
  wgpu's naga round-trip (SPIR-V → IR → SPIR-V) drops the
  NoContraction decorations before ANV sees them. (3) **ash
  (raw Vulkan) + the same glslc SPIR-V, delivered untranslated —
  EXACT: all 262,144 logits bitwise identical to the CPU path,**
  top-1 9997 @ 41.4277 both sides. Timings (in-situ, shared
  machine): residency upload 4.29 GB in 632 ms (ReBAR memcpy,
  one-time); per call 177 ms mean (min 143) including x-in and
  logits-out, vs the CPU pinned head's 0.32 s/step quiet record
  (~300 ms in-situ the same hour). The lane's foundation is
  therefore ash, not wgpu; the wgpu module stays in the tree as
  the documented dead end. M1's speed is latency-bound (the
  no-contraction chain forbids FMA); tuning belongs to M2+,
  exactness was the gate.
  **M2 — resident head + shared path (2026-12-22):** the shared
  expert's transposed BF16 matvec (matvec_bf16_t) got the same
  treatment — a precise GLSL kernel computing the CPU path's
  per-slice partials, joined on CPU in the engine's own order;
  proven EXACT on a real layer's matrices through the whole
  block (up → ReLU² → down), bitwise on all 8,192 outputs.
  Wired into Forward behind ERGO_GPU=1: head resident from the
  RAM pin's bytes, then shared pairs ascending until the VRAM
  budget refuses — **31 of 63 shared layers resident, 12.77 GB
  of the 12 GiB cap**. End-to-end A/B on the France run (both
  arms in-situ beside the wave-2 worker's parallel run):
  generated ids identical, logits.bin BIT-IDENTICAL between the
  CPU and GPU arms — Gate 3 exact with the lane on. Section
  times moved as the benches promised (head 0.69 → 0.20 s/step;
  shared 11.67 → 7.53 s/step), but routed and attention time
  grew by contention between the two arms' runs, so the net
  step moved only 63.45 → 62.49 s/step in shared-machine
  conditions — the section wins are real, the net is inside
  contention noise, and a quiet-machine A/B is still owed.
  The chunk path (prefill/spec) stays CPU; the lane engages on
  the step path only.
  **M3 — heat-chosen expert residency (2026-12-22):** the
  routed experts' MXFP4 matvec got the precise treatment — a
  GLSL kernel that dequantizes on-device (E8M0 scale built by
  bits, never exp2; E2M1 magnitudes the CPU table's exact
  constants; `precise` chain per output row, exactly
  expert_compute's order), up with its ReLU² epilogue
  in-kernel, down reading the mid buffer on-card: one submit
  per expert. Proof bench on a real expert (layer 1, expert
  238 — the prose trace's hottest) with a real activation:
  **EXACT, all 8,192 outputs bitwise identical** to the
  serial CPU replica; 6.1 ms per whole expert vs 222 ms for
  the serial chain (the engine's threaded CPU cost sits
  between; the bench's point is exactness + the fetch
  disappearing). Residency: ensure_gpu reads ERGO_GPU_HEAT
  (the route analyzer's heat file) and places experts in
  global heat order after the head, up to ERGO_GPU_EXPERT_GB,
  then shared pairs fill the rest (ERGO_GPU_SHARED_LAYERS
  caps them). moe() serves resident experts from the lane and
  leaves the CPU load+compute, the per-expert norm and the
  topk weighted sum untouched; a GPU failure retires the lane
  mid-call and falls back. The chunk path stays CPU.
  **M4 — the integrated measurement (2026-12-22):** France
  run, 8 generations, arms back-to-back in one session,
  in-situ beside the wave-2 worker's forward run (load ~8–11
  on 8 cores — these are shared-machine numbers; a
  quiet-machine A/B remains owed, as after M2). Arm A, CPU:
  771.58 s over 13 steps, **59.35 s/step, gen steps 53.82
  s/token**. Arm C, lane on (head + 89 heat-chosen experts
  in 3.2 GB + 19 shared layers; VRAM 12.58 GB of the 12 GiB
  cap): 608.03 s, **46.77 s/step, gen steps 44.16 s/token** —
  12.6 s/step (−21%) under the same contention. Sections,
  A → C: moe_routed 482.9 → 403.0 s (the GPU served 873 of
  6,552 routed invocations, 13.3% — the prose trace's
  coverage prediction at this residency size; the trace is
  21 tokens thin and the wave-2 heat.json will choose a
  better set), moe_shared 126.7 → 80.9 s (19 GPU layers beat
  none; M2's 31-layer arm remains the shared ceiling),
  head 6.38 → 2.39 s. Attention sections also moved
  (77.7 → 57.0 s) — that is contention drift between the
  arms' windows, not a lane effect; attention is CPU in
  both arms. **Exactness: logits.bin BIT-IDENTICAL A vs C,
  generated ids identical — Gate 3 exact end-to-end with
  routed experts on the GPU.** Accounting as printed: RAM
  head pin 4.29 GB + expert cache 4.29 GB = 8.59 GB of the
  17 GB envelope, unchanged; VRAM 12.58 GB charged of the
  12 GiB cap. Suite: 33/33 default, 36/36 with the gpu
  feature (VM, this source). The lane stands complete
  against its brief: optional, flag-engaged, silently
  absent when no device answers, exact everywhere it
  carries traffic, and the CPU path whole beneath it.
  **Quiet-machine A/B (2026-12-22, the measurement owed
  since M2):** France run, 8 generations, three arms
  back-to-back on the idle desktop (load ≤0.3 at each
  launch, no Plex Transcoder, no other engine process;
  binary rebuilt from HEAD a14dce5 + the landed session
  wiring). Arm A, CPU only: 700.87 s, **53.91 s/step,
  gen steps 50.32 s/token** (cache 571 hits / 5,981
  misses — the fetch programme's counters exactly).
  Arm C(a), the M4 split as-run (prose-ranked heat,
  ERGO_GPU_EXPERT_GB=3.2, ERGO_GPU_SHARED_LAYERS=19):
  89 experts + 19 shared layers, VRAM 12.58 GB — 642.67 s,
  **49.44 s/step, gen 49.17 s/token**; sections vs A:
  head 8.29 → 2.42 s, moe_shared 120.51 → 91.84,
  moe_routed 430.54 → 409.42, attention unchanged within
  drift. Arm C(b), the combined prose+code rankings
  (traces/heat.txt — see the format note below) with the
  split left to the chooser's defaults: 112 experts
  (4.0 GB) + 17 shared layers, VRAM 12.86 GB — 654.60 s,
  **50.35 s/step, gen 48.01 s/token** (the fastest
  generation steps of the three; its prompt phase ran
  slower than C(a)'s, which is where the total went).
  **Exactness: logits.bin BIT-IDENTICAL across all three
  arms (md5 cfad95449efb68d397e810a2e8c01662), generated
  ids identical — Gate 3 exact in every arm.** RAM
  accounting unchanged in all arms (head pin 4.29 +
  cache 4.29 = 8.59 of 17 GB). The honest pricing: on
  the quiet machine the lane's net is **−8.3% (C(a)) /
  −6.6% (C(b)) of total step time, −2.3% / −4.6% on
  generation steps** — real but far below M4's in-situ
  −21%, which was a contention artifact: M4's CPU arm
  was inflated by the parallel worker (59.35 s/step)
  while the quiet CPU arm runs 53.91. The fuller
  combined ranking does NOT beat the prose-ranked set
  on the prose workload — its extra 23 residents are
  code-heat experts prose barely touches, bought with
  2 shared layers; residency choice is workload-shaped,
  as the trace said. *Format note:* the order named
  ERGO_GPU_HEAT=traces/heat.json for arm C(b);
  ensure_gpu's parser reads "layer expert count" text
  lines and heat.json (the analyzer's JSON rendering)
  yields exactly 0 parseable lines under it (verified
  by emulation) — the run therefore used traces/
  heat.txt, the text rendering of the identical combined
  rankings (same source traces, same order, first lines
  match entry-for-entry). Feeding the JSON literally
  would have placed zero experts and measured nothing.
  kingdom's nodes, miners and front end share the machine; load
  average ~8 on 8 CPUs during the runs, so these are honest
  working numbers, not idle-bench numbers):*
  - Baseline (Phase 0 binary): **99.8 s/step** average over the
    France run (13 steps); generated text exact.
  - Phase 1+2 binary, step path: step 0 = **95.0 s** with prefetch
    OFF vs **171.6 s** with prefetch ON — prefetch is a measured
    LOSS in-situ and now defaults off (commit bb09090). The
    blocked-read rewrite and expert cache do not move the
    single-step rate materially on their own: the step remains
    bound by ~59.6 GB of drive traffic per token at the
    ~0.4–0.5 GB/s the contended vault drive delivers to one
    process.
  - Phase 1d (parallel expert load + compute, commit 950b0dc),
    France run, 9 steps: **88.4 s/step average** (79 s/step
    excluding one 161.9 s contention outlier; generation steps
    58.5–78.0 s vs the baseline's 70.8–148.6 s). Profile:
    routed experts 472.1 s of 795.5 (59%), shared 127.4 (16%),
    attention proj+wo 133.6 (17%), head 22.1 (3%), router 16.9
    (2% — the baseline's 202 s router bucket did NOT reproduce;
    it was a Phase 0 timer artifact, the gate matvec is cheap as
    theory says). Gate 3 exact: top-1 9997 at logit 41.4277,
    identical to baseline. Expert cache: 292 hits vs 4,244 misses
    (6% hit rate) — at 4 GiB the cache holds ~112 experts while
    consecutive tokens route almost disjoint sets for ordinary
    text, so routed traffic stays ~17 GB/token; the cache pays
    only when generation fixates on a narrow expert set.
  - Prefill (desktop): **not measured** — two runs attempted,
    neither completed (the first was stopped to free the drive
    for staging contention reasons; the second was stopped under
    the 2026-12-21 21:36 stand-down below). VM-proven only.
  - Speculative generation (desktop): **not measured** (the
    stand-down landed first); VM-proven only.
  - Tier sealing: **not completed** — the stage-tier run was
    stopped mid-copy (drive contention); the tier directory
    holds partial staging with NO manifest and must not be
    attached until a full verified run completes.
  - **Stand-down (2026-12-21 21:36):** desktop measurement runs
    collided with the King's own use of his machine (Plex
    transcode starved during a run). All desktop runs are stood
    down until re-briefed; when re-authorized they must run
    niced + ionice'd, check the machine is idle first (no Plex
    Transcoder active, load low), and abort if the King's
    activity appears. VM-side work (code, fixtures, analysis)
    continues.

  *The wall, stated in measured terms (2026-12-21):* every token
  must touch ≈ 40.5 GB of dense weights (backbone 19.3 + shared
  16.9 + head 4.3) that no routing or caching can skip, plus
  routed experts. The two NVMe shelves together measured
  ~3.6 GB/s multi-stream. Even with a perfect expert cache and
  perfect overlap, dense traffic alone floors single-stream
  generation at ≈ 11 s/token (~0.09 tok/s) on this storage; at
  the contended in-situ rate (~0.5 GB/s to one process) the floor
  is far higher. **1 tok/s single-stream would require the
  ~40.5 GB dense set to be RAM-resident (the machine has 30 GB
  total; the memory law allows the engine ~16 GB) or a storage
  tier an order of magnitude faster** — it is not reachable by
  fetch tuning within the standing laws (fidelity, memory
  ceiling, CPU-only-is-enough). The levers that remain, in order
  of expected value: (1) seal the tier and run two-shelf — the
  dense set splits across both drives (~2× the single-drive
  rate); (2) speculative decoding on repetitive text (acceptance
  multiplies tokens per pass); (3) batched SERVE concurrency —
  several streams share each weight pass, so aggregate tok/s
  scales with streams even though single-stream latency does
  not; (4) direct-I/O / io_uring fetch to push each drive toward
  its sequential spec; (5) Phase 4 GPU portion — relieves
  compute, not the feed, so it ranks last against this wall.

  *Resumption (the King's order, 2026-12-22 00:02: "Get back to
  ergo optimization") — the five levers measured, in the work
  order's order. All desktop runs under the stand-down protocol
  (idle check, nice + ionice, self-abort on the King's activity);
  Gate 3 exact at every measurement (France top-1 9997 @
  41.4277, top-5 and generated stream identical); suite green
  throughout (27/27, then 28/28 with the step-4 test).*

  1. **Tier sealing + two-shelf — DONE, NO material single-stream
     gain.** The partial staging was cleanly redone: stage-tier
     re-run (200 GB ceiling) sealed **199,244,250,112 bytes,
     1,023 tensors, 4,158 experts** (66 of 256 per layer, stride
     3) with manifest written and every file checksum-verified;
     the tier is attachable and attaches. Two-shelf generation
     (France, tier attached): run A (ionice idle) 101.3 s/step,
     run B (ionice best-effort) 85.6 s/step, cache 571 hits /
     5,981 misses (8.7%) — statistically the vault-only Phase 1d
     number (88.4 s/step). Variance is contention-dominated
     (51–185 s steps); with only ~26% of routed experts staged,
     ~74% of routed bytes still come off the vault. The shelf
     split alone does not move single-stream rate.
  2. **Batched prefill desktop rate — measured as a bound; the
     design's premise fails on this hardware.** The chunk path
     was instrumented (commit 50b8a19) and run on a 74-token
     prompt with the tier attached: the FIRST 32-token chunk did
     not complete in 25 minutes (≥47 s/token; run stopped by
     exact PID, machine left clean), having read 126 GB via
     syscalls at a sustained ~0.08–0.14 GB/s in-situ. Why: at
     chunk 32, positions touch most of the expert pool per layer
     (~160 of 256), so routed traffic shrinks only ~1.6× while
     the chunk path adds per-(expert, position) dequantization
     compute; the ÷32 applies only to the backbone. Prefill's
     ceiling here is ~2–4× sequential ingestion, not an order of
     magnitude. (Sequential ingestion itself: ~48–99 s/token in
     the same runs.)
  3. **Speculative decoding on real text — no net win on this
     hardware; bounded, counters unrecovered.** The prose run
     (France prompt, ERGO_SPEC=1, tier + direct I/O) ingested
     cleanly (Gate 3 exact) but did not finish 16 tokens in
     ~15 minutes of generation (≥56 s/token effective — no
     better than stepping); the run was stopped by exact PID
     before its end-of-run counter line printed, so
     rounds/drafted/accepted are unmeasured. Mechanism: each
     round's verification is a chunk pass, and step 2 measured
     what a chunk pass costs here — the verify cost eats the
     acceptance win. The code-like run was not started (same
     verify cost; the prose bound already decides the lever on
     this machine). Revisit only if chunk cost falls.
  4. **Direct-I/O fetch — the one clear win; integrated.**
     tools/fetchbench.rs measured the choke precisely (4 GB,
     16 MiB blocks): a single buffered positioned-read stream
     sustains only **0.39 GB/s on BOTH drives**, while O_DIRECT
     sustains **1.73 GB/s (vault)** and **2.59 GB/s (project)**;
     8 direct streams add nothing over 1 — one direct stream
     saturates the pattern. Integration (commit 3d2851a):
     store::read_exact_direct serves the five hot read sites
     (matmat, matmat_t, matvec, matvec_t, expert read_range)
     through a lazily opened O_DIRECT twin per file, ranges
     expanded to 4096 alignment, buffered fallback on any
     failure — bytes identical by construction; unit test
     proves it on unaligned ranges and at EOF; suite 28/28.
     In-engine A/B (France, tier, ERGO_DIRECT_IO=1): Gate 3
     EXACT; total 62.0 s/step (vs 101.3 / 85.6 two-shelf
     buffered); generation steps 47.6/47.4/47.6/48.3/68.5/84.1/
     47.2/47.5 — **median 47.8 s/step, the best sustained rate
     of the program** (~1.7× the buffered median), the two slow
     steps coinciding with load spikes from the machine's other
     tenants. Still env-gated (default off) pending the King's
     word; recommended default-on.
  5. **Batched serve concurrency — measured honestly: the
     serve is serialized, so there is no sharing to measure
     yet.** tools/serve_probe.py (two concurrent identical
     clients, "The capital of France is", 4 tokens each, tier +
     direct I/O): first-served client **1,204 s** (357 s batched
     ingestion of 5 tokens + 847 s generation), second client
     **2,338 s wall** (its own serve time 1,133 s: 321 s
     ingestion — reuse=false, the identical prompt does not
     prefix-match once generation has advanced the state — +
     812 s generation). **Aggregate: 8 tokens in 2,338 s =
     0.0034 tok/s across 2 streams — concurrency adds exactly
     nothing; the second stream's latency is the sum of both.**
     Both replies identical (" Paris.\nThe"); serve generation
     runs the spec path (per request: 4 rounds, 7 drafted, 6
     accepted — high acceptance, but ~200 s per round in serve
     conditions, echoing step 3). A batched step (B sequences
     sharing weight passes, reusing the chunk path's position
     grouping with per-sequence KV) is the scoped
     implementation; it was NOT built in this pass — steps 2–3
     proved the chunk path's per-pass cost on this hardware is
     the binding constraint, so batching's expected aggregate
     gain must be re-argued from the chunk numbers before it
     is built, not assumed.

  *Resumption verdict:* best single-stream generation is now
  **~47.8 s/token median** (tier + O_DIRECT, in-situ) — the
  program's best, and still ~48× from the King's 1 tok/s,
  which remains unreachable within the standing laws for the
  reasons measured above. The remaining honest levers are the
  batched-serve build (aggregate, not latency), a second
  confirming run to make O_DIRECT the default, and the Phase 4
  GPU portion (compute relief only).
  6. **The fetch programme (the King's order, 2026-12-22 08:23:
     "Start building it") — five steps, each measured, Gate 3
     EXACT and the suite green at every step (31/31 at the
     end). Research: research-alt-methods-2026-12-22.md.**
     (a) *Direct I/O defaulted ON* (commit 9863200): the
     confirming run reproduced Gate 3 exactly with identical
     cache counters (571 hits / 5,981 misses); generation
     median 56.2 s under load ~9 against the 47.8 s quiet
     reference. ERGO_DIRECT_IO=0 disables.
     (b) *io_uring deep-queue fetch — NULL* (8484bc9): bench
     (4 GiB reads) — vault: direct 8-thread 1.96 GB/s vs uring
     QD128 1.96; project: 3.06 vs 3.12. The drives saturate
     near 2.0 / 3.1 GB/s here, well under their 5 GB/s rating;
     the bottleneck was never syscall overhead, and the
     research targets (~3.5 / ~4.5 GB/s) do not exist on this
     hardware state. Integrated and Gate-3-proven behind
     ERGO_URING (default OFF): a tie does not earn the default.
     (c) *Dense-set striping — the programme's win* (b9e1364):
     the 257 dense tensors interleaved in 4 MiB blocks across
     both drives (stage-stripes tool; staging FNV-verifies
     every tensor through the interleave; legs 20.8 GB each;
     canonical checkpoint untouched). Dense fetch per step
     26.5 → 14.6 s (−45%, ~2.5 GB/s combined effective);
     routed experts as control moved only −3%. Total 62.6 →
     46.9 s/step; generation median ~45 s.
     (d) *Output head pinned in RAM* (a95cc1b): head section
     3.13 → 1.41 (stripes) → 0.32 s/step (pin); worth
     −1.1 s/step on top of striping. Ceiling accounted and
     printed: 4.29 GB head + 4.29 GB cache budget = 8.59 of
     17 GB. ERGO_PIN_HEAD=0 disables.
     (e) *Short-draft speculation — NULL, research refuted*
     (e03de87): prose K=4 measured 50.9 s/token vs ~46 s plain
     (4 rounds, 4 drafted, 4 accepted — a verification round
     costs ~102 s for ~2 tokens out); a 24-token K=4 run was
     stopped unfinished at ~25 min; code K=4 likewise
     unfinished when stopped; K=6 not run (a wider draft
     cannot pay when K=4 is underwater). The ~36 GB/token
     arithmetic assumed a verification pass costs one pass of
     traffic; a chunk pass here fetches the union of routed
     experts across positions and re-does dense work per
     position — the same wall batched prefill hit. ERGO_SPEC_K
     ships (default 7, prior behaviour) with this record.
  *Fetch-programme verdict:* the stacked configuration
  (direct I/O default + stripes + head pin; uring and spec
  gated off on their measured nulls) generates at **~45 s/
  token median** (46.9 s/step overall) against the 47.8 s
  pre-programme best — a real but modest gain, earned almost
  entirely by striping. The research's stacked target of
  15–22 s/token is NOT met: it rested on drive rates
  (~3.5–4.5 GB/s per drive) that these drives do not sustain
  in this machine, and on verification arithmetic the chunk
  path refutes. Routed experts — 52% of step time, ~19 GB of
  miss traffic per token from the vault drive alone at
  ~1.7–2.0 GB/s — are now the binding constraint, and no
  step in this programme moved them.
  7. **The wave-2 programme (the King's orders, 2026-12-22
     11:23 "We need more ways to improve Ergo" → 11:58 "There
     well be no purchases" → 11:59 "The optimization needs to
     happen on the current hardware"; research:
     research-wave2-2026-12-22.md, whose measurement designs
     and pre-fixed decision rules bind every step). The Gen5 /
     purchase options are STRUCK by the King's ruling; the
     ceiling stands as it is. Steps in the research's ranked
     order, each gated by its rule:**
     (a) *Routing trace — DONE, and the pinning gate FAILS at
     its specified configuration.* ERGO_ROUTE_TRACE records
     the router's top-8 per MoE layer per token (off by
     default; write-only — a test proves traced ≡ untraced
     bit-for-bit; commits a6ccd97 + the flush follow-up).
     Traces (in traces/, Gate 3 exact throughout): prose —
     "The capital of France is" + 16 generated, 21 tokens,
     1,323 records; code (the check shape) — a Rust
     code-review prompt + 6 generated, 72 tokens, 4,536
     records (generated " a lack of atomicity."). Measured
     coverage C(H) (share of routed invocations the hottest
     H experts per layer absorb; uniform would be H×3.1%):
     code C(1) 7.9%, C(2) 13.3%, C(4) 21.3%, C(8) 32.5%,
     C(16) 47.0%; prose C(2) 16.9%, C(4) 28.7%; combined
     C(2) 11.1%. The skew is real but DAMPED — the research's
     Zipf-0.7 scenario, not its Zipf-1.0. By the research's
     own promise model (C × 17.3 GB / 1.85 GB/s), top-2/layer
     pinning (126 experts, 4.49 GB, the step's specified
     sizing inside the standing ceiling accounting) promises
     **1.25 s/token on the check workload — below the
     pre-fixed ≥2 s/token rule. Step 2 (hot-expert pinning)
     is therefore a MEASURED NULL at its gate and is NOT
     BUILT.** For the record, unrounded: top-4 on code
     promises 1.99 s/token and needs the cache trimmed to
     fit; top-8 promises 3.04 but its 17.98 GB cannot stand
     beside head + cache under the ceiling the King left as
     it is. The trace's second deliverable ships regardless:
     the machine-readable heat ranking (traces/heat.json —
     per layer, experts ranked by routing share with
     cumulative coverage and per-expert byte size; plus
     traces/heat.txt and traces/pins-top2.txt), which the
     GPU lane's residency chooser consumes directly.
     (b) *Heat-chosen re-staging + Sabrent shelf — heat data
     in hand; implementation proceeds code-side; the staging
     run and the Sabrent fetchbench are desktop work, HELD
     by the King's speed order (2026-12-22 13:41) until the
     GPU lane's M4 measurement lands.* The case survives the
     damped skew better than pinning did: re-aiming the
     tier's 66 experts/layer from stride to heat serves the
     hottest ~half of routed mass from the faster shelf
     instead of ~26%, and costs no RAM.
     (c) *Session-keyed cache — implementation proceeds
     code-side behind a flag; measurement held as above.*
     (d) *Next-layer prediction prefetch — MEASURED NULL at
     the bench stage; predictor NOT built.* Offline recall
     from the traces (tools/route_recall.py; affinity
     predictor trained on each trace's first half, scored on
     its second): identity carry-over recall@8 ≈ 0.03;
     learned affinity recall@8 0.41 (prose) / 0.32 (code) —
     NO better than the static hot set itself (0.48 / 0.32).
     The literature's ~90% next-layer recall does not
     reproduce on our routing; adjacent-layer choices carry
     no exploitable signal beyond marginal heat, which the
     heat-aware cache already holds. No build is warranted.
     (e) *Compression bench — ratios measured; decode rates
     owed on a desktop-class core (held as above); nothing
     built, per the step's bench-only rule.* On 8 real
     experts, streams split as specified (bench record:
     bench-compbench-2026-12-22.md): rANS order-0 combined
     1.157× (packed 1.104× — AT the nibble entropy bound,
     3.627 bits; scales 5.112×); zstd −3 combined 1.177×,
     −19 combined 1.188×. All clear the ≥1.15× ratio bar;
     the adoption rule's decode half (≥2× fetch rate per
     core) is expected to fail (research reference ~1.55
     GB/s/core for zstd) and will be measured, not assumed.
     (f) *The mixed-session trace is PENDING* (third workload;
     the speed order ruled it must not hold this record).
     It completes when the machine is released, and the
     combined curves/pins refresh then.
  *Wave-2 verdict so far:* the free programme's two
  measurement-gated builds (pinning, prediction) both failed
  their pre-fixed gates honestly — the routing on this
  checkpoint is damped-skew and cross-layer quiet, and no
  flag-waving changes that. What stands: the trace + heat
  ranking (feeding the GPU lane and step (b)/(c) above), the
  compression ratios, and the held measurements. The stacked
  ~45 s/token stands until the held steps measure.
- M5: serve mode (OpenAI-compatible), Hermes tool-task proof.
  **Concurrency from the start (King's note, 2026-12-20: "We can most
  likely assign multiple tasks at once")** — the serve mode takes a
  queue of tasks and works several at once, bounded by the machine:
  each concurrent stream carries its own expert-cache budget under
  the memory law, streams share the one CPU/disk, and tasks are
  partitioned by module so two workers never edit the same ground.
  A small crew run well, not an army run thin.
  **Serve mode landed 2026-12-21 (commit 431fd9a):** `ergo-engine
  serve` — an OpenAI-compatible endpoint on 127.0.0.1:19350 (POST
  /v1/chat/completions with SSE streaming, GET /v1/models, greedy
  decoding, exact-prefix KV reuse), running on the King's desktop
  against the NVMe vault copy. **Hermes integration stands through a
  documented bridge seam:** a dedicated Hermes profile `ergo` points
  at the endpoint, but Hermes' native agent loop was measured before
  use — one turn carries ~10,500 prompt tokens before any task
  (system text plus 19 tool definitions), which at the measured
  ~110 s/token is ~13 days of ingestion per turn. Protocol-valid,
  practically unusable at this speed. The bridge
  (~/.hermes/profiles/ergo/workspace/ergo-task.py) therefore sends
  Ergo ONE lean message — the task alone — streams the reply to a
  raw file as it generates, and writes the deliverable on completion.
  The seam and its limits are documented in that workspace's README.
  **First Hermes task (the King's ordered smoke job): a Pong game** —
  one self-contained HTML file, launched through the bridge
  2026-12-21 19:44 EST and still generating as this is written
  (75-token prompt ingestion ≈ 2.3 h at the measured pace, then the
  generation itself; ETA sometime 2026-12-22). Verification is
  scripted and waiting (tools/verify_pong.py: script syntax check +
  headless render). The native agent loop becomes practical when the
  speed milestones land — batched prefill and DSpark speculative
  decoding are the named levers.
- M6: Vulkan hot-expert tier on the King's Arc (optional accelerator
  only, after M4 — never required; see the CPU law).

## The King's bar, and the honest record (2026-12-20)

The King: "As long as it'll function the same as opus 5.5 I dont care."
Laid before him plainly, from Amazon's own launch table (12 benchmarks,
independently analysed): Ergo beats Opus 5.5 on DeepSWE (74.2 vs 71.3 —
real software-engineering work) and edges it on AutomationBench-AA
(70.0 vs 69.5); it trails on the other 10, widest on long-horizon agency
(Ultra Long Horizon 20.5 vs 60.1; FMR AI SWE 65.4 vs 85.3). Ergo is the
top tier of open weights, not Opus 5.5's equal across the board — a fact
about Amazon's model, not about this engine. This engine's promise is
fidelity: Ergo delivered unimpaired, the reference's own answers at the
reference's precision, inside the memory ceiling. The King answered
"Excellent" and the build proceeds on those terms.

## Ergo's posting (the King's ruling, 2026-12-20)

"Well use it to build the game" — and, minutes later, "And enhance the
kingdom." Ergo's seat is the game build and the kingdom's own works — the one
field where its published scores stand level with (and on DeepSWE, ahead
of) the frontier. Shape of the work: coding tasks queued to it through
Hermes, run long and overnight at Colibri-class speed; every line it
writes is reviewed and proven by Lord Shaft in the running product before
it stands — the bench law is untouched, Ergo drafts, Shaft answers for
the code. It joins game production when its own proof gates pass (serve
mode + tool-task proof); the Dec 23 engine start does not wait on it.

**The testament (King, 2026-12-20):** once this engine is complete, its
proving work is a **complete, full-scale rebuild of the kingdom FRONT
END in Unreal**. The front end, in the King's words, is simply what
allows him to interact with the kingdom directly — his presence in the
realm, his staff before him, the kingdom's state at his eye, his
orders given in the place itself; that directness is the rebuild's
first duty. **Its later phase, the King's stated ideal (2026-12-20):**
webcam integration — the King present on camera in the front end,
holding direct spoken conversations with the staff and the Queen,
face to face in the place itself. The voice-and-screen capability for
that phase exists in the wild as the open-source Skydive clones
(Freefall, Opensky, localdive — the interface reverse-engineered
within hours of OpenAI's Dec 14 launch; the local breed runs wholly
on-machine, which answers the kingdom data law). **The King's rule
for any of it: rewrite any code in Rust** — the clones are studied as
designs; no foreign code runs in the kingdom; the implementation is
ours, written in Rust by Lord Shaft's hand, as the Colibri design was
ported for the Ergo engine. **And it integrates with Ergo (the King's
word, same day):** Ergo is the capability's planner. The Rust layer
renders the screen as accessibility-tree text — a numbered list of
controls, the one form of "sight" a text model can read — and speaks
the King's instructions in; Ergo plans the steps; the Rust layer
carries them out, asking before anything that sends, deletes, or
pays. Speech in and out runs on local models, so the whole loop —
voice, screen, plan, action — stays inside the kingdom's walls, with
Ergo's serve mode as the seam. The front end is a different work
from the game and
stays separate from it (the game keeps its own Unreal road) — standing
capability carried one-to-one, with Ergo doing the building through
Hermes and Lord Shaft reviewing and proving every piece in the running
product. The Unity front end stands as the working kingdom until the
Unreal build proves itself in the King's eyes. Sequenced AFTER this
engine; it does not displace the freeze, the genesis, or the Dec 23
game-engine start.

## Second family: Muse Glimmer 1.5 (the King's order, 2026-12-20)

"Well look at downloading it after and porting it into our rust
project as well." Sequence ruled: **the Glimmer download starts only
after the Ergo download completes** (no competition for the wire or
the disk), and Glimmer is then **ported into this engine as a second
model family** — the Colibri pattern, one family module beside Ergo's.
Glimmer 1.5 (Meta, Dec 18 2026, Apache 2.0): 30B dense multimodal —
the eyes Ergo lacks (perception encoder, image + video in), DeepSWE
74.1 at xhigh by Meta's table, ~17 GB at INT4 against Ergo's 626 GB.
Variant choice settled at download time (2026-12-21): the King
ordered Glimmer down to park beside Ergo in /mnt/var/Unsorted/Glimmer,
and the **BF16 safetensors original (59.6 GB, 12 shards)** is what
came down — the port's faithful reference source; a small quant can
be fetched later if a deployment wants one. His stated purpose:
**"That way we can test running both at once under the new changes"**
— once Glimmer's family module stands, a dual-run test (Ergo and
Glimmer serving concurrently on the tier machinery) is part of the
proof set. Ergo remains the paramount build; Glimmer queues behind
it.
**Compute direction (the King, same day):** the same treatment as
Ergo — same readers, pager discipline, and proof-gate method — but
**run on the GPU**. The one hard number: INT4 weights are ~17.4 GB
against the desktop Arc A770's 16 GB VRAM, so the fit is a split, not
a swallow: GPU layers + RAM spill through the pager, or a smaller
quant wholly on-card. Rust GPU road is wgpu/Vulkan (the Arc speaks
Vulkan well); Meta's INT4 explicitly targets Intel GPUs among others.

## Speed — the streamlining road (the King's hope, 2026-12-20)

"Hopefully we can stream line it to operate faster." The levers, in the
order they pay, all inside the laws (CPU-only, lossless, ceiling):
1. **The learning cache + one-layer-ahead prefetch** (already the design)
   — most expert visits must hit RAM, not disk. This is the biggest
   everyday lever and it is tuned at M4, by measurement.
2. **Fused dequant-matmul with SIMD and all cores** — experts are never
   expanded to floats in memory; the 4-bit values are consumed where
   they land, across every core the machine has.
3. **DSpark speculative decoding** — Ergo ships a 5-layer draft head;
   drafting several tokens and verifying them in one pass is the largest
   single multiplier known for this class of engine. It is a later
   milestone of its own, after correctness — named here so the hope has
   an address.
The honest floor stays: streamlining buys multiples, not miracles. The
disk's read speed and the ~55B active parameters set the ceiling; the
goal is to reach what the hardware honestly allows, proven at M4.

## Standing constraints

- Work lives in this VM workshop until the King calls for the desktop.
  The 626 GB weight pull goes nowhere until his desktop's free NVMe is
  verified and he gives the word for the download.
- Genesis week is not displaced: Mon Dec 21 slate and Tue Dec 22 genesis
  run first; this engine takes the hours around them.
- Expected end-state speed is Colibri-class (~1 tok/s order on desktop
  hardware): a mind for overnight/batch work, not live chat. Stated now,
  not discovered later.
