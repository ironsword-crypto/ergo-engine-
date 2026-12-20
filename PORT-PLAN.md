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
- DSpark 5-layer draft head: speculative decoding. SKIPPED in v1
  (speed luxury, not correctness).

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
  ← in progress: config parser landed 2026-12-20, proven against the
  published config. MXFP4 kernel landed the same day, proven against
  hand-computed values. Checkpoint reader landed the same day: the real
  published index (65 shards, 1,275 tensors, 625,993,710,592 bytes) and
  real shard headers parsed — experts are fused per layer (one expert ≈
  33.5 MB, the streaming unit); headers are padded to 1 MiB. Remaining
  in M1: the tensor pager (mmap + bounded cache) and the tokenizer.

**Reporting law (the King's word, 2026-12-20): "Keep me reprised of mile
stones and progress as you work on it"** — every milestone and every proof
gate is reported to the King in the main chat as it lands, with what was
verified, in plain words. No silent stretches.
- M2: one-layer spike proven (gate).
- M3: dense backbone + full 64-layer forward through the streaming path
  (per the memory law — correctness is proven in the same memory shape
  the desktop will run; there is no resident build).
- M4: the learning cache tuned (hot-set pinning, one-layer-ahead prefetch)
  and the RAM ceiling proven under load — the desktop build.
- M5: serve mode (OpenAI-compatible), Hermes tool-task proof.
- M6: Vulkan hot-expert tier on the King's Arc (optional, after M4).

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

## Standing constraints

- Work lives in this VM workshop until the King calls for the desktop.
  The 626 GB weight pull goes nowhere until his desktop's free NVMe is
  verified and he gives the word for the download.
- Genesis week is not displaced: Mon Dec 21 slate and Tue Dec 22 genesis
  run first; this engine takes the hours around them.
- Expected end-state speed is Colibri-class (~1 tok/s order on desktop
  hardware): a mind for overnight/batch work, not live chat. Stated now,
  not discovered later.
