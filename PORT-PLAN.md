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
