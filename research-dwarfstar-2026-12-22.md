# DwarfStar (antirez/ds4) — SSD-streaming MoE research

Researched 2026-12-22. Public web sources only; no code was downloaded or run.

**What it is.** DwarfStar is a self-contained native C inference engine by Salvatore
Sanfilippo (antirez, creator of Redis), repo
[github.com/antirez/ds4](https://github.com/antirez/ds4). It is deliberately narrow —
it only loads its own published GGUF files, not arbitrary GGUFs — and supports a short
model list including Amazon Ergo on Metal, CUDA and ROCm
([README, `ergo` branch](https://raw.githubusercontent.com/antirez/ds4/ergo/README.md)).

**Source key used inline below:**

- **[R]** README, `ergo` branch — https://raw.githubusercontent.com/antirez/ds4/ergo/README.md
- **[S]** docs/SSD_STREAMING.md, `ergo` branch — https://raw.githubusercontent.com/antirez/ds4/ergo/docs/SSD_STREAMING.md
- **[V]** docs/SERVER.md, `ergo` branch — https://raw.githubusercontent.com/antirez/ds4/ergo/docs/SERVER.md
- **[X]** XDA, "Running Amazon's 1.1-trillion-parameter model at home…", Dec 19 2026 — https://www.xda-developers.com/running-amazon-1-point-1-trillion-parameter-model-at-home/
- **[H]** Hugging Face model card, antirez/ergo-gguf — https://huggingface.co/antirez/ergo-gguf
- **[K]** Third-party code recon of ds4 main branch @ `84cc882` (Aug 2026), by kk-r — https://github.com/kk-r/dsv4-streaming/blob/HEAD/docs/ds4-recon.md — **not an antirez source**; it is a read of the DeepSeek/Metal code path, quoted here only where it is the sole documentation of a mechanism, and flagged each time.
- **[A]** AI Infrastructure Knowledge Base summary of the ds4 repo docs — https://ai-infrastructure.net/dwarfstar-ds4/ — secondary; used only to corroborate [K].

**Standing caveat.** Antirez's own docs [R][S][V] describe the cache's *interface*
(sizing, preload, cross-layer pool, lookahead) but never name the eviction algorithm.
The eviction/scheduling internals in §1–§2 come from [K]'s code read of the
DeepSeek V4 / Metal path on the main branch. The Ergo-on-ROCm path (the XDA
configuration) may differ; no primary source found states its eviction policy.

---

## 0. The Ergo configuration in the XDA run

- Ergo: 1.1T parameters, 55B active per token; 64 layers, 63 of them MoE with 256
  experts each, router picks 8 plus 1 always-on shared expert → 504 routed expert
  reads per token if nothing is cached [X].
- DwarfStar's SSD-streaming mode keeps attention layers and shared experts in GPU
  memory and pulls routed experts off the drive on demand [X]; the README says the
  same for Ergo: "The engine keeps attention, shared experts, and the output
  projection in GPU-accessible memory. It reads embedding rows and routed expert
  pairs on demand" [R].
- The weights are antirez's 368 GB two-bit GGUF (see §5); with it, the 128 GB
  machine had room for a **64.69 GiB expert cache holding 3,533 of Ergo's 16,128
  routed experts — about 22%** [X]. Arithmetic check: 3,533 × 18.75 MiB ≈ 64.7 GiB,
  matching the stated pair size [R].

## 1. Expert cache design

**Unit of caching.** The cache unit is one **expert pair**: a single expert's up and
down projections, **18.75 MiB per pair** in the Ergo Q2 GGUF, settable via
`--ssd-streaming-cache-experts N` (pair count) or a byte budget such as `32GB`
[R][S]. (Ergo has no routed gate projection — it uses squared ReLU — so a pair is
up+down only [R][H]. For DeepSeek models the same unit is three slices —
gate/up/down — fetched as up to `3 × MAX_SELECTED` pread tasks [K].)

**One global pool across all layers — not per-layer partitions.** The streaming doc
states the default policy for GLM explicitly: "By default, GLM spends the cache
budget on selected experts across all layers" (the alternative,
`--ssd-streaming-full-layers N`, reserving whole prefix layers, is opt-in) [S].
[K]'s code read confirms the mechanism for the Metal path: a "global (not per-layer)
slab cache keyed `(layer, expert)`", with a design comment quoted verbatim: *"The
residency policy is global: every layer can use any expert slot it routes to … A
per-layer cap made cache size depend on model depth rather than the actual byte
budget"* [K]. Experts are therefore identified by the pair **(layer, expert
index)** [K][A].

**Sizing.** A byte budget is "a target, not a guaranteed allocation": DwarfStar
reserves routed-prefill headroom and fits the cache to what remains after model,
graph, context and backend budgets; the effective cache can be smaller than
requested [S]. Automatic sizing (the XDA run's mode) takes ~80% of the backend's
recommended working set minus non-routed weights [K][A]; the README adds that when
the model exceeds the Metal working set, the automatic cache deliberately leaves
memory for the OS page cache [R]. Non-routed weights and KV state are **additional
to** the expert-cache budget [S], and an oversized expert cache can displace the
resident non-routed weights and *slow* decoding [S].

**Eviction policy.** Not LRU on the primary path. Per [K]'s code read of the Metal
backend, victims are chosen by **routing hotness: a selection-frequency counter
with decay** (`DS4_METAL_STREAM_EXPERT_HOTNESS_DECAY_TOKENS = 16`), chosen by a
global victim scan per miss; the design comment is quoted: *"Route hotness counts
selected experts even when they miss. Hit-count LFU penalizes experts that are
repeatedly selected but evicted before a second hit"* [K]. [A] corroborates:
"the primary Metal backend evicts the expert with the lowest decayed route-hotness
counter (recency as tiebreak), while the CUDA backend uses plain LRU" [A].
Cache slots are mlock'd single-size-class slab buffers, and on eviction the engine
issues `posix_madvise(DONTNEED)` on the evicted expert's mmap'd file pages so they
stop competing with the page cache [K].

**Overflow behaviour.** When one layer's selected set exceeds what the cache can
hold, the extra experts are **not** forced through the cache: they are addressed
straight into the mmap'd model views and served by page-cache/page-fault reads, so
overflow creates no eviction pressure [K].

**Preload (warm start).** Preloading is on by default and the docs advise leaving
it on [S]. `--ssd-streaming-preload-experts N` "reads up to N of the most
frequently routed pairs at startup **using the ranking in the GGUF**";
`--ssd-streaming-cold` skips it [R]. The ranking is a calibration artifact: the
Ergo conversion calibrated on 8,192 tokens from 39 prompts and reached 16,076 of
the 16,128 routed experts [R]. For DeepSeek, [K] reports measured popularity
tables shipped in the source (`ds4_streaming_hotlist.inc`, `{layer, expert}` pairs
sorted by hits) pre-seeding up to 4,096 experts [K].

### The key question: does the cache exploit reuse ACROSS tokens?

**Yes — that is its entire mechanism, and the sources give quantitative evidence.**

- The pool is a single global (layer, expert)-keyed cache living for the whole
  process run; nothing in any source describes per-token or per-request resets
  [S][K]. A hit is simply a (layer, expert) pair selected by the router that is
  still resident from an earlier token [K][A].
- **Byte-level evidence (XDA's own measurements).** Uncached demand is
  504 pairs × 18.75 MiB ≈ 9.45 GB of expert reads per token (XDA's drive-only
  bound: at 7.23 GB/s the SSD could serve ~367 expert reads/s, capping generation
  at ~0.73 t/s if every expert came off the drive). Measured data actually read
  per token, by cache size [X]:

  | Expert cache | Read per token | Implied share of expert demand served from cache | Output speed |
  | --- | --- | --- | --- |
  | 64.69 GiB (default) | ~2.9 GB | **~70%** | 0.95 t/s |
  | 31.99 GiB | ~5.0 GB | ~47% | 0.78 t/s |
  | 15.99 GiB | ~4.75 GB | ~50% | 0.78 t/s |

  XDA states the conclusion directly: the 22%-sized cache "supplies around 70% of
  the experts each token needs, **because consecutive tokens keep reusing many of
  the same ones**" [X]. Note the "70%" is a byte-weighted share of expert demand,
  and the 16 GiB row is not monotone against the 32 GiB row in bytes read
  (4.75 < 5.0 GB) while speed is identical — XDA's own summary is that cache size
  behaved as "a threshold, not a slope": only the full 64.69 GiB cache changed
  the speed [X].
- **Why the reuse exists, per the design.** The eviction policy is built for it:
  hotness counts *selections* (including selections that miss), so an expert that
  the router keeps choosing is retained even before it scores a second hit [K];
  and the startup preload exists because "expert usage is heavily skewed in
  practice" [A]. A separate, workload-level datapoint in [S]: with a 61.35 GiB
  effective cache, caching short tool-result prompts cut a 16-token append from
  30.8 s to 2.9 s — reuse across *requests* in a session, with identical logits
  [S].
- **Counter-evidence / limit.** Preload did **not** pay in XDA's short cold CLI
  runs: +10 s startup, 0.92 t/s vs 0.95 without [X]. XDA's stated fix is server
  mode, "so the cache stays warm between requests" [X] — i.e. the reuse dividend
  is a *temporal, within-process* effect and needs a long-lived process and
  enough tokens to amortise.

## 2. Read/compute scheduling

**Layer-serial dependency.** Routers only reveal layer *n+1*'s experts after layer
*n* computes, so at decode the drive and GPU alternate: "DwarfStar reads a
handful, computes, then reads the next handful… neither can run ahead of the
other", 64 times per token [X]. Measured consequence on the XDA machine: SSD
averaged ~2.8 GB/s against a fio-proven 7.23 GB/s, GPU busy ~67%, drive
utilisation bouncing 25–80% [X]. XDA's decomposition: ~0.12 s per GB read, with
0.65–0.7 s of every ~1.05 s token independent of the SSD [X].

**Within a layer, fetch overlaps compute that doesn't depend on routing** [K]:

- After the router produces selected ids, an **async service thread** stages the
  cache load (slot assignment, pread-pool dispatch) *while the GPU computes the
  shared expert*, which depends only on the norm, not on routing
  (`overlap_selected_shared` / `async_selected_load` in `ds4.c`) [K]. If the
  service thread cannot stage without waiting on the GPU, the main thread retries
  the load synchronously [K].
- **Resident/missing split:** experts already cached are submitted to the GPU
  immediately; missing ones are pread concurrently by a dedicated **pread worker
  thread pool**; a second stage binds the arrived experts and completes, with the
  final down/sum accumulation issued once, in a fixed order, after all pieces
  exist [K]. On CUDA/ROCm the README describes the same shape from the other
  side: the backends "read the experts selected by each batch and **start
  evaluating them as reads finish**" [R].
- Reads are explicit `pread` at GGUF offsets (no repacking; GGUF stores routed
  tensors expert-major so each expert's slice is contiguous), layered over an
  mmap'd model, with `fcntl(F_RDADVISE)` readahead hints; on Linux/CUDA, staging
  reads use `O_DIRECT` when available with fallback to buffered pread [K]. XDA's
  disk logging during generation saw 10–50 small requests of ~120 KB in flight —
  very different from fio's eight queued 18.75 MiB reads — consistent with
  many small per-slice preads plus page-cache effects rather than a few large
  sequential reads [X].
- Multi-layer command buffers let CPU encoding of later layers overlap GPU
  execution of earlier ones; the only per-layer host readback is the tiny
  selected-ids tensor, hidden behind the shared-expert overlap [K].

**Next-layer lookahead (prediction).** Documented in primary sources for the
**V4.1 Flash Metal decode** path only: when measured per-token storage reads are
substantial, the runtime "runs the next layer's router early and asks macOS to
read ahead for up to four likely experts"; the real router still selects from the
completed layer output, reads for confirmed misses start as soon as the choice is
ready (while Metal runs the shared expert), and prediction switches itself off as
the file warms in the OS cache [S]. No primary source found claims this for the
Ergo or ROCm paths.

**Prefill is a different regime.** Streaming prefill walks layer-major with
parallel page-in worker threads and double-buffering (on Metal, "large batches
can stream the next layer into a second buffer while the GPU evaluates the
current one. Both buffers count toward the configured expert cache" [R]); the
budget explicitly reserves headroom for "the two full routed layers used by
overlapped streaming prefill" [K]. Critically, **prefill loads may read and fill
the expert cache but never evict** — a long prompt cannot cycle out the warm
decode working set [K]. CUDA prefill instead reads selected experts **in file
order, coalescing adjacent reads**, and does not prefetch the whole next layer
(single-token decode keeps router order to avoid a slowdown with small caches)
[S].

## 3. Dense side: what stays resident, precision, per-token traffic

- Resident in GPU-accessible memory: **attention layers, shared experts, and the
  output projection** [R][X]. Embedding rows are *not* resident — they are read
  on demand like expert pairs [R].
- Precision: everything outside the routed experts keeps its released precision —
  "The router and all other tensors retain their released BF16 or F32 precision"
  [R]; "All 1,023 tensors outside the routed experts match Amazon's checkpoint
  byte for byte after accounting for matrix layout" [R][H].
- Per-token traffic: XDA measured/derived that "every token still has to read
  around **42 GB of attention weights, shared experts, and output layer from
  memory**, because those stay at full precision" [X]. Combined with §2's
  decomposition, at the default cache roughly **one third of each token's time
  is SSD reads and two thirds is this dense traffic plus math** [X]. This dense
  haul is only possible because the machine has 128 GB of unified memory; it is
  the main reason the design's centre of gravity is RAM, not the drive ("more
  memory helps far more than a faster SSD" [X]).

## 4. Server mode

- `ds4-server` exposes OpenAI-style (`/v1/chat/completions`, `/v1/responses`,
  `/v1/completions`) and Anthropic-style (`/v1/messages`) APIs on
  `127.0.0.1:8000` by default; for Ergo it advertises the model as `amazon-ergo`
  [V][R].
- **Warm expert cache:** the server is one long-lived process holding one expert
  cache, so the cache persists across requests for the life of the process. This
  is exactly the property XDA identifies as the remedy for preload not paying
  off in one-shot runs: "The fix for that is running DwarfStar as a server, so
  the cache stays warm between requests" [X]. (No primary source describes a
  separate expert-cache persistence feature; persistence across *restarts*
  exists for KV state, below, not for the expert cache.)
- **Sessions:** by default there is one resident session; `--batched-session N`
  preallocates N independent KV states and queues requests when all slots are
  busy; idle slots may be cached before reuse and **active requests are not
  evicted**; slots can share one prefill workspace [V]. On Metal SSD-streaming
  paths, multi-session decode uses an "ordered fallback" (rows executed
  separately — concurrency and fairness, not batched speedup) [V].
- **Disk KV cache:** `--kv-disk-dir` with `--kv-disk-space-mb` saves useful
  prefixes "across slot reuse and server restarts". On a new request the server
  tries, in order: the live token prefix, compatible rendered-text prefixes from
  disk, then prefills only the new suffix [V]. The CLI/agent equivalent stores
  sessions in `~/.ds4/kvcache` with `/save`, `/switch`, `/list`, `/del` [R].

## 5. The 2-bit GGUF — what it is (structure only; ruled out for adoption)

- **GGUF** is the llama.cpp/GGML single-file model format: a header with
  key–value metadata, a tensor directory, then tensor data; DwarfStar's engine
  is built around GGUF quant layouts and tables adapted from GGML, though it
  does not link GGML [R]. DwarfStar loads **only its own** GGUF files [R].
- The Ergo file: a **single 368,112,467,968-byte (342.83 GiB) GGUF**, SHA-256
  `5458f08f965cbdb78a3b891db497e603f266ba306b818567966c8cf4b3c74e72` [R][H] —
  i.e. the 626 GB MXFP4 checkpoint compressed to ~59% of its size.
- The recipe is **asymmetric**: only the routed experts are crushed — **up
  projections IQ2_XXS, down projections Q2_K**, both ≈2-bit formats,
  importance-calibrated (imatrix) on 8,192 tokens from 39 prompts [R][H].
  Everything else — attention, shared experts, router, output — stays BF16/F32,
  byte-identical to the checkpoint [R].
- The loss is real and measured by the project itself: on a held-out 190-token
  comparison against HF Transformers, perplexity moved **4.563 (original MXFP4)
  → 4.753 (GGUF)**; top-1 decode agreement with the reference was 188/191
  prefixes on Metal and ROCm, 186/191 on CUDA [R].
- **Ruling-out note (for our purposes):** the lossy step is confined to the
  routed experts, but it is not optional in their design — the whole capacity
  story (368 GB file, 18.75 MiB pairs, 64.69 GiB cache holding 22%) is priced in
  2-bit expert bytes. At lossless MXFP4 size an expert pair is ~35.65 MB, so the
  same 64.69 GiB cache would hold ~11% of experts, and our ~16 GB ceiling would
  hold ~2.7%.

## 6. Stated numbers

**Ergo, antirez's own table** (each machine 128 GB, full GGUF from its local SSD,
automatic cache sizing; prefill in t/s at prompt lengths 128 / 512 / 2,048 /
8,000; decode = 190 teacher-forced tokens after a one-token prompt) [R]:

| Machine | 128 | 512 | 2,048 | 8,000 | Decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| M5 Max · Metal | 9.13 | 21.68 | 68.78 | 70.11 | **1.66 t/s** |
| DGX Spark GB10 · CUDA | 8.01 | 23.93 | 46.87 | 55.61 | **1.60 t/s** |
| Strix Halo Radeon 8060S · ROCm | 3.16 | 9.98 | 18.92 | 19.83 | **1.02 t/s** |

(With the default prefill chunk instead of 8192, the 8,000-token prompt ran at
56.95 / 44.44 / 18.07 t/s respectively [R].)

**Ergo, XDA's independent Strix Halo runs** (Ryzen AI Max+ 395, 128 GB, page
cache dropped before each run, reasoning off): three cold runs at **0.96 / 0.95 /
0.95 t/s**; SSD fio at DwarfStar's 18.75 MiB read size: 7.23 GB/s random,
7.20 GB/s sequential (≈92% of the Gen4 x4 link; the Gen5 drive is rated
14.5 GB/s but the slot caps it); during generation SSD averaged ~2.8 GB/s,
peaked 6.58 GB/s, GPU ~67% busy; a long code-review prompt prefilled at
13.5–14 t/s and then generated at **0.70 t/s** [X]. Cache sweep and bytes/token:
see the table in §1 [X]. XDA also reports antirez's comparison that the DGX
Spark prefills long prompts ~2.5× faster than Strix Halo but generates only
~1.6× faster [X], and Amazon's Bedrock figure of >400 t/s for the same model as
context [X].

**Other models' streaming datapoints** (context for the cache design, via [K]'s
survey of repo issues): a community CUDA LRU port on a DGX Spark with a 100 GB
budget reported an **81% hit rate** and 1.03 → 2.96 t/s [K]; an M1 Ultra 64 GB
Mac streaming the 81 GB Flash Q2 with a 32 GB cache decoded at ~5 t/s [K]. The
repo's own M5 Max streaming measurements (GLM 5.3 Flash Q4, 86.2 GiB expert
cache) note explicitly that "cache reuse depends on the prompt" [S].

---

## Transferable designs

Each technique, and whether it depends on (a) lossy quantisation or (b) more
than ~16 GB of RAM. "Transferable" means the *mechanism* fits a lossless engine
under a ~16 GB ceiling, not that its XDA-scale results would reproduce.

| Technique | Depends on lossy quant? | Needs >16 GB? | Notes |
| --- | --- | --- | --- |
| **One global expert pool keyed (layer, expert)**, no per-layer partitions [S][K] | No | No | Pure policy. Their stated reason — per-layer caps tie cache size to depth, not bytes — applies at any scale. |
| **Selection-hotness eviction with decay** (count selections incl. misses; recency tiebreak) instead of LRU/LFU-on-hits [K][A] | No | No | Designed for exactly the regime where a chosen expert may be evicted before a second hit. CUDA path's plain LRU is the fallback variant [A]. |
| **Popularity preload from a baked-in ranking** (calibration/profile-derived hotlist in the weights file) [R][K] | No | No | Our heat ranking could play this role. Caveat from [X]: preload alone didn't pay in short cold runs; it pays when the process stays alive (server mode). |
| **Long-lived server process so the cache stays warm across requests** [X][V] | No | No | The single change XDA names as the fix for cold-cache economics. |
| **Prefill never evicts the decode working set** (prefill may fill free slots only) [K] | No | No | Cheap, purely a cache-admission rule. |
| **Overflow spill:** serve a layer's excess experts straight from the mapped file instead of inserting them and thrashing the cache [K] | No | No | Admission control: not every miss deserves a slot. |
| **Overlap miss-staging with the shared expert** (async service thread; shared expert doesn't depend on routing) [K] | No | No | Scheduling only; also the resident/missing split — submit hits to the GPU immediately, join misses before the down/sum pass [K][R]. |
| **Start evaluating experts as their reads finish** (completion-order evaluation, CUDA/ROCm) [R] | No | No | Scheduling only. |
| **Next-layer router lookahead + readahead** (≤4 predicted experts; self-disabling when warm) [S] | No | No | Documented only for V4.1/Metal. Tension to note honestly: our own next-layer prefetch test measured recall no better than the static hot set — ds4 gates the feature on measured per-token storage traffic and turns it off when the file is warm, which is a more conservative shape than an always-on predictor. |
| **Prefill read shaping:** file-order reads with adjacent-read coalescing (CUDA) [S]; double-buffered whole-layer streaming on Metal [R] | No | No | Read-order policy only. |
| **Page-cache discipline:** mlock only the slab cache; `madvise(DONTNEED)` on eviction; `F_RDADVISE` before need [K] | No | No | Linux equivalents exist (`posix_fadvise`). Keeps the explicit cache and the OS cache from double-holding the same experts. |
| **Disk KV prefix cache across restarts** (live prefix → disk prefix → prefill suffix) [V] | No | No | Orthogonal to experts; saves re-prefill, not expert traffic. |
| **64.69 GiB expert cache holding 22% of experts** [X] | **Yes, in effect** | **Yes** | The hit rates in §1 are bought with 64.69 GiB *and* 2-bit pairs. At lossless pair size the same bytes hold ~11% of experts; at a 16 GB ceiling, ~2.7%. The *policy* transfers; the *numbers* do not. |
| **Dense side fully resident at BF16/F32 (~42 GB read/token)** [R][X] | No (it is the *unquantised* part) | **Yes** | Their two-thirds-of-token-time term assumes ~128 GB unified memory. Under a 16 GB ceiling the dense side must itself be streamed or sharded — the problem their design doesn't have. |
| **2-bit routed experts (IQ2_XXS up / Q2_K down)** [R][H] | **Yes — it is the lossy step** | No | Ruled out: measured perplexity cost 4.563 → 4.753 [R]. Everything in their capacity arithmetic is priced in these bytes. |

**Bottom line for the comparison.** DwarfStar's cache *does* exploit reuse across
tokens — one global, hotness-evicted, preload-seeded pool in a long-lived
process — and XDA's byte counts are the hard evidence: ~2.9 GB read per token
against ~9.45 GB of uncached expert demand at the 64.69 GiB cache size [X].
But the effect is inseparable from scale in their results: hit share fell to
~47% when the cache halved to 32 GiB [X], and their cache is ~4× our entire RAM
ceiling holding experts that are ~half our per-expert bytes. The policies
(global pool, selection-hotness, no-evict-on-prefill, spill-don't-thrash,
shared-expert overlap, warm server process) are all scale-free and
quantisation-free; the headline hit rate is not.
