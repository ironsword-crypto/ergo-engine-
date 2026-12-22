# Ergo — Second Research Wave: More Ways to Improve

**Ordered by the King, 2026-12-22 11:23 EST:** "We need more ways to improve ergo."
**Scope: RESEARCH ONLY.** No builds, no code changes. Desktop contact was limited to a
read-only diagnostic attempt (item 1) — see its result there; it failed for transport
reasons, stated plainly, and nothing else touched the desktop.

## The measured ground (from PORT-PLAN.md's fetch-programme record)

- Stacked engine: **~45 s/token median (46.9 s/step)**; Gate 3 exact; suite 31/31.
- Direct I/O is default; the dense set is striped (dense fetch 26.5 → 14.6 s/step);
  the output head is pinned (−1.1 s/step). Ceiling accounting as printed by the
  programme: **head 4.29 GB + expert-cache budget 4.29 GB = 8.59 of 17 GB**.
- io_uring deep-queue: **NULL** (vault direct 1.96 vs uring QD128 1.96 GB/s; project
  3.06 vs 3.12). Short-draft speculation: **NULL** (verification arithmetic refuted).
- Drive saturation in our hands: **vault (Crucial P3 Plus 1 TB) ~2.0 GB/s; project
  (Crucial P3 Plus 2 TB) ~3.1 GB/s** — against 5,000 MB/s ratings for both
  ([Tom's Hardware, P3 Plus review — specifications table](https://www.tomshardware.com/reviews/crucial-p3-plus-ssd-review-capacity-on-the-cheap)).
- **The binding constraint now:** routed experts — **52% of step time, ~19 GB of
  cache-miss traffic per token from the vault drive alone**, expert-cache hit rate
  only **6–8.7%**. Per-token cold routed traffic ≈ 18 GB (8 × 35.65 MB × 63 layers).
- Laws unchanged: never holds the model (~16 GB ceiling class), CPU-only, lossless
  only, Gate 3 exactness. Baseline for every price below: **46.9 s/step**.

---

## 1. The drive-speed mystery — why 5 GB/s drives saturate at 2.0 / 3.1

### The diagnostic result, stated plainly

The read-only diagnostic **could not be run in this pass**: the SSH route to the
desktop (the proven Tailscale proxy route) refused every attempt — three tries,
each ending "proxy closed the connection" before a shell was reached. No command
ran on the desktop; nothing was loaded or disturbed. The exact commands from the
order (`lspci -s <each NVMe> -vv` for LnkSta, `nvme list`, slot identification)
remain the first thing to run when the route returns, and §1.4 below says exactly
what each possible answer would mean. What follows is what the published lane
table plus our own measured numbers already establish, and what they cannot.

### 1.1 The motherboard's lane table (MSI's published specification)

The MEG X670E ACE's storage topology, from MSI's specification as published by
retailers ([Newegg.ca listing carrying MSI's full spec table](https://www.newegg.ca/msi-meg-x670e-ace-e-atx-amd-motherboard-amd-x670e-am5/p/N82E16813144549R);
corroborated by [vgnw.net's spec summary](https://vgnw.net/hardware/motherboards/msi-meg-x670e-ace/)):

- **M2_1 is the only CPU-attached M.2 slot** — PCIe 5.0 x4 from the CPU.
- **M2_2, M2_3, M2_4 are all chipset-attached** — PCIe 4.0 x4 from the X670 chipset.
- PCIe slots: PCI_E1 Gen5 x16 (CPU), PCI_E2 Gen5 x8 (CPU), PCI_E3 Gen5 x4 (CPU);
  supported configurations x16/x0/x4 or x8/x8/x4.

Three consequences:

1. **The Arc A770 is not stealing drive lanes.** With the GPU in PCI_E1 at x16 and
   PCI_E2 empty, no M.2 slot loses anything to the graphics card on this board.
   The x8/x8 split only appears if a second card populates PCI_E2.
2. **Three of the four M.2 slots share one road to the CPU.** Everything behind
   the X670 chipset — up to three NVMe drives, SATA, USB, the 10G LAN — crosses
   the chipset's single PCIe 4.0 x4 uplink (~7.9 GB/s raw, ~7 in practice). If
   both Ergo drives sit in chipset slots, their *combined* ceiling is that
   uplink, and every other chipset tenant takes a share of it.
3. **Only M2_1 can ever host a Gen5 drive at Gen5 speed** (see item 5).

### 1.2 What the drives themselves explain

Both drives are Phison E21T (DRAM-less, four-channel, HMB) over Micron 176-layer
QLC ([ssdrive.net P3 Plus 1 TB review](https://ssdrive.net/crucial-p3-plus-1-tb)).
Two published behaviours bear directly on our numbers:

- **Capacity scaling on this platform is steep.** The same controller with fewer
  NAND dies populated is a slower drive — the 500 GB model's write rating is
  1,900 MB/s against the 2 TB's 4,100–4,200, explicitly because of die count
  ([ssdrive.net P3 Plus 500 GB review](https://ssdrive.net/crucial-p3-plus-500-gb)).
  Our two drives reproduce the shape on the read side: the 1 TB saturates at
  ~2.0 GB/s where the 2 TB reaches ~3.1. Part of the vault drive's number is
  simply the 1 TB P3 Plus being the weaker unit of its family.
- **The rated 5,000 MB/s is a fresh-drive, empty-bench, pure-sequential figure.**
  Our pattern is sequential *within* a 35 MB expert but scattered *across* a
  626 GB checkpoint — the pattern where a DRAM-less controller serving its
  translation table through a 64 MB host-memory buffer is at its weakest
  relative to DRAM-equipped drives, and every one of our benches ran in-situ on
  a working desktop (the fetch programme's own record notes a generation median
  of 56.2 s under load ~9 against the 47.8 s quiet reference — contention on
  this machine is worth real GB/s).

### 1.3 Ranked candidate causes (honest: discriminating facts not yet in hand)

1. **In-situ contention** — every bench so far shared the machine with the
   kingdom's nodes, miners and front end. Plausibly the largest single factor;
   the programme's own load-9 vs quiet spread proves the machine's tenants move
   our numbers by ~20% on generation and likely more on raw fetch.
2. **The drives' own sustained ceilings under our pattern** — DRAM-less QLC at
   the 1 TB capacity point, scattered 35 MB reads. The 1 TB/2 TB asymmetry in
   our measurements matches the family's published capacity scaling.
3. **Chipset-uplink sharing** — only if both drives are in chipset slots *and*
   the striped/parallel reads coincide; caps the pair at ~7 GB/s combined, so
   it cannot by itself explain a *single*-drive 2.0 GB/s bench.
4. **A degraded link on one drive** (x2 width or Gen3 speed) — the vault's
   1.96 GB/s sits suspiciously close to a Gen4 x1 / Gen3 x2 envelope. This is
   the one cause that is cheap to fix and expensive to leave undiagnosed, and
   it is exactly what LnkSta settles in one command.
5. **Thermals** — the E21T has no heatsink of its own; sustained multi-GB reads
   in a warm slot throttle. None found in the sources above as a *read*-side
   measurement for this drive; listed for completeness, not as a finding.

### 1.4 What to run when the route returns, and what each answer buys

```
lspci -s <each NVMe controller> -vv   # LnkSta width/speed vs LnkCap
nvme list                             # model/serial per namespace
lspci -tv                             # which root complex each drive hangs from
```
plus one **quiet-machine fetchbench re-run** (load < 1, the King's tenants idle).

- If a drive shows **below Gen4 x4**: move it (M2_1 first choice for the vault —
  CPU-attached, and the drive is Gen4 so it loses nothing by the Gen5 slot).
  Cost: one shutdown. Priced value if the vault then benches at even 4 GB/s:
  expert miss traffic halves its fetch time — **≈ −4 to −5 s/token**, the
  cheapest large win in this report.
- If links are clean but the **quiet bench** jumps to ~4–5 GB/s per drive: the
  mystery was contention; the fix is scheduling discipline (run Ergo's heavy
  passes in genuinely quiet windows), worth a similar amount and also free.
- If links are clean and the quiet bench still caps at ~2.0 / 3.1: the drives
  themselves are the wall under our pattern, and only item 5 moves it.

**Verdict: promising — investigate first.** The facts are one command away; two
of the three outcomes are worth multiple seconds per token at zero cost.

---

## 2. Hot-expert pinning — the only avenue that attacks the 19 GB directly

### 2.1 What the literature says about DeepSeek-family skew

Ergo's router is the DeepSeek recipe (sigmoid top-k with a per-expert balancing
bias), and that bias is a machine for *flattening* routing — so the honest
question is how much skew survives it. The published record:

- **Skew survives balancing.** A trace-analysis survey of MoE serving notes the
  distribution "blows through" the uniform baseline at the head even in
  load-balanced models, and that per-expert histograms at serving time are
  *not published for any frontier model* — skew "must be measured per
  deployment" ([SciXa, Hot Experts and the Cache Hierarchy](https://scixa.com/en/article/moe-expert-cache-hierarchy)).
  The same survey's coverage arithmetic: under a Zipf (1/i) distribution, the
  top-4 of 16 experts cover ~61.6% of routing mass — concentration of that
  order is the shape caches are built on.
- **DeepSeek's own deployment machinery exists because of skew.** EPLB —
  DeepSeek's expert-parallel load balancer — replicates hot experts and
  repacks placement from measured routing statistics, recomputed as
  popularity drifts ([Introduction to LLM Engineering, ch. on MoE at inference](https://jaswin90.github.io/library/AI_Engineering/LLM-Engineering/chapters/ch18.html)).
  Measured DeepSeek-R1 routing statistics published in NVIDIA's EPLB example
  show per-layer imbalance ratios averaging **1.56** — the hottest rank
  carrying ~2.56× the mean load ([TensorRT-LLM EPLB example](https://github.com/NVIDIA/TensorRT-LLM/tree/main/examples/wide_ep/ep_load_balancer#offline-ep-load-balancer)).
- **Modelled DeepSeek-V3 skew:** with lognormal popularity (σ = 0.60), the
  single hottest expert of 256 is picked by **~12% of tokens against 3.1%
  uniform** — roughly 4× uniform for the head expert alone
  ([Inference Engineering, Wide expert parallelism and MoE load balancing](https://ai-inference-engineering-from-scrat.vercel.app/learn/m14/wide-ep-moe-balancing)).
- **Small-model measurements show the extreme is possible:** on IBM Granite's
  32-expert MoE, every layer's hottest expert was selected in 46–100% of
  decode steps, and prefill top-8 share measured ≈ 0.49–0.55
  ([MoE Router Skew and Always-On Experts](http://www.justinchuby.com/onnx-genai-wiki/en/memory/MoE-Router-Skew-and-Always-On-Experts)).
  Ergo's 256-expert layers with a balancing bias will sit far below that —
  the point is the direction, not the number.
- **Per-request skew exceeds global skew.** MoE-Infinity's central finding
  (carried from wave 1): within one request, activation concentrates far more
  than across a mixed corpus ([MoE-Infinity, arXiv:2401.14361](https://ar5iv.labs.arxiv.org/html/2401.14361v3));
  SAEM likewise measures heavy-tailed activation "strongly skewed despite
  load-balancing objectives," with ~89% expert-set overlap between adjacent
  reasoning stages ([SAEM](https://geepity.com/2608.21614/)). For the
  mainnet-check workload — one long, topically-narrow code task — the
  *session* hot set is the one that matters, and it is the more skewed one.

### 2.2 Exactly how we would measure OUR skew (specification)

The engine already counts cache hits/misses per forward; what it does not yet
do is record *which* experts the router chose. The measurement is:

1. Behind an env flag (e.g. `ERGO_ROUTE_TRACE=<path>`), the router writes one
   compact record per MoE layer per token: the 8 chosen expert indices
   (63 layers × 8 × 1 byte ≈ 504 B/token; a 2,000-token trace ≈ 1 MB).
2. Run three representative workloads through the existing serve/CLI path:
   (a) the France prompt + free generation (prose control), (b) a real
   mainnet-check-shaped session (code review prompts over the kingdom's own
   Rust sources), (c) a long Hermes-bridge task.
3. Offline analysis (VM-side, no desktop load): per-layer invocation
   histograms; the coverage function **C(H)** = share of invocations captured
   by the hottest H experts per layer, for H = 1…16; the same computed
   *per session* (sliding 512-token windows) to size the session hot set;
   and the overlap between the prose and code hot sets (drift check).
4. Decision rule, fixed in advance: pinning is built only if the measured
   C(H) at the affordable H (see §2.3) promises ≥ 2 s/token.

Cost: a small instrumentation patch + one desktop trace run per workload
(minutes of generation each at current pace) + VM analysis. No law is
touched: the trace is a fetch hint record, never a routing input.

### 2.3 The price, from our measured numbers

One expert = 35.65 MB. Current ceiling accounting: head 4.29 + cache 4.29 =
8.59 of 17 GB — leaving **~8.4 GB of printed headroom** (to be re-checked
against the full accounting — KV, scratch — before building). Affordable pins:

- **Top-2 per layer:** 126 experts ≈ **4.49 GB** — fits beside the existing
  cache, no ceiling change.
- **Top-4 per layer:** 252 experts ≈ **8.98 GB** — fits only by trimming the
  LRU cache to ~3.7 GB.

Coverage scenarios (share of routed invocations the pinned set absorbs;
miss traffic falls by that share of ~19 GB, ≈17.3 GB after today's 8.7%
cache hits; converted at the vault's ~1.7–2.0 GB/s):

| Scenario (per-layer distribution) | C(2) | C(4) | Saving at top-2 pin | Saving at top-4 pin |
|---|---|---|---|---|
| Uniform (bias fully wins) | 0.8% | 1.6% | ~0.1 s | ~0.3 s |
| Zipf s = 0.7 (damped skew) | ~11% | ~17% | ~1.0 s | ~1.5 s |
| Zipf s = 1.0 (classic heavy tail) | ~24% | ~34% | ~2.1 s | ~3.0 s |
| Session-window skew (code task) | above global in every published trace | | up to ~2× the global figure | |

So the honest range is **−0.1 to −3.5 s/token** (46.9 → ~43.5–46.8), decided
entirely by a measurement we have not yet taken. Even the damped-skew case
pays for the work; the uniform case kills it cheaply at the measurement
stage, before any build. Note the second-order gain the table omits: pinned
experts stop competing for LRU cache slots and tier bandwidth, so the tail's
effective hit rate rises too.

**Verdict: promising — measure first, then build.** This is the only
no-hardware, no-law-change avenue that touches the 19 GB itself.

---

## 3. Cache policy, second look

The remaining ceiling after head-pin is the 4.29 GB LRU cache (~120 experts)
plus whatever of the ~8.4 GB printed headroom pinning (item 2) does not take.
Three policies priced against the measured 6–8.7% hit rate:

**(a) Simply a larger LRU cache (4.29 → 8.6 GB, ~240 experts).** Consecutive
tokens route almost disjoint sets (measured), so LRU's value is in
medium-range reuse. Doubling capacity on a heavy-tailed distribution buys
sublinear hit-rate growth: estimate 8.7% → 12–16%, i.e. miss traffic
−0.6 to −1.3 GB ≈ **−0.3 to −0.7 s/token**. It also *competes* with pinning
for the same gigabytes, and loses: a heat-chosen pinned expert earns its
place on every pass, an LRU slot only probabilistically. **Verdict:
bench-first, and only with whatever RAM pinning leaves over.**

**(b) Session-keyed cache (serve / mainnet-check workloads).** Policy: at
session start, seed the cache from the session's own early routing (or the
previous session's trace on the same corpus); evict by session-predicted
reuse instead of global heat. The published basis is MoE-Infinity's
request-level locality and SAEM's ~89% stage overlap (both cited in §2.1).
For a check workload that re-reads related code for hours, the working set
is a fraction of the pool: if session policy lifts the effective hit rate
to ~25% on those workloads, miss traffic falls ~3 GB ≈ **−1.5 to −1.8
s/token on check/serve workloads, ~0 on one-shot generation**. **Verdict:
promising for the workload genesis actually waits on** — and it stacks with
pinning (pins hold the global head; the session cache holds the topical
set).

**(c) Next-layer expert prediction prefetch.** Wave 1 priced this at
~3–6 s/token from the Speculating Experts result (~90% next-layer recall,
router-preserving) ([arXiv:2603.19289](https://arxiv.org/abs/2603.19289);
ProMoE's learned predictors at 84.7% vs 58.3% for token-based prediction,
[arXiv:2410.22134](https://arxiv.org/abs/2410.22134)). Re-priced against the
post-striping engine: the overlap window is now the *next* layer's dense
fetch (striped, ~0.23 s/layer) plus compute — thinner than wave 1 assumed,
and expert misses already fetch two-shelf in parallel. Realistic hide:
**~2–4 s/token**, at the cost of ~10% wasted fetch bandwidth on
mispredictions. **Verdict: bench-first, behind items 1–3** — its window
shrinks every time the dense path gets faster.

---

## 4. Lossless compression of expert weights — bench-first, expectations damped

Wave 1 established the codec landscape: byte-LZ (LZ4) ≈ 1.0× on weights;
entropy coders cluster at **zstd 1.28× / rANS 1.27×** on the weights studied
([LLM Weight & KV-Cache Compression — Comprehensive Results](https://versel-distribute.vercel.app/03_ITEM/03_llm_compression/report.html));
ANS/Zstd reached 1.49× on INT8 weights in the Double Compression study
([arXiv:2502.15443](https://arxiv.org/html/2502.15443)); and the cautionary
precedent stands — Flash-MoE compressed 4-bit experts 1.19× with LZ4 and
the pipeline still **regressed 13%** on decompression and buffer costs
([Flash-MoE expert quantization experiments](https://deepwiki.com/gorroai/flash-moe/3.3-expert-quantization-experiments)).

Two facts set the honest price for *our* data:

- **Those ratios were not measured on MXFP4.** PORT-PLAN's own entropy note
  (recorded with the King's compression permission) states the expectation
  for our format: MXFP4 payloads are near-random; the packed-nibble stream
  has little entropy left to take. The compressible parts are the per-block
  scales and any structural redundancy between the up/down matrices. A
  realistic planning ratio for the expert tensors is **1.03–1.10×**, with
  1.28× as the optimistic bound, not the expectation.
- **Decompression is not free at our rates.** zstd level-1 decompresses at
  ~1,550 MB/s per core ([.slm format compression research](https://mikekappel.com/reports/runtime/slm-file-compression-research/)).
  Feeding a 2.0 GB/s vault stream at 1.28× means decoding ~2.6 GB/s of
  output — ~1.7 cores spent doing nothing but zstd, on a desktop whose
  cores are shared with the King's tenants and already carry dequant.

Priced both ways, against the 19 GB expert miss traffic:

- At **1.28×**: traffic → 14.8 GB, saving ~4.2 GB ≈ **−2.1 to −2.5 s/token**,
  minus whatever the decode cores take back from dequant throughput.
- At **1.06×** (the damped expectation): saving ~1.1 GB ≈ **−0.5 s/token** —
  inside the contention noise of any single run.

**The bench that settles it (specified, not run):** take 32 real expert
tensors from the checkpoint (mixed layers); split each into its packed-nibble
stream and its scale stream; compress each stream with zstd −3 and −19 and
a byte-wise rANS; report (i) ratio per stream and combined, (ii) single-core
decode GB/s on a desktop-class core, (iii) the ratio a whole expert would
need at the measured decode cost to break even against simply reading raw
bytes at 2.0 GB/s. **Adoption rule, fixed in advance: build only if the
combined ratio ≥ 1.15× and decode sustains ≥ 2× the fetch rate per core.**
**Verdict: bench-first; expected value small.** The bench is an afternoon of
VM-side work on copied shards and needs no desktop run at all.

---

## 5. A third stripe leg, and priced hardware

### 5.1 The cost-free version: re-stripe what we already own

Today the expert store's fast path is: tier (199 GB staged on the project
drive, 66 of 256 experts per layer chosen by **stride**, not heat) in
parallel with the vault. Two free improvements stack:

- **Heat-chosen staging.** The tier's 26% of experts were strided, so they
  hold roughly 26% of routings. Re-staging the same 199 GB by *measured*
  heat (item 2's trace) puts the tier in front of the hottest share instead
  — under the §2.3 scenarios, 34–55% of routings served from the faster
  drive before RAM pinning is even counted.
- **The Sabrent as a third shelf.** The desktop's third NVMe (Sabrent
  500 GB, the /mnt/epic device) is **unmeasured in our hands — none found**
  in any programme record; its rated class depends on the model (the
  original Rocket is Gen3 ~3.4 GB/s class; the Rocket 4 Plus is Gen4
  ~7.1 GB/s class), and only a fetchbench run settles which we own. If it
  benches in the ~1.7–2.5 GB/s in-situ class of its siblings, staging a
  second tranche of hot experts there spreads concurrent staged fetches
  across three devices (project ~3.1 + Sabrent ~2 + vault for misses):
  the staged share's fetch rate roughly doubles for the bytes it serves.

Combined price for the cost-free version: **−2 to −5 s/token**, dominated
by how much of the routing mass the heat-chosen staging captures (the same
measurement as item 2 — one trace serves both). **Verdict: promising,
bench-first on the Sabrent's rate.** Caveat stated plainly: the canonical
checkpoint still lives only on the vault, so the *miss* path's rate does
not change; this avenue raises the staged share and its speed, it does not
speed up a cold expert.

### 5.2 Priced hardware (the King's act — priced, not presumed)

The NAND market is in a price spike (multiple December 2026 Canadian
listings run far above autumn prices); figures below are the listings
found today and will move.

**(a) Gen5 drive in M2_1 — Crucial T705 2 TB** (14,500 MB/s rated, TLC,
DRAM): **CAD ~$590–$750** ([Newegg.ca Gen5 listings](https://www.newegg.ca/p/pl?N=100011700&d=gen5&isdeptsrh=1);
[Best Buy Canada](https://www.bestbuy.ca/en-ca/shop/pcie-gen-5-ssds) lists the
heatsink model at $701.68). Samsung 9100 PRO 2 TB (14,700 MB/s) is the
alternative at **CAD ~$883–$925** (same sources). M2_1 is the board's only
Gen5 x4 slot and it is CPU-attached — no chipset uplink in the path.
Derating by the same factor our pattern achieves on rated speed
(35–52% on the P3 Plus; a DRAM TLC drive should hold the top of that range
and better — labelled an assumption, not a measurement): **~6–7 GB/s
effective**. Move the whole 626 GB checkpoint onto it and the arithmetic
is: expert miss traffic 19 GB → ~2.7–3.2 s of fetch (from ~9.5–11);
dense set served from it at the same rate, 40.5 GB → ~6 s (from 14.6
striped). **Step ≈ 46.9 → ~30–32 s/token.** The largest single step
available anywhere in this report — and it also retires the drive-speed
mystery by replacing the drives it is about.

**(b) Large Gen4 drive — WD Black SN850X 4 TB** (7,300 MB/s rated, TLC,
DRAM): **CAD ~$900–$950** ([Newegg.ca](https://www.newegg.ca/amp/western-digital-4tb-black-sn850x-nvme/p/N82E16820250244)).
In a chipset slot it cannot beat the ~7 GB/s uplink, and derated for our
pattern: ~4–5 GB/s effective as a single home for checkpoint + tier +
Glimmer. Expert misses 19 GB → ~4–4.7 s; **step ≈ 46.9 → ~33–36 s/token**.
More money than (a) for less speed; its virtue is capacity — everything
the engine owns on one device, with the two P3 Plus drives freed as pure
stripe legs.

**(c) A second Gen4 drive dedicated as a full expert mirror** — not
priced separately: any Gen4 TLC drive in the $300–450 class doubles the
miss path only if the pager splits misses across both copies, which is
item 5.1's machinery with a faster second leg; expected value sits
between 5.1 and 5.2(b) at the lowest cost of the three. Named so the King
sees the shape; a specific model/price awaits his interest.

---

## 6. The ceiling question — THE KING'S DECISION, priced for his ruling

The ~16 GB ceiling is our own law, written because the desktop is shared.
The machine holds **30 GB**. Current accounting: 8.59 of 17 GB (head +
cache). Raising the engine's ceiling to **~24 GB** frees ~15.4 GB for
pins + cache. What it buys, per gigabyte, depends on what the bytes hold:

- **Expert pins are the best buy per GB.** Expert bytes crawl off the
  vault at ~1.7–2.0 GB/s; dense bytes already travel striped at ~2.5 GB/s
  combined. A pinned expert GB therefore retires roughly **twice** the
  seconds of a pinned backbone GB. (Pinning the attention backbone + head
  wholesale — 23.6 GB — would save ~8.6 s of dense fetch but evict every
  expert gain; it is the wrong allocation and is priced here only to be
  set aside.)
- **At 24 GB:** pin top-4/layer (8.98 GB) + keep the head (4.29) + a
  ~6 GB cache ≈ 19.3 GB, inside the raised ceiling with working room.
  Against §2.3's scenarios: **−1.5 s (damped skew) to −3.5 s (Zipf-1)**,
  plus the larger cache's −0.3 to −0.7 — call it **46.9 → ~42–44 s/token**
  stacked on item 2, with the session-skew case for check workloads
  running better.
- **The cost is not money; it is the King's desktop.** 24 GB to the engine
  leaves ~6 GB for the OS, the kingdom's nodes and miners, the front end
  and Plex — the very tenants whose contention already taxes every bench
  in this record. That trade is the King's to rule, and this report takes
  no side in it.

**Verdict: priced and flagged. Nothing here proceeds without his word.**

---

## 7. Kernel / fetch-path remainder — mostly honest negligibles

- **io_uring IOPOLL / SQPOLL.** Our own QD128 uring bench *tied* direct
  reads on both drives (1.96 vs 1.96; 3.06 vs 3.12) — the submission path
  is measurably not the bottleneck, so polling modes that shave
  submission cost have nothing to shave. Published io_uring analysis
  agrees on where the remaining cost sits: default io_uring stops
  scaling around QD16 without SQPOLL, but at ≥128 KB blocks a tuned ring
  merely *matches* a userspace driver — our blocks are 35 MB and the
  device saturates first ([FloeDB, "Is Linux disk I/O finally fast enough?"](https://floedb.ai/blog/after-30-years-is-linux-disk-io-finally-fast-enough)).
  SQPOLL additionally burns a core spinning — on a shared desktop that is
  a cost wearing a gain's clothing. **Verdict: negligible. Do not build.**
- **PCIe atomics.** Atomics serve device-memory coherence semantics (GPU
  workloads); nothing in the NVMe block-read path consumes them.
  **Verdict: negligible — none found in any source as an NVMe read lever.**
- **CPU governor (schedutil → performance).** Our loop is I/O-bound with
  dequant bursts; a governor that holds clocks high could return a few
  percent of the *compute* share only. Expected **≤ 0.5 s/token**, and it
  is a five-minute bench when desktop runs are allowed. **Verdict:
  negligible-to-small; bench opportunistically, expect little.**
- **CCD locality.** On Ryzen 7000 the PCIe lanes and memory controllers
  live in the shared I/O die; both CCDs reach the drives through the same
  path, so there is no "CCD local to the drives" to pin to in the NUMA
  sense. Thread-pinning to one CCD can tidy dequant scratch locality, but
  no published measurement was found pricing it for NVMe-streamed
  inference, and our contention variance would swallow it. **Verdict:
  negligible — none found.**

Linux 7.4's io_uring DMA-BUF path was assessed in wave 1 and stays where
wave 1 left it: it removes a host copy on a GPU road the CPU law parks.

---

## The ranked programme

**Build first (no law change, no purchase):**

1. **Resolve the drive mystery** (item 1.4): lspci + a quiet-machine
   fetchbench. Cost: one desktop sitting. Value: **0 to −5 s/token** —
   a slot move or a scheduling rule, either free. Everything else in this
   list is priced against drive rates this step may revise.
2. **Measure our routing skew, then pin hot experts** (item 2): the trace
   is one small patch and three short runs; pinning top-2/layer fits the
   existing ceiling accounting. Value: **−1 to −3.5 s/token** by the
   measured coverage, decided by the trace before any build commitment.
3. **Heat-chosen re-staging + the Sabrent third shelf** (item 5.1): same
   trace, one re-stage, one Sabrent bench. Value: **−2 to −5 s/token**.
4. **Session-keyed cache for serve/check** (item 3b): value **−1.5 to
   −1.8 s/token on the workloads genesis waits on**, ~0 elsewhere.
5. **Next-layer prediction prefetch** (item 3c): **−2 to −4 s/token**,
   bench-first, behind 2–4 because its window narrows as they land.
6. **Compression bench** (item 4): offline, VM-side, decision rule fixed
   in advance. Expected **~−0.5 s/token**; build only past the stated
   thresholds.

Realistic stacked outcome of 1–6, no new hardware, no law change:
**~45 → ~38–41 s/token**, with the check workload at the good end.

**Awaiting the King's ruling:**

- **Ceiling → ~24 GB** (item 6): a further **−3 to −5 s/token** stacked
  on step 2, paid for in desktop headroom, not money.
- **Gen5 drive in M2_1** (item 5.2a): **CAD ~$590–$925**; standalone
  **~30–32 s/token**, and it compounds with everything above (with
  pinning and the ceiling both, the arithmetic points at **~26–30
  s/token**).

**The honest floor, once more:** even the full stack leaves 1 tok/s out
of reach on this machine — the routed-expert bytes must cross *some*
storage at *some* rate, and at ~19 GB/token of miss traffic the wall
moves but does not fall. What this wave buys is the difference between
~45 and the high-20s: the difference, for the mainnet check, between a
pass that takes a night and one that takes an evening.

*Research standard: every material claim carries its source inline;
no URL was constructed — all links were returned by search or fetched.
The desktop diagnostic failure is reported as it happened; figures
marked as scenarios or assumptions are arithmetic on our measured
numbers, not measurements.*
