# Ergo — Alternative Methods to Cut Per-Token Time Further

**Ordered by the King, 2026-12-22 08:18 EST:** "Research alternative methods to get it lower that can be added to what you've already done."
**Scope: RESEARCH ONLY.** No code changed, nothing built, no desktop runs. Every method below is assessed against the engine's measured state and its standing laws.

## The measured ground every number stands on

- Best rate: **median 47.8 s/token** (baseline was ~99.8 s/token). Effective blended fetch ≈ 59.6 GB ÷ 47.8 s ≈ **1.25 GB/s** — the token time is fetch-dominated.
- Per-token traffic ≈ **59.6 GB cold**: dense set **40.5 GB** (backbone 19.3 + shared expert 16.9 + output head 4.3) read **every** token; routed experts ≈ **17 GB/token** at the current 4 GiB cache (hit rate only 6–8.7%).
- Drives: two Crucial P3 Plus (DRAM-less, QLC, Phison E21T, PCIe Gen4 x4), rated **5,000 MB/s sequential read** for both the 1 TB and 2 TB models ([Tom's Hardware, P3 Plus review — specifications table](https://www.tomshardware.com/reviews/crucial-p3-plus-ssd-review-capacity-on-the-cheap)). Measured here: buffered positioned read **0.39 GB/s** per stream; **O_DIRECT 1.73 GB/s** (1 TB, vault) / **2.59 GB/s** (2 TB, project). One direct stream saturates our current pattern — i.e. we run at **35–52% of the drives' rated sequential speed**.
- Laws: ~16 GB RAM ceiling; CPU-only (GPU portion is an optional later phase); **lossless only** — Gate 3 exactness (France top-1 9997 @ 41.4277) is the invariant.
- Already done/measured and NOT re-proposed: blocked expert reads, heat-aware cache, naive prefetch (a loss), two-shelf parallel loads, chunked prefill at 32, n-gram speculation at long drafts, tier staging.

**How to read the gains:** each is a standalone estimate against the 47.8 s baseline. They are **not** additive — most attack the same fetch seconds, so stacking yields less than the sum (the stacking notes say which combine cleanly).

---

## Rank 1 — io_uring deep-queue fetch (registered buffers, fixed files, IOPOLL/SQPOLL)

**What it is.** Replace the current pread-style O_DIRECT path with an io_uring ring that keeps many large reads in flight per drive, with registered buffers and fixed files, optionally IOPOLL. Our reads are large (experts ≈35 MB, dense blocks MB-scale) and the drives are 4-channel DRAM-less QLC — a class of controller that needs queue depth to reach rated speed. The rated speed is 5,000 MB/s per drive ([Tom's Hardware](https://www.tomshardware.com/reviews/crucial-p3-plus-ssd-review-capacity-on-the-cheap)); we measure 1.73/2.59 GB/s. That gap is the largest single pool of unclaimed time in the system.

**Published evidence.** On real NVMe with O_DIRECT, io_uring throughput scales steeply with queue depth where a single synchronous pread thread stalls: 109 MiB/s (sync pread) → 3,832 MiB/s at QD128 in 4K random reads, a 35× spread driven almost entirely by depth ([io_uring deep-dive benchmark](https://nazquadri.com/blog/the-layer-below/io-uring/)). A Springer study of the I/O stack on Gen4/Gen5 NVMe arrays found O_DIRECT alone raised read throughput from 0.81M to 6.07M IOPS over buffered pread, with io_uring adding further headroom and polling/passthrough cutting per-I/O cost from ~87k to ~10k cycles ([Managing Very Large Datasets on Directly Attached NVMe Arrays](https://www.springerprofessional.de/managing-very-large-datasets-on-directly-attached-nvme-arrays/50529810)). Independent driver-level benchmarking cautions that default io_uring stops scaling around QD16 and needs SQPOLL to remove that ceiling, after which it matches a userspace driver at ≥128 KB blocks — our blocks are far larger than 128 KB ([FloeDB, "Is Linux disk I/O finally fast enough?"](https://floedb.ai/blog/after-30-years-is-linux-disk-io-finally-fast-enough)).

**Expected gain, our arithmetic.** If deep-queue fetch lifts the vault drive from 1.73 → ~3.5 GB/s and the project drive from 2.59 → ~4.5 GB/s (both still under the 5.0 GB/s rating), total fetch capacity rises from ~4.3 to ~8.0 GB/s and the pure fetch floor for 59.6 GB falls from ~14 s to ~7.5 s. Scaled against the fetch-dominated 47.8 s median, a realistic outcome is **~25–32 s/token**. This is an estimate, not a promise: QLC sustained-read behaviour at depth on these exact drives is the unknown, and it is exactly what a bench would settle.

**Stacks with:** everything — it raises the rate every other method's bytes travel at. **Laws:** touches none (lossless, CPU, RAM-neutral). **Cost: small–medium** (one fetch-backend swap behind the existing direct-I/O switch, plus a bench).

## Rank 2 — Short-draft speculation (draft length 4–6, reusing the chunk forward)

**What it is.** Our speculation test used long drafts, and the 32-position verification chunk touched ~160 of 256 experts per layer — the union killed it. The arithmetic reverses at short drafts. The dense set (40.5 GB, 68% of all traffic) is read **once per verification pass regardless of how many positions it verifies**; only the routed union grows. This is the one method that amortises the dense set, which no fetch optimisation can do.

**Published evidence.** The standard economics: expected tokens per round = (1 − α^(K+1))/(1 − α) at draft cost ratio c; at α = 0.8, K = 4, c = 0.05 that is 3.36 tokens per round for a ~2.8× speedup in the classic model ([Speculative Decoding and Draft Models](https://jatinbansal.com/ai-engineering/speculative-decoding/); same formula and worked table at [Speculative Decoding for Cost](https://aniruddhadate.com/articles/speculative-decoding-for-cost/)). Practical draft lengths sit at 3–7 for autoregressive drafters ([Speculative Decoding and Draft Models](https://jatinbansal.com/ai-engineering/speculative-decoding/)). Speculation with exact verification is provably output-identical to plain decoding ([BrewSLM, Speculative decoding: draft, verify, accept](https://brewslm.com/academy/advanced/speculative-decoding.html)) — it is **lossless by construction**. Our own serve counters already showed the acceptance side is real on this model: 7 drafted, 6 accepted in the measured rounds.

**Expected gain, our arithmetic.** Expert union per layer for n positions ≈ 256 × (1 − (1 − 8/256)^n), assuming near-independent routing (an upper bound; correlated tokens overlap more):
- K = 32 (what we measured): union ≈ 163/layer → routed ≈ 17 × 163/8 ≈ 346 GB + dense 40.5 ≈ **387 GB per pass ÷ ~5 tokens ≈ 77 GB/token — worse than 59.6. This is why it failed.**
- K = 4: union ≈ 38/layer → routed traffic = 17 GB × (38/8) ≈ 80.8 GB per pass; total (40.5 + 80.8) ÷ 3.36 tokens ≈ **36 GB/token**, vs 59.6 today: a ~1.65× traffic cut, worth roughly **47.8 → ~29–33 s/token** at current fetch rates, before Rank 1 stacking.
- The catch is α. At α = 0.6 (open prose, weaker n-gram match), tokens/round fall to 2.31 and traffic/token rises to ~52 GB — nearly no gain. The method pays on code-like and repetitive text (the mainnet-check workload is code) and fades on free prose. Draft source remains n-gram/prompt-lookup — no DSpark weights exist in the checkpoint (verified earlier).

**Stacks with:** Ranks 1 and 3 (its bytes travel at their rates); partially competes with Rank 5 (both spend routed-fetch budget). **Laws:** none — exact verification keeps outputs bit-identical. **Cost: medium** (the chunked forward already exists; the work is small-chunk tuning, draft loop, and acceptance instrumentation — the counters we failed to recover last time).

## Rank 3 — Stripe the DENSE SET across both drives (manual interleave in the pager)

**What it is.** Not md RAID: the pager already knows every byte's address, so interleave the dense set's blocks alternately across the vault and project copies at build/stage time, and read both drives concurrently every token. The dense set is the ideal striping candidate precisely because it is read 100% every token — unlike routed experts, there is no locality to break. (The two-shelf split already built is coarser: whole components per drive. This is fine-grained interleave of the components that are read in full.)

**Published evidence.** Linux md RAID0 over two NVMe drives is the standard route to summed sequential throughput: a worked AI-model example gives a single drive at ~3.5 GB/s, two in RAID0 at ~7 GB/s sequential read, with model-load time halving accordingly ([GIGAGPU, NVMe RAID for AI Models](https://gigagpu.com/nvme-raid-configuration-ai-models/)). The known RAID0 read-collapse defect is specific to Windows firmware RAID drivers (AMD RAIDXpert2 / Intel RST single-threaded read paths); the same source notes Linux md does not share that stack ([Microsoft Tech Community investigation](https://techcommunity.microsoft.com/discussions/windows11/why-nvme-gen-5-raid-0-on-amdintel-collapses-your-read-speeds-and-how-microsoft-c/4573480)). Chunk-size guidance for large sequential files favours ≥128 KB stripes ([LaptopJudge, RAID 0 stripe configuration](https://laptopjudge.com/raid-0-vs-fastest-raid-fix-speed-drops/)) — our blocks are MB-scale, comfortably above that.

**Expected gain, our arithmetic.** Today the dense set is served essentially at the vault's 1.73 GB/s: 40.5 GB ≈ 23.4 s of every token. Striped across both drives at today's measured rates (1.73 + 2.59 = 4.32 GB/s), the same bytes take ≈ **9.4 s — about 14 s/token saved, 47.8 → ~34 s/token standalone**. With Rank 1's rates (~8 GB/s combined), dense fetch falls to ~5 s. Requires a second staged copy of the dense set (~40 GB) on the project drive — the tier already holds 199 GB there, and the project drive has room in the plan's accounting; the vault copy remains the master.

**Stacks with:** Rank 1 (multiplicative on the same bytes), Rank 2 (its verify passes read the striped dense set once). **Laws:** none. **Cost: medium** (pager interleave + a staging pass + freeze-verification of the new layout; no new hardware, no RAID reformat of either drive).

## Rank 4 — RAM-cache re-ranking: pin the output head (and other 100%-hit components)

**What it is.** Spend the cache budget by **hit-certainty per GB**, not by heat. The output head (4.3 GB) is read in full for **every** token — a guaranteed 100% hit rate, unlike routed experts at 6–8.7%. Pinning it in RAM removes 4.3 GB from every token's fetch, forever. The input embedding costs nothing to skip (one 32 KB row per token); the win is specifically the head, plus any backbone slices the budget still affords after it.

**Published evidence.** Offloading systems already treat the non-expert dense components as the resident set by default — the Speculating Experts engine notes it offloads only expert weights "since router and attention parameters are small" and keeps the rest resident ([arXiv:2603.19289](https://arxiv.org/abs/2603.19289)). MoE-Infinity's trace work likewise shows cache value concentrates in a small, skewed resident set rather than spreading evenly ([MoE-Infinity, arXiv:2401.14361](https://ar5iv.labs.arxiv.org/html/2401.14361v3)).

**Expected gain, our arithmetic.** 4.3 GB ÷ 1.73 GB/s ≈ **2.5 s/token saved** at today's vault rate (47.8 → ~45 s); less after Rank 1/3 raise fetch rates (~1 s), but it also frees drive bandwidth for everything else. The trade: 4.3 GB of the ~16 GB ceiling spent here is 4.3 GB not spent on expert cache — but expert cache earns 6–8.7% hits while the head earns 100%, so per GB the head repays roughly an order of magnitude better. If budget remains after the head, the next candidates by the same logic are the first and last backbone layers' dense slices (read every token, zero miss risk).

**Stacks with:** all. **Laws:** lives inside the ~16 GB ceiling — it is a re-ranking of the existing cache budget, not an increase. **Cost: small.**

## Rank 5 — Next-LAYER expert prediction prefetch (quasi-hidden-state), not next-token

**What it is.** Our failed prefetch guessed the **next token's** experts and fetched during idle gaps that don't exist in an I/O-bound loop. The published method predicts the **next layer's** experts from the current layer's own residual stream — while layer *l* is being computed, layer *l+1*'s experts are already in flight. Prediction is used **only as a fetch hint**: the real router still decides execution, so a wrong guess wastes bandwidth, never correctness.

**Published evidence.** The parameter-free quasi-hidden-state predictor reaches ~90% average recall@k for next-layer experts on Qwen3-30B-A3B and cuts time per output token 5–14% in a CPU-offload engine ([Speculating Experts Accelerates Inference for MoE, arXiv:2603.19289](https://arxiv.org/abs/2603.19289)). SpecPrefetch's learned adapter reports the best average expert recall in 9 of 10 settings with the same router-preserving design ([SpecPrefetch](https://geepity.com/2607.24787/)). ProMoE's learned per-layer predictors reach 84.7% average accuracy versus 58.3% for token-based prediction — the published gap between *which-signal* predictors is exactly the gap between our failed attempt and this one — and delivered 1.34× average decode speedup over hand-crafted cache baselines in an offloading framework ([ProMoE, arXiv:2410.22134](https://arxiv.org/abs/2410.22134)).

**Expected gain, our arithmetic.** Routed fetch on the critical path ≈ 17 GB ≈ 8–10 s/token at blended rates. Perfect overlap could hide only the part that fits behind compute of the current layer, and our compute per layer is thin (the loop is I/O-bound) — the realistic hide is the dense-fetch time of the next layer, during which routed bytes can ride concurrently on the *other* drive. At ~90% recall, an honest estimate is **~3–6 s/token**, with mispredicted fetches (~10% of routed bytes, ~1.7 GB) as pure added traffic. This is a smaller, riskier win than Ranks 1–3 and should be measured behind them.

**Stacks with:** Ranks 1, 3, 4; competes for bandwidth with Rank 2. **Laws:** none in the router-preserving form. ⚠️ The *speculative execution* variant in the same papers — executing predicted experts instead of router-chosen ones — **breaks the lossless law and Gate 3 exactness** (the Qwen3 case in that paper degraded GSM8K accuracy 0.950 → 0.576); it is flagged here only to be ruled out. **Cost: medium–large** (predictor is parameter-free arithmetic on existing tensors, but the overlap scheduler is real work).

## Rank 6 — Session-level expert locality (serve/conversation mode only)

**What it is.** Our 6–8.7% hit rate is a *consecutive-token* number. MoE-Infinity's central finding is that reuse is structured **per request**: within one sequence, activation is heavily skewed — for ~100-expert models fewer than 5% of experts are repeatedly activated per request — while merged across requests the pattern flattens ([MoE-Infinity](https://www.alphaxiv.org/abs/2401.14361v3)). A cache policy keyed to the *current session's* activation matrix (keep what this conversation uses, evict by session-predicted reuse) should beat a global heat policy in serve mode, where the King holds long conversations with one engine.

**Published evidence.** MoE-Infinity's sparsity-aware cache, driven by request-level activation traces, reports 3.1–16.7× per-token latency improvements over vLLM/Ollama/DeepSpeed baselines in its host-RAM-resident setting, with 155 ms vs 485 ms TPOT on DeepSeek-V2-Lite ([MoE-Infinity](https://ar5iv.labs.arxiv.org/html/2401.14361v3)). Those multipliers come from a RAM-resident regime and do **not** transfer directly to our disk-streamed one — the transferable part is the locality structure itself.

**Expected gain, our arithmetic.** Ceiling check first: a session working set of even 40 experts/layer × 63 layers × 35.6 MB ≈ 90 GB — it cannot be held. So the win is policy, not capacity: if session-aware eviction lifts the routed hit rate from ~8.7% to ~20%, routed traffic falls by ~2 GB/token ≈ **1–1.7 s/token**, in serve mode only. Worth having, not worth leading with.

**Stacks with:** all; serve-mode only. **Laws:** none (same cache budget). **Cost: small–medium.**

## Rank 7 — Entropy compression of the on-disk weights (zstd / ANS, NOT LZ4)

**What it is.** Store the checkpoint entropy-coded and decode on the fetch path, trading CPU cycles for bytes. The codec choice is decided by the data: MXFP4 payloads are near-uniform nibbles with little repetition.

**Published evidence.** A 12-codec study on LLM weights found byte-LZ codecs (LZ4, Snappy) at ≈1.0× on native weights — "there is no repetition to find" — while entropy coders cluster at zstd 1.28×, rANS 1.27×, bzip2 1.38× ([LLM Weight & KV-Cache Compression — Comprehensive Results](https://versel-distribute.vercel.app/03_ITEM/03_llm_compression/report.html)). The Double Compression study on quantized weights measured LZ4 at a 1.0137 ratio (useless) against ANS 1.49× and Zstd 1.49× on INT8 weights, with entropy methods explicitly "more suitable for LLM weight data" ([When Compression Meets Model Compression, arXiv:2502.15443](https://arxiv.org/html/2502.15443)). The cautionary precedent is direct: Flash-MoE compressed 4-bit experts 209 GB → 175 GB with LZ4 (1.19×) and the full pipeline still **regressed 13%** (3.55 tok/s) because decompression and buffer management ate the I/O savings ([Flash-MoE expert quantization experiments](https://deepwiki.com/gorroai/flash-moe/3.3-expert-quantization-experiments)). Codec speeds leave headroom if the ratio is real: zstd level-1 decompresses ~1,550 MB/s per core and LZ4 ~3,850 MB/s ([.slm format compression research](https://mikekappel.com/reports/runtime/slm-file-compression-research/)) — across 8+ cores, decode can outrun our ~4–8 GB/s fetch, but every decode core is a core not dequantising.

**Expected gain, our arithmetic.** At an optimistic 1.28× on the full stream, traffic falls 59.6 → ~46.6 GB, worth up to ~20% of fetch time (~8–9 s/token at today's rates) **if** decode never becomes the bottleneck and **if** MXFP4 blocks compress like the bf16 weights in the codec study — both unproven; 4-bit packed data may sit closer to the LZ4-on-4-bit result (1.19×) with its demonstrated regression risk. Expected value is positive but the variance is the widest on this list.

**Stacks with:** Ranks 1, 3 (compressed blocks stripe and queue the same way). **Laws:** lossless codecs only — the coding is bit-exact, so Gate 3 is untouched; it does add a full re-stage of the checkpoint. **Cost: medium**, plus a mandatory bench on real Ergo shards before any commitment.

## Rank 8 — OS/fetch-path tuning bundle (scheduler `none`, queue limits, hugepage-backed registered buffers)

**What it is.** The cheap knobs: NVMe scheduler `none` instead of `mq-deadline`, `nr_requests`/queue settings matched to the io_uring depth, and 2 MB hugepages behind registered buffers to cut TLB and page-table overhead on multi-GB staging buffers.

**Published evidence.** Measured scheduler comparisons on NVMe consistently give `none` a single-digit-to-~15% IOPS edge over `mq-deadline` on random workloads, at lower CPU cost: 112,400 vs 104,900 IOPS in a 70/30 4K mix ([Choosing an I/O Scheduler and Read-Ahead for NVMe](https://virtualserversvps.com/blog/nvme-vps-io-scheduler-readahead-tuning/)), and 720k vs 540k IOPS in 4K random reads at QD32 in another comparison ([Debian I/O scheduler choices](https://www.bigiron.cc/guides/debian-io-scheduler-choices-hdd-vs-ssd-vs-nvme)). Those are random-I/O numbers; for our large sequential-pattern reads the scheduler effect should be at the small end — worth a bench, not a belief. (Readahead and madvise/MAP_POPULATE apply to the buffered path we already abandoned; they do not apply to O_DIRECT.)

**Expected gain, our arithmetic.** A few percent of fetch time at best — **~0.5–2 s/token** — for near-zero work, and it de-risks Rank 1's bench by fixing the environment first.

**Stacks with:** all. **Laws:** none. **Cost: small.**

## Rank 9 — GPU resident-rotation for the dense set (optional phase; DMA-BUF path) ⚠️ LAW-FLAGGED

**What it is.** Stream dense weights through the Arc A770's 16 GB VRAM with Vulkan compute, so matmuls run on the GPU while the CPU keeps the routed experts. The dense set is 40.5 GB — it cannot reside in 16 GB VRAM, so this is rotation, not residency: every byte still crosses NVMe → (RAM) → PCIe every token.

**Published evidence.** FlexGen, the reference offloading engine, reached 1 token/s on OPT-175B with a 16 GB GPU only at an effective batch of 144 — its wins come from batching weight reuse across sequences, not from single-stream rotation ([FlexGen, arXiv:2303.06865](https://ar5iv.labs.arxiv.org/html/2303.06865)). Linux 7.4 (released Dec 20, 2026) adds io_uring I/O between block devices and DMA-BUF device memory ([Linux 7.4 — Kernel Newbies](https://kernelnewbies.org/Linux_7.4)), and the fio measurement work on that path reports the honest null: I/O into GPU memory performs like any other registered buffer — **the win is removing the host copy, not raising device throughput** ([Storage IO straight into GPU memory: what the fio patches measure](https://nowucca.com/research/storage-io-straight-into-gpu-memory/)). The path also works on **raw block devices only** today — no filesystem — which our checkpoint layout does not use.

**Expected gain, our arithmetic.** Our bottleneck is bytes, not arithmetic: the drives feed at most ~4.3 GB/s combined today (~8 GB/s after Rank 1), while PCIe x16 offers ~25 GB/s and the CPU's dequant+matmul already keeps the fetch pipeline the binding constraint. Removing CPU compute from the critical path is worth at most the compute share — realistically **~2–5 s/token**, at the highest implementation cost on this list, and it spends the one resource (VRAM path complexity) the project has deliberately deferred.

**Stacks with:** Ranks 1–4 in principle. **Laws:** ⚠️ **Breaks the CPU-only law** — it is the already-declared *optional later phase*, listed here for completeness of the ranking, not as a recommendation to start. The DMA-BUF variant additionally requires a raw-partition checkpoint layout. **Cost: large.**

### Ruled out without a rank
- **Requantising below MXFP4 (INT3/FP4 variants, pruning):** changes model outputs — breaks the lossless law and Gate 3. Not proposed.
- **Speculative *execution* of predicted experts:** same violation (see Rank 5 flag).
- **Bigger expert cache within the same budget by evicting the dense staging:** the traffic accounting runs the other way — dense bytes are 100%-certain, expert bytes 6–8.7% (see Rank 4).

---

## The stack, if the King wants the whole road

Ranks 8 → 1 → 3 → 4 are one coherent fetch programme (environment, queue depth, interleave, cache re-rank): combined, they point at a fetch floor near **7–9 s of pure I/O per token** and a realistic **~15–22 s/token** — roughly a further 2–3× on today's 47.8 s. Rank 2 (short drafts) then divides the dense share of whatever remains on code-like work, the mainnet-check shape included. Ranks 5–7 are second-wave, measured only after the fetch programme lands. Rank 9 stays parked behind its law.

*Research standard: every material claim above carries its source inline; no URL was constructed — all links were returned by search or fetched. Estimates marked as estimates are arithmetic on our measured numbers, not measurements.*
