# ergo-engine

**Run Amazon Ergo on the machine you already own.**

[Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo) is a 1.1-trillion-parameter
open-weights model for coding and agentic work — and on paper it needs a
server room: the smallest checkpoint is 626 GB, and existing runners want
hundreds of gigabytes of RAM. The alternative is renting it back by the
token.

`ergo-engine` is a third road: a from-scratch inference engine in Rust that
runs Ergo by **placement, not fitting**. The dense backbone stays resident;
the 16,128 routed experts live on your NVMe drive and stream in on demand
behind a learning cache. The engine runs under a **hard memory ceiling**
(designed for 16 GB) and refuses, rather than thrashes, past its cap.

No cloud bill. No rented tokens. Your hardware, your model.

## Status

**Building in the open — honest labels.** Milestones M1 and M2 are
complete and proven; **Gate 3 passed on 2026-12-21** — the full
64-layer forward runs on the real checkpoint and Ergo speaks — and
serve mode (M5) is live. The speed road has been walked and measured
since: direct I/O by default, the dense set striped across two NVMe
drives, the output head pinned in RAM, and a routing-heat cache bring
the CPU engine to **50.3 seconds per token** on the development
desktop, measured on a quiet machine. An optional **Vulkan GPU lane**
(bit-exact against the CPU path — an inexact kernel does not ship)
brings that to **48.0 seconds per token** on the same quiet machine
(an earlier ~21% in-situ figure was a contention artifact and is
corrected here). This remains a correctness-first build:
every gain above was measured on the real checkpoint, not promised.

The best-known alternative design — antirez's DwarfStar, which runs
Ergo at ~0.95 tokens/second on a 128 GB machine using a lossy 2-bit
quantisation and a 64 GiB RAM expert cache — has been chased down
and evaluated against this engine's own routing traces
([research-dwarfstar-2026-12-22.md](research-dwarfstar-2026-12-22.md)).
Its cache design does not transfer at this engine's memory ceiling:
replayed three ways (LRU, an online frequency policy, and a
clairvoyant frequency cache), a RAM cache buys at most ~15% here —
because in this design **the NVMe tier is the cache**: all 16,128
experts live on the drive, and the war is fetch bandwidth and the
serial layer dependency, not residency. The 2-bit quantisation
itself is lossy (perplexity 4.563 → 4.753 by its author's own
numbers) and is rejected by this project's lossless-only law.

- [x] Project scaffold and full port plan ([PORT-PLAN.md](PORT-PLAN.md))
- [x] Configuration reader, proven against Ergo's published `config.json`
      (every value asserted in tests)
- [x] MXFP4 dequantization kernel, proven against hand-computed values,
      and a streaming tensor pager under a hard byte budget
- [x] Ergo's real tokenizer loaded through the engine and round-tripped
      (vocab exactly 262,144)
- [x] One-layer proofs — **Gate 2 passed**: a full MoE layer and a full
      attention layer (sliding and full, plus the residual gate)
      reproduced against the reference semantics to < 1e-9
- [x] The weights themselves: all 65 shards (626 GB) downloaded and
      verified byte-for-byte against the published index total
- [x] Full 64-layer forward pass through the streaming path —
      **Gate 3 passed 2026-12-21**: after the move from spinning disk
      to NVMe exposed a real bug (the checkpoint stores the shared
      expert's matrices transposed; the fix reads them in their
      stored layout), the forward on "The capital of France is"
      puts token 9997 "▁Paris" top-1 (logit 41.4277, matching the
      independent reference probe) and generates " Paris."
- [x] Tuned learning cache, NVMe hot tier, and the memory ceiling
      proven under load (M4) — direct I/O, two-drive striping of the
      dense set, pinned output head, routing-heat traces; speculative
      decoding, hot-expert RAM pinning, next-layer prefetch, and
      lossless compression (ratios up to 1.19×, but decode rates of
      0.25–1.6 GB/s against a ~3.4–4.0 GB/s adoption bar) were each
      built to their gates and rejected on measurement
      (see PORT-PLAN.md)
- [x] Optional Vulkan GPU lane — head, shared experts, and
      heat-chosen routed experts resident in VRAM, bit-exact against
      the CPU path end to end; the CPU path stays complete without it
- [x] OpenAI-compatible serve mode (M5) — live on 127.0.0.1:19350
      with SSE streaming; a dedicated Hermes profile drives it
      through a documented bridge seam (Hermes' native agent loop
      ingests ~10,500 prompt tokens per turn — impractical at the
      current ~50 s/token, so tasks go in as one lean message).

Progress is reported milestone by milestone as each proof gate passes.
Nothing here is called done until it is verified against the reference
implementation's own numbers.

## The design in one paragraph

Ergo activates ~55B of its 1.1T parameters per token: 8 of 256 experts per
MoE layer, chosen per token. That sparsity is the opportunity — at any
moment, almost all of the model is *not needed*, so almost all of it can
live on disk. `ergo-engine` streams the weights by positioned reads —
nothing larger than a row-block is ever held — flows the backbone
through layer by layer, and pages routed experts through a bounded
cache warmed by measured routing heat. The KV cache is bounded by the architecture
itself: 48 of 64 layers attend over a 512-token window only.

The architecture of this approach follows the design of
[Colibri](https://github.com/JustVugg/colibri) (Apache-2.0), re-implemented
in Rust. Verification is against
[llama.cpp](https://github.com/ggml-org/llama.cpp)'s native Ergo support,
layer by layer, logits matched — speed is negotiable, correctness is not.

## Hardware

The engine is built for the machine you already own — any modern CPU
and 16 GB of RAM runs it. **Storage is where speed lives.** Ergo's
experts stream from disk on every token, so the drive holding the
checkpoint is the engine's binding constraint, and we recommend
placing the checkpoint on a **PCIe Gen5 NVMe SSD (x4)** — the fastest
consumer storage class available — to give the fetch path the most
bandwidth it can get. Gen4 NVMe works (the development machine runs
Gen4: its drives sustain roughly 2–3 GB/s under this workload, and
every figure quoted above was measured on them); Gen5's roughly
doubled bandwidth attacks the fetch wall directly. An optional Vulkan
GPU with ~12 GB of VRAM (the lane was built on an Intel Arc A770)
accelerates further, bit-exactly — but it is an accelerator, never a
requirement.

## The weights

Ergo's weights are Amazon's, published on
[Hugging Face](https://huggingface.co/Amazon-FMR/Ergo) for free commercial
use under Amazon's terms. This repository contains no weights — only the
engine. You will need roughly 630 GB of storage for the MXFP4
checkpoint when the engine is ready to run it.

## Build

```sh
cargo build --release
cargo test
```

## License

Apache-2.0. See [LICENSE](LICENSE).

---

*An IronSword Industries project — built in the open, for anyone who
would rather own their tools than rent them.*
