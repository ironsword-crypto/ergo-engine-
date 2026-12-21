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
complete and proven; the full forward (M3) is assembled and running on
the real checkpoint.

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
- [ ] Full 64-layer forward pass through the streaming path —
      **assembled, and running its first pass on the real checkpoint
      now**; the Gate 3 verdict (logits against an independent
      reference, plus coherent greedy continuation) lands with that run
- [ ] Tuned learning cache, NVMe hot tier, and the memory ceiling
      proven under load (M4)
- [ ] OpenAI-compatible serve mode (M5)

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
cache warmed by measured routing heat and one-layer-ahead prefetch. The KV cache is bounded by the architecture
itself: 48 of 64 layers attend over a 512-token window only.

The architecture of this approach follows the design of
[Colibri](https://github.com/JustVugg/colibri) (Apache-2.0), re-implemented
in Rust. Verification is against
[llama.cpp](https://github.com/ggml-org/llama.cpp)'s native Ergo support,
layer by layer, logits matched — speed is negotiable, correctness is not.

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
