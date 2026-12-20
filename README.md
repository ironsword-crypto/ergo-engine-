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

**Early development — honest labels.** The engine does not generate text
yet. What stands today:

- [x] Project scaffold and full port plan ([PORT-PLAN.md](PORT-PLAN.md))
- [x] Configuration reader, proven against Ergo's published `config.json`
      (every value asserted in tests)
- [ ] MXFP4 weight reader and streaming expert cache
- [ ] One-layer proof against the reference implementation
- [ ] Full 64-layer forward pass through the streaming path
- [ ] OpenAI-compatible serve mode

Progress is reported milestone by milestone as each proof gate passes.
Nothing here is called done until it is verified against the reference
implementation's own numbers.

## The design in one paragraph

Ergo activates ~55B of its 1.1T parameters per token: 8 of 256 experts per
MoE layer, chosen per token. That sparsity is the opportunity — at any
moment, almost all of the model is *not needed*, so almost all of it can
live on disk. `ergo-engine` memory-maps the weights, pins the dense
backbone (attention, embeddings, shared experts), and pages routed experts
through a bounded LRU cache warmed by measured routing heat and
one-layer-ahead prefetch. The KV cache is bounded by the architecture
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
engine. You will need roughly 630 GB of NVMe space for the MXFP4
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
