# Compression bench — interim record (wave-2 step 6, BENCH ONLY)

Corpus: 8 real expert tensors (tier files L1E0, L9E12, L17E24, L25E36,
L33E48, L41E60, L49E72, L57E84), split per the research: packed-nibble
stream 268,435,456 B; scale stream 16,777,216 B (per expert: packed
33,554,432 B, scales 2,097,152 B of 35,651,584 B total).

## Ratios (machine-independent), measured 2026-12-22 on the VM

| coder | packed | scales | combined |
|---|---|---|---|
| rANS order-0 (byte) | 1.104× | 5.112× | 1.157× |
| rANS order-0 (nibble, packed only) | 1.102× | — | 1.154× |
| zstd -3 | 1.121× | 5.952× | 1.177× |
| zstd -19 | 1.127× | 8.794× | 1.188× |

Nibble entropy (order-0): 3.627 bits → bound 1.103×. The rANS coder
sits AT its order-0 bound: the packed stream has no more order-0
entropy to give; zstd's edge comes from LZ matches across positions
(scales especially). All coders clear the research's ≥1.15× combined
ratio bar (rANS marginally, zstd clearly).

## Decode rates

VM numbers are NOT usable (shared 1.5-CPU cell throttles everything:
rANS dec measured 0.05 GB/s there, an artifact of the cell, not the
codec). The adoption rule's second half — decode ≥ 2× the fetch rate
per core (≈3.4–4.0 GB/s on a desktop-class core) — is measured on the
desktop in an idle gap: compbench (rANS) + zstd -d timing, nice'd.
Reference expectation from the wave-2 research: zstd decode
~1.55 GB/s/core — below the bar. The desktop run decides.

Round-trip: rANS byte and nibble both verified byte-exact on the
full corpus (assert in tools/compbench.rs) — lossless as required.

## Decode rates — MEASURED on the desktop (2026-12-22 evening, idle gap, nice -n 10)

Corpus rebuilt from the sealed tier (e/L{layer}E{expert}.bin files, 8 experts, 35,651,584 B each — the VM corpus copy had been deleted in the great sort).

| coder | decode rate | bar (~2x fetch/core) | verdict |
|---|---|---|---|
| rANS byte | 0.25 GB/s | 3.4-4.0 GB/s | ~14x short |
| rANS nibble | 0.13 GB/s | 3.4-4.0 GB/s | ~27x short |
| zstd -3 | 1.60 GB/s | 3.4-4.0 GB/s | ~2.2x short |
| zstd -19 | 1.51 GB/s | 3.4-4.0 GB/s | ~2.3x short |

**Step 6 VERDICT: ratios clear the bar (rANS 1.157x, zstd 1.177x/1.188x) but NO coder clears the decode-rate half of the adoption rule. Compression is NOT adopted. The road closes on measurement, like pinning and prefetch before it.**
