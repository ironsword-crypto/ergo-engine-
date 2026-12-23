# Wave-2 step 4 — session-cache A/B (2026-12-22 evening, desktop, idle-guarded)

Workload (identical both arms): `ergo-engine forward`, code-review prompt
(44 prompt tokens) + 6 generated tokens, tier + both stripes attached,
8 threads, nice -n 10. Arm B adds `ERGO_SESSION_HEAT=traces/heat-code.txt`
(default ERGO_SESSION_GB = 2.0 GB protected budget).

Pre-fixed bar: adopt only if B is >=3% faster end-to-end AND the
generated tokens are identical.

## Results

- Tokens: IDENTICAL both arms — [623, 519, 1963, 593, 97021, 1661],
  " that the state is mutated before". Correctness holds.
- Generation steps: A mean 51.79 s/token (44.4–71.2, median ~45.6);
  B mean 54.99 s/token (48.5–78.2, median ~50.3).
- End-to-end wall: A 3,074 s; B 2,991 s → B 2.7% faster overall,
  driven by steadier prefill; on generation steps B was behind.

## Verdict

**Bar not met. Session protection is NOT adopted as a default** —
a 2.7% end-to-end difference sits inside the step noise both arms
showed (outliers of 59–78 s on both sides), and the generation-only
view has B slower. The machinery stays in the tree, off unless
ERGO_SESSION_HEAT is set. Consistent with the rest of wave 2: every
cache-side idea is bounded in single digits; the wall is fetch
bandwidth and the serial layer dependency.
