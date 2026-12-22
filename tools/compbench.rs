//! Compression bench (wave-2 step 6 — BENCH ONLY, nothing built on
//! it whatever it says). Measures, on REAL expert tensors, whether
//! lossless entropy coding of the expert byte streams could ever
//! pay its way onto the fetch path.
//!
//! Corpus: tier-format expert files (up packed | up scales | down
//! packed | down scales). The streams are split as the research
//! specifies — packed nibbles apart from scales — because they
//! have different statistics and one coder over the joined bytes
//! would hide that.
//!
//! Coders benched in-process:
//!   * rANS, order-0, byte alphabet, 4 interleaved states,
//!     round-trip verified (the assert IS the losslessness proof).
//!   * rANS, order-0, NIBBLE alphabet over the packed stream —
//!     MXFP4 codes are bell-distributed, so the nibble stream is
//!     where any entropy lives.
//! zstd is benched by the driver through the zstd CLI (reference
//! libzstd): this tool emits the split stream files; the CLI runs
//! are recorded beside this tool's output.
//!
//! The adoption rule (fixed by the research in advance): build
//! only if the combined ratio >= 1.15x AND decode sustains >= 2x
//! the fetch rate per core. This tool reports; it does not adopt.
//!
//! usage: compbench <corpus_dir> <scratch_dir>

use std::io::Write;
use std::time::Instant;

const UP: usize = 16_777_216;
const UP_SCALE: usize = 1_048_576;
const DOWN: usize = 16_777_216;
const DOWN_SCALE: usize = 1_048_576;

// ---------- order-0 rANS ----------
// Layout per sub-stream: renorm bytes in emission order, then the
// final state as 4 LE bytes. The decoder recovers the state from
// the tail and consumes renorm bytes backwards — the exact stack
// inverse of the encoder (renorm emits low byte first; decode
// shifts bytes back in reverse order of emission).
const RANS_BITS: u32 = 12;
const RANS_SCALE: u32 = 1 << RANS_BITS;
const RANS_LOWER: u32 = 1 << 23;

#[derive(Clone)]
struct FreqTable {
    freq: [u16; 256],
    cum: [u16; 257],
    slot_sym: Vec<u8>,
}

fn build_freq(data: &[u8]) -> FreqTable {
    let mut counts = [0u64; 256];
    for &b in data {
        counts[b as usize] += 1;
    }
    let total = data.len() as u64;
    let mut freq = [0u16; 256];
    let mut assigned: u32 = 0;
    for s in 0..256 {
        if counts[s] > 0 {
            let f = ((counts[s] * RANS_SCALE as u64) / total).max(1) as u16;
            freq[s] = f;
            assigned += f as u32;
        }
    }
    // Absorb rounding drift into the most frequent symbol.
    let drift = RANS_SCALE as i32 - assigned as i32;
    if drift != 0 {
        let mut best = 0usize;
        for s in 1..256 {
            if freq[s] > freq[best] {
                best = s;
            }
        }
        freq[best] = (freq[best] as i32 + drift) as u16;
    }
    let mut cum = [0u16; 257];
    for s in 0..256 {
        cum[s + 1] = cum[s] + freq[s];
    }
    assert_eq!(cum[256] as u32, RANS_SCALE, "freq table must sum to scale");
    let mut slot_sym = vec![0u8; RANS_SCALE as usize];
    for s in 0..256 {
        for slot in cum[s]..cum[s + 1] {
            slot_sym[slot as usize] = s as u8;
        }
    }
    FreqTable { freq, cum, slot_sym }
}

fn encode_sub(seg: &[u8], ft: &FreqTable) -> Vec<u8> {
    let mut state: u32 = RANS_LOWER;
    let mut out: Vec<u8> = Vec::with_capacity(seg.len() / 2);
    for &sym in seg.iter().rev() {
        let f = ft.freq[sym as usize] as u32;
        let max_state = ((RANS_LOWER >> RANS_BITS) << 8) * f;
        while state >= max_state {
            out.push((state & 0xFF) as u8);
            state >>= 8;
        }
        state = ((state / f) << RANS_BITS) + (state % f) + ft.cum[sym as usize] as u32;
    }
    out.extend_from_slice(&state.to_le_bytes());
    out
}

fn decode_sub(sub: &[u8], ft: &FreqTable, out: &mut [u8]) {
    let n = sub.len();
    let mut state = u32::from_le_bytes(sub[n - 4..n].try_into().unwrap());
    let mut ptr = n - 4; // renorm bytes are consumed from here downward
    for slot_out in out.iter_mut() {
        let slot = state & (RANS_SCALE - 1);
        let sym = ft.slot_sym[slot as usize];
        *slot_out = sym;
        let f = ft.freq[sym as usize] as u32;
        state = f * (state >> RANS_BITS) + (slot - ft.cum[sym as usize] as u32);
        while state < RANS_LOWER {
            ptr -= 1;
            state = (state << 8) | sub[ptr] as u32;
        }
    }
    debug_assert_eq!(ptr, 0, "decoder must consume exactly the renorm bytes");
}

fn rans_encode(data: &[u8], ft: &FreqTable) -> Vec<u8> {
    let chunk = data.len().div_ceil(4);
    let mut blob = Vec::new();
    let mut subs = Vec::new();
    for c in 0..4 {
        let lo = c * chunk;
        let hi = ((c + 1) * chunk).min(data.len());
        subs.push(if lo < hi { encode_sub(&data[lo..hi], ft) } else { Vec::new() });
    }
    for s in &subs {
        blob.extend_from_slice(&(s.len() as u32).to_le_bytes());
    }
    for s in &subs {
        blob.extend_from_slice(s);
    }
    blob
}

fn rans_decode(blob: &[u8], ft: &FreqTable, out_len: usize) -> Vec<u8> {
    let chunk = out_len.div_ceil(4);
    let mut result = vec![0u8; out_len];
    let mut off = 0usize;
    let mut lens = [0usize; 4];
    for c in 0..4 {
        lens[c] = u32::from_le_bytes(blob[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
    }
    for c in 0..4 {
        let lo = c * chunk;
        let hi = ((c + 1) * chunk).min(out_len);
        if lo >= hi {
            continue;
        }
        decode_sub(&blob[off..off + lens[c]], ft, &mut result[lo..hi]);
        off += lens[c];
    }
    result
}

fn bench_rans(name: &str, data: &[u8]) {
    let ft = build_freq(data);
    let t = Instant::now();
    let blob = rans_encode(data, &ft);
    let enc_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let back = rans_decode(&blob, &ft, data.len());
    let dec_s = t.elapsed().as_secs_f64();
    assert!(back == data, "rANS round-trip FAILED on {name} — not lossless");
    println!(
        "{name}: rANS-byte ratio {:.3}x ({} -> {} B), enc {:.2} GB/s, dec {:.2} GB/s, round-trip OK",
        data.len() as f64 / blob.len() as f64,
        data.len(),
        blob.len(),
        data.len() as f64 / 1e9 / enc_s,
        data.len() as f64 / 1e9 / dec_s,
    );
}

fn bench_rans_nibbles(name: &str, packed: &[u8]) {
    let mut nib = Vec::with_capacity(packed.len() * 2);
    for &b in packed {
        nib.push(b & 0x0F);
        nib.push(b >> 4);
    }
    let ft = build_freq(&nib);
    let t = Instant::now();
    let blob = rans_encode(&nib, &ft);
    let enc_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let back = rans_decode(&blob, &ft, nib.len());
    let dec_s = t.elapsed().as_secs_f64();
    assert!(back == nib, "rANS nibble round-trip FAILED on {name}");
    println!(
        "{name}: rANS-nibble ratio {:.3}x ({} B packed -> {} B), enc {:.2} GB/s, dec {:.2} GB/s (packed-byte rate), round-trip OK",
        packed.len() as f64 / blob.len() as f64,
        packed.len(),
        blob.len(),
        packed.len() as f64 / 1e9 / enc_s,
        packed.len() as f64 / 1e9 / dec_s,
    );
    let mut entropy = 0f64;
    for s in 0..16 {
        let f = ft.freq[s] as f64 / RANS_SCALE as f64;
        if f > 0.0 {
            entropy -= f * f.log2();
        }
    }
    println!("{name}: nibble entropy {:.3} bits (order-0 bound {:.3}x)", entropy, 4.0 / entropy);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: compbench <corpus_dir> <scratch_dir>");
        std::process::exit(2);
    }
    let (corpus, scratch) = (&args[1], &args[2]);
    std::fs::create_dir_all(scratch).expect("scratch dir");
    let mut names: Vec<_> = std::fs::read_dir(corpus)
        .expect("corpus dir")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().map(|x| x == "bin").unwrap_or(false))
        .collect();
    names.sort();
    assert!(!names.is_empty(), "no .bin experts in corpus");
    let mut packed_all: Vec<u8> = Vec::new();
    let mut scales_all: Vec<u8> = Vec::new();
    for p in &names {
        let bytes = std::fs::read(p).expect("read expert");
        assert_eq!(bytes.len(), UP + UP_SCALE + DOWN + DOWN_SCALE, "expert size");
        packed_all.extend_from_slice(&bytes[..UP]);
        packed_all.extend_from_slice(&bytes[UP + UP_SCALE..UP + UP_SCALE + DOWN]);
        scales_all.extend_from_slice(&bytes[UP..UP + UP_SCALE]);
        scales_all.extend_from_slice(&bytes[UP + UP_SCALE + DOWN..]);
    }
    println!(
        "corpus: {} experts, packed {} B, scales {} B",
        names.len(),
        packed_all.len(),
        scales_all.len()
    );
    let mut f = std::fs::File::create(format!("{scratch}/packed.stream")).unwrap();
    f.write_all(&packed_all).unwrap();
    let mut f = std::fs::File::create(format!("{scratch}/scales.stream")).unwrap();
    f.write_all(&scales_all).unwrap();
    println!("streams written to {scratch}/packed.stream and scales.stream");

    bench_rans("packed", &packed_all);
    bench_rans("scales", &scales_all);
    bench_rans_nibbles("packed", &packed_all);
}
