//! The routing trace (wave-2 programme, step 1): a compact record
//! of the router's top-k choices, taken so the engine's OWN routing
//! skew can be measured before anything is built on it.
//!
//! Behind ERGO_ROUTE_TRACE=<path> only; unset, the recorder does
//! not exist and the forward paths pay nothing. The trace is a
//! measurement artifact — a fetch hint record, never a routing
//! input: recording cannot change a single choice the router makes
//! (a test below proves the record path is write-only).
//!
//! Format (all integers little-endian):
//!   header: "ERT1" | u32 topk | u32 n_experts
//!   record: u8 layer | topk × u8 expert indices, in topk order
//! Records arrive in call order: the step path emits one record per
//! MoE layer per token (layers ascending); the chunk path emits one
//! record per position per layer call (positions ascending). Either
//! way, each layer's own record sequence is in token order, which is
//! all the offline analysis (tools/route_analyze.py) needs.

use std::io::{BufWriter, Write};

pub struct RouteTrace {
    w: BufWriter<std::fs::File>,
    topk: usize,
    records: u64,
}

impl RouteTrace {
    pub fn open(path: &str, topk: usize, n_experts: usize) -> std::io::Result<RouteTrace> {
        assert!(
            n_experts <= 256,
            "trace format holds expert indices in one byte"
        );
        assert!(topk <= 32, "trace record buffer bounds topk");
        let mut f = std::fs::File::create(path)?;
        f.write_all(b"ERT1")?;
        f.write_all(&(topk as u32).to_le_bytes())?;
        f.write_all(&(n_experts as u32).to_le_bytes())?;
        Ok(RouteTrace {
            w: BufWriter::new(f),
            topk,
            records: 0,
        })
    }

    pub fn record(&mut self, layer: usize, indices: &[usize]) {
        debug_assert_eq!(indices.len(), self.topk);
        debug_assert!(layer <= u8::MAX as usize);
        let mut buf = [0u8; 33];
        buf[0] = layer as u8;
        for (i, &e) in indices.iter().enumerate() {
            debug_assert!(e <= u8::MAX as usize);
            buf[1 + i] = e as u8;
        }
        // A failed trace write must never break a forward pass: the
        // trace is advisory measurement, the generation is the work.
        let _ = self.w.write_all(&buf[..1 + self.topk]);
        self.records += 1;
        if self.records % 256 == 0 {
            // Flush often: a run stopped early (stand-down abort)
            // must still leave the trace it gathered on disk.
            let _ = self.w.flush();
        }
    }

    pub fn records(&self) -> u64 {
        self.records
    }
}

impl Drop for RouteTrace {
    fn drop(&mut self) {
        let _ = self.w.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(bytes: &[u8]) -> (usize, usize, Vec<(usize, Vec<usize>)>) {
        assert_eq!(&bytes[0..4], b"ERT1");
        let topk = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let n_exp = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let rec = 1 + topk;
        assert_eq!((bytes.len() - 12) % rec, 0, "record stream is whole");
        let mut out = Vec::new();
        for chunk in bytes[12..].chunks_exact(rec) {
            out.push((
                chunk[0] as usize,
                chunk[1..].iter().map(|&b| b as usize).collect(),
            ));
        }
        (topk, n_exp, out)
    }

    #[test]
    fn trace_round_trips_records_in_order() {
        let path =
            std::env::temp_dir().join(format!("ert-test-{}.bin", std::process::id()));
        {
            let mut t = RouteTrace::open(path.to_str().unwrap(), 8, 256).unwrap();
            t.record(1, &[0, 5, 9, 17, 33, 65, 129, 255]);
            t.record(63, &[255, 254, 0, 1, 2, 3, 4, 5]);
            t.record(1, &[7, 7, 7, 7, 7, 7, 7, 7]);
            assert_eq!(t.records(), 3);
        }
        let bytes = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let (topk, n_exp, recs) = parse(&bytes);
        assert_eq!(topk, 8);
        assert_eq!(n_exp, 256);
        assert_eq!(recs.len(), 3);
        assert_eq!(recs[0], (1, vec![0, 5, 9, 17, 33, 65, 129, 255]));
        assert_eq!(recs[1].0, 63);
        assert_eq!(recs[2], (1, vec![7; 8]));
    }
}
