//! Tokenizer wiring — Ergo speaks BPE (262,144 vocab), and Hugging Face's
//! tokenizer library is Rust-native, so the engine loads Ergo's published
//! `tokenizer.json` with the reference implementation itself rather than
//! a re-creation.

use tokenizers::Tokenizer;

pub struct ErgoTokenizer {
    inner: Tokenizer,
}

impl ErgoTokenizer {
    pub fn from_file(path: &std::path::Path) -> Result<Self, String> {
        Tokenizer::from_file(path)
            .map(|inner| ErgoTokenizer { inner })
            .map_err(|e| format!("tokenizer load failed: {e}"))
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        self.inner
            .encode(text, true)
            .map(|enc| enc.get_ids().to_vec())
            .map_err(|e| format!("encode failed: {e}"))
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, String> {
        self.inner
            .decode(ids, false)
            .map_err(|e| format!("decode failed: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::Whitespace;

    /// The wiring itself, proven on a small self-built tokenizer file:
    /// build one, save it as tokenizer.json, load it through OUR wrapper,
    /// and round-trip text through it.
    #[test]
    fn wiring_round_trips_through_our_loader() {
        let model = WordLevel::builder()
            .vocab(
                [
                    ("[UNK]".to_string(), 0),
                    ("the".to_string(), 1),
                    ("kingdom".to_string(), 2),
                    ("needs".to_string(), 3),
                    ("its".to_string(), 4),
                    ("queen".to_string(), 5),
                ]
                .into_iter()
                .collect(),
            )
            .unk_token("[UNK]".to_string())
            .build()
            .expect("build small tokenizer");
        let mut tk = Tokenizer::new(model);
        tk.with_pre_tokenizer(Some(Whitespace));
        let path = std::env::temp_dir().join(format!(
            "ergo-tokenizer-wiring-{}.json",
            std::process::id()
        ));
        tk.save(&path, false).expect("save tokenizer.json");

        let ours = ErgoTokenizer::from_file(&path).expect("our loader reads it");
        assert_eq!(ours.vocab_size(), 6);
        let ids = ours.encode("the kingdom needs its queen").unwrap();
        assert_eq!(ids, vec![1, 2, 3, 4, 5]);
        assert_eq!(
            ours.decode(&ids).unwrap(),
            "the kingdom needs its queen"
        );
        std::fs::remove_file(path).ok();
    }

    /// Ergo's REAL tokenizer file (33.6 MB, in references/, not committed):
    /// proves the published file loads in our engine, its vocab matches
    /// the config's 262,144, and text round-trips. Run explicitly:
    ///   cargo test -- --ignored real_tokenizer_file
    #[test]
    #[ignore]
    fn real_tokenizer_file_loads_and_round_trips() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("references/ergo-tokenizer.json");
        let tk = ErgoTokenizer::from_file(&path).expect("real tokenizer.json loads");
        assert_eq!(tk.vocab_size(), 262_144);
        let text = "The kingdom needs its queen.";
        let ids = tk.encode(text).unwrap();
        assert!(!ids.is_empty());
        assert!(ids.iter().all(|&i| (i as usize) < 262_144));
        assert_eq!(tk.decode(&ids).unwrap(), text);
    }
}
