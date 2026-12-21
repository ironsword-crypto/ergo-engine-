use ergo_engine::config::ErgoConfig;
use ergo_engine::model::Forward;
use ergo_engine::store::Store;
use ergo_engine::tokenizer::ErgoTokenizer;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() > 1 && args[1] == "forward" {
        std::process::exit(forward(&args[2..]));
    }
    let path = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("tests/fixtures/ergo-config.json");
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
        eprintln!("cannot read {path}: {e}");
        std::process::exit(1);
    });
    match ErgoConfig::from_json(&text) {
        Ok(c) => {
            println!(
                "ergo-engine: {} layers ({} MoE), {} experts/layer, top-{}, hidden {}",
                c.num_hidden_layers,
                c.num_moe_layers(),
                c.num_experts,
                c.num_experts_per_tok,
                c.hidden_size
            );
        }
        Err(e) => {
            eprintln!("config parse failed: {e}");
            std::process::exit(1);
        }
    }
}

/// ergo-engine forward <ckpt_dir> <prompt> <n_gen> [threads]
/// Streams the checkpoint, runs the prompt, greedily generates.
/// Also writes the final prompt-position logits to logits.bin (f32 LE)
/// in the current directory for the Gate 3 reference comparison.
fn forward(args: &[String]) -> i32 {
    if args.len() < 3 {
        eprintln!("usage: forward <ckpt_dir> <prompt> <n_gen> [threads]");
        return 2;
    }
    let dir = std::path::Path::new(&args[0]);
    let prompt = &args[1];
    let n_gen: usize = args[2].parse().expect("n_gen");
    let threads: usize = args
        .get(3)
        .map(|s| s.parse().expect("threads"))
        .unwrap_or(8);

    let cfg_text = std::fs::read_to_string(dir.join("config.json")).expect("config.json");
    let cfg = ErgoConfig::from_json(&cfg_text).expect("config parses");
    let tk = ErgoTokenizer::from_file(&dir.join("tokenizer.json")).expect("tokenizer loads");
    let store = Store::open(dir).expect("store opens");
    println!("checkpoint: {} tensors", store.tensor_count());
    let mut model = Forward::new(cfg, store, threads);

    let ids = tk.encode(prompt).expect("encode");
    println!("prompt tokens: {ids:?}");
    let mut logits = Vec::new();
    for &id in &ids {
        logits = model.step(id);
    }
    // Save the distribution over the first generated token.
    let mut bin = Vec::with_capacity(logits.len() * 4);
    for v in &logits {
        bin.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write("logits.bin", &bin).expect("write logits.bin");

    let mut top: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    println!("top-5 after prompt:");
    for (id, v) in top.iter().take(5) {
        println!("  {id}: {v:.4} {:?}", tk.decode(&[*id as u32]).unwrap_or_default());
    }

    let mut generated: Vec<u32> = Vec::new();
    let mut next = top[0].0 as u32;
    for _ in 0..n_gen {
        generated.push(next);
        if next == 1 {
            break; // EOS
        }
        logits = model.step(next);
        let mut best = 0usize;
        let mut bestv = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > bestv {
                bestv = v;
                best = i;
            }
        }
        next = best as u32;
    }
    println!("generated ids: {generated:?}");
    match tk.decode(&generated) {
        Ok(text) => println!("generated text: {text:?}"),
        Err(e) => println!("decode failed: {e}"),
    }
    0
}
