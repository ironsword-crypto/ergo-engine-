use ergo_engine::config::ErgoConfig;

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "tests/fixtures/ergo-config.json".to_string());
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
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
