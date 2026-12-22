use ergo_engine::config::ErgoConfig;
use ergo_engine::model::Forward;
use ergo_engine::store::Store;
use ergo_engine::tokenizer::ErgoTokenizer;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() > 1 && args[1] == "forward" {
        std::process::exit(forward(&args[2..]));
    }
    if args.len() > 1 && args[1] == "chat" {
        std::process::exit(chat(&args[2..]));
    }
    if args.len() > 1 && args[1] == "serve" {
        std::process::exit(serve(&args[2..]));
    }
    if args.len() > 1 && args[1] == "stage-tier" {
        std::process::exit(stage_tier(&args[2..]));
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

/// ergo-engine chat <ckpt_dir> [threads] [tier_dir] [max_reply_tokens]
/// A continuing conversation on one Forward: the King's lines are fed
/// token by token into the same KV state, and Ergo's replies are
/// generated greedily until EOS, a turn marker, or the reply cap.
/// Lines arrive on stdin, one turn per line; replies print to stdout
/// prefixed "ERGO: ". EOF on stdin ends the conversation.
fn chat(args: &[String]) -> i32 {
    if args.is_empty() {
        eprintln!("usage: chat <ckpt_dir> [threads] [tier_dir] [max_reply_tokens]");
        return 2;
    }
    let dir = std::path::Path::new(&args[0]);
    let threads: usize = args.get(1).map(|s| s.parse().expect("threads")).unwrap_or(8);
    let max_reply: usize = args
        .get(3)
        .map(|s| s.parse().expect("max_reply_tokens"))
        .unwrap_or(300);

    let cfg_text = std::fs::read_to_string(dir.join("config.json")).expect("config.json");
    let cfg = ErgoConfig::from_json(&cfg_text).expect("config parses");
    let tk = ErgoTokenizer::from_file(&dir.join("tokenizer.json")).expect("tokenizer loads");
    let mut store = Store::open(dir).expect("store opens");
    if let Some(tier) = args.get(2).filter(|t| t.as_str() != "-") {
        store
            .attach_tier(std::path::Path::new(tier))
            .expect("tier attaches");
        println!("tier: attached from {tier}");
    }
    let mut model = Forward::new(cfg, store, threads);
    println!("Ergo is awake. Speak, my liege.");
    use std::io::BufRead;
    let stdin = std::io::stdin();
    let mut first = true;
    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        let turn = if first {
            format!("King: {line}\nErgo:")
            // A base model's conversation scaffold: named turns.
        } else {
            format!("\nKing: {line}\nErgo:")
        };
        first = false;
        let ids = tk.encode(&turn).expect("encode");
        let mut logits = Vec::new();
        for &id in &ids {
            logits = model.step(id);
        }
        let mut reply_ids: Vec<u32> = Vec::new();
        let mut next = argmax(&logits);
        for _ in 0..max_reply {
            if next == 1 {
                break; // EOS
            }
            reply_ids.push(next);
            let text = tk.decode(&reply_ids).unwrap_or_default();
            if text.contains("\nKing:") || text.contains("\n\nKing") {
                break; // Ergo began speaking for the King: turn over
            }
            logits = model.step(next);
            next = argmax(&logits);
        }
        let text = tk.decode(&reply_ids).unwrap_or_default();
        let text = text.split("\nKing:").next().unwrap_or("").trim();
        println!("ERGO: {text}");
        use std::io::Write;
        let _ = std::io::stdout().flush();
    }
    0
}

/// ergo-engine serve <ckpt_dir> [threads] [port] [tier_dir]
/// An OpenAI-compatible HTTP endpoint (POST /v1/chat/completions,
/// GET /v1/models) on 127.0.0.1 wrapping one Forward, greedy
/// decoding, SSE streaming supported. Requests are handled one at a
/// time — the engine is a single stream of thought. State reuse: if
/// a request's tokenized prompt extends the tokens already stepped,
/// only the suffix is stepped; otherwise the Forward resets and the
/// prompt is ingested whole. NOTE the engine's measured pace
/// (~110 s/token on the King's desktop): callers must send LEAN
/// prompts — a full agent harness preamble costs days of ingestion.
fn serve(args: &[String]) -> i32 {
    use std::io::{Read, Write};
    if args.is_empty() {
        eprintln!("usage: serve <ckpt_dir> [threads] [port] [tier_dir]");
        return 2;
    }
    let dir = std::path::Path::new(&args[0]);
    let threads: usize = args.get(1).map(|s| s.parse().expect("threads")).unwrap_or(8);
    let port: u16 = args.get(2).map(|s| s.parse().expect("port")).unwrap_or(19350);

    let cfg_text = std::fs::read_to_string(dir.join("config.json")).expect("config.json");
    let cfg = ErgoConfig::from_json(&cfg_text).expect("config parses");
    let tk = ErgoTokenizer::from_file(&dir.join("tokenizer.json")).expect("tokenizer loads");
    let mut store = Store::open(dir).expect("store opens");
    if let Some(tier) = args.get(3).filter(|t| t.as_str() != "-") {
        store.attach_tier(std::path::Path::new(tier)).expect("tier attaches");
        eprintln!("serve: tier attached from {tier}");
    }
    let mut model = Forward::new(cfg, store, threads);
    let mut stepped: Vec<u32> = Vec::new();

    let listener = std::net::TcpListener::bind(("127.0.0.1", port)).expect("bind");
    eprintln!("serve: ergo-engine listening on 127.0.0.1:{port}");
    println!("serve: ergo-engine listening on 127.0.0.1:{port}");

    for conn in listener.incoming() {
        let mut stream = match conn {
            Ok(s) => s,
            Err(_) => continue,
        };
        let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(600)));
        // Read headers.
        let mut head = Vec::new();
        let mut byte = [0u8; 1];
        let mut ok = true;
        while !head.ends_with(b"\r\n\r\n") && head.len() < 65536 {
            match stream.read(&mut byte) {
                Ok(0) => {
                    ok = false;
                    break;
                }
                Ok(_) => head.push(byte[0]),
                Err(_) => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            continue;
        }
        let head_text = String::from_utf8_lossy(&head).to_string();
        let mut lines = head_text.lines();
        let request_line = lines.next().unwrap_or("").to_string();
        let mut content_length = 0usize;
        let mut expect_continue = false;
        for line in lines {
            let lower = line.to_ascii_lowercase();
            if let Some(v) = lower.strip_prefix("content-length:") {
                content_length = v.trim().parse().unwrap_or(0);
            }
            if lower.starts_with("expect:") && lower.contains("100-continue") {
                expect_continue = true;
            }
        }
        if content_length > 16 * 1024 * 1024 {
            continue; // absurd body for a chat request; drop the connection
        }
        if expect_continue {
            let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        }
        let mut body = vec![0u8; content_length];
        if content_length > 0 && stream.read_exact(&mut body).is_err() {
            continue;
        }
        let mut parts = request_line.split_whitespace();
        let method = parts.next().unwrap_or("");
        let path = parts.next().unwrap_or("");

        let reply = |stream: &mut std::net::TcpStream, status: &str, ctype: &str, payload: &[u8]| {
            let header = format!(
                "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                payload.len()
            );
            let _ = stream.write_all(header.as_bytes());
            let _ = stream.write_all(payload);
            let _ = stream.flush();
        };

        if method == "GET" && path.starts_with("/v1/models") {
            let obj = serde_json::json!({
                "object": "list",
                "data": [{"id": "ergo", "object": "model", "created": 0, "owned_by": "ergo-engine"}]
            });
            reply(&mut stream, "200 OK", "application/json", obj.to_string().as_bytes());
            continue;
        }
        if method == "GET" && path == "/health" {
            reply(&mut stream, "200 OK", "text/plain", b"ok");
            continue;
        }
        if !(method == "POST" && path.starts_with("/v1/chat/completions")) {
            let obj = serde_json::json!({"error": {"message": "not found"}});
            reply(&mut stream, "404 Not Found", "application/json", obj.to_string().as_bytes());
            continue;
        }

        let req: serde_json::Value = match serde_json::from_slice(&body) {
            Ok(v) => v,
            Err(e) => {
                let obj = serde_json::json!({"error": {"message": format!("bad json: {e}")}});
                reply(&mut stream, "400 Bad Request", "application/json", obj.to_string().as_bytes());
                continue;
            }
        };
        let stream_wanted = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
        let max_tokens = req
            .get("max_tokens")
            .or_else(|| req.get("max_completion_tokens"))
            .and_then(|v| v.as_u64())
            .unwrap_or(256)
            .min(4096) as usize;

        // Render the messages into a prompt. A lone user message is a
        // raw completion prompt (the lean path); anything else gets a
        // labelled transcript ending in "Assistant:".
        let mut prompt = String::new();
        if let Some(msgs) = req.get("messages").and_then(|v| v.as_array()) {
            let texts: Vec<(String, String)> = msgs
                .iter()
                .map(|m| {
                    let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user").to_string();
                    let content = match m.get("content") {
                        Some(serde_json::Value::String(s)) => s.clone(),
                        Some(serde_json::Value::Array(parts)) => parts
                            .iter()
                            .filter_map(|p| p.get("text").and_then(|v| v.as_str()))
                            .collect::<Vec<_>>()
                            .join(""),
                        _ => String::new(),
                    };
                    (role, content)
                })
                .collect();
            if texts.len() == 1 && texts[0].0 == "user" {
                prompt = texts[0].1.clone();
            } else {
                for (role, content) in &texts {
                    let label = match role.as_str() {
                        "system" => "System",
                        "assistant" => "Assistant",
                        "tool" => "Tool",
                        _ => "User",
                    };
                    prompt.push_str(&format!("{label}: {content}\n"));
                }
                prompt.push_str("Assistant:");
            }
        }
        if prompt.is_empty() {
            let obj = serde_json::json!({"error": {"message": "no messages"}});
            reply(&mut stream, "400 Bad Request", "application/json", obj.to_string().as_bytes());
            continue;
        }

        let started = std::time::Instant::now();
        let ids = match tk.encode(&prompt) {
            Ok(i) => i,
            Err(e) => {
                let obj = serde_json::json!({"error": {"message": format!("encode: {e}")}});
                reply(&mut stream, "400 Bad Request", "application/json", obj.to_string().as_bytes());
                continue;
            }
        };
        // State reuse on exact prefix extension; else reset.
        let reuse = ids.len() > stepped.len() && ids[..stepped.len()] == stepped[..];
        if !reuse {
            model.reset();
            stepped.clear();
        }
        let skip = stepped.len();
        eprintln!(
            "serve: prompt {} tokens ({} new, reuse={reuse}), max_tokens {max_tokens}, stream {stream_wanted}",
            ids.len(),
            ids.len() - skip
        );
        let mut logits: Vec<f32> = Vec::new();
        for (i, &id) in ids.iter().enumerate().skip(skip) {
            logits = model.step(id);
            stepped.push(id);
            if (i + 1) % 16 == 0 {
                eprintln!("serve: ingested {}/{} prompt tokens, {}s elapsed", i + 1, ids.len(), started.elapsed().as_secs());
            }
        }

        // Response framing.
        if stream_wanted {
            let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
            if stream.write_all(header.as_bytes()).is_err() {
                continue;
            }
        }
        let mut gen_ids: Vec<u32> = Vec::new();
        let mut emitted = String::new();
        let mut next = argmax(&logits);
        let mut write_failed = false;
        for _ in 0..max_tokens {
            if next == 1 {
                break; // EOS
            }
            gen_ids.push(next);
            let text = tk.decode(&gen_ids).unwrap_or_default();
            if text.contains("\nUser:") || text.contains("\nSystem:") {
                break; // began speaking for the next turn
            }
            if stream_wanted {
                if let Some(delta) = text.strip_prefix(&emitted) {
                    if !delta.is_empty() {
                        let chunk = serde_json::json!({
                            "id": "chatcmpl-ergo", "object": "chat.completion.chunk",
                            "created": 0, "model": "ergo",
                            "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": null}]
                        });
                        emitted = text.clone();
                        if stream
                            .write_all(format!("data: {chunk}\n\n").as_bytes())
                            .and_then(|_| stream.flush())
                            .is_err()
                        {
                            write_failed = true;
                            break;
                        }
                    }
                }
            }
            if gen_ids.len() % 16 == 0 {
                eprintln!("serve: generated {} tokens, {}s elapsed", gen_ids.len(), started.elapsed().as_secs());
            }
            logits = model.step(next);
            stepped.push(next);
            next = argmax(&logits);
        }
        let full_text = tk.decode(&gen_ids).unwrap_or_default();
        let full_text = full_text
            .split("\nUser:")
            .next()
            .unwrap_or("")
            .split("\nSystem:")
            .next()
            .unwrap_or("")
            .to_string();
        eprintln!(
            "serve: done — {} prompt tokens, {} generated, {}s total{}",
            ids.len(),
            gen_ids.len(),
            started.elapsed().as_secs(),
            if write_failed { " (client write failed)" } else { "" }
        );

        if stream_wanted {
            if !write_failed {
                // Emit any tail the prefix-diff skipped, then finish.
                if let Some(delta) = full_text.strip_prefix(&emitted) {
                    if !delta.is_empty() {
                        let chunk = serde_json::json!({
                            "id": "chatcmpl-ergo", "object": "chat.completion.chunk",
                            "created": 0, "model": "ergo",
                            "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": null}]
                        });
                        let _ = stream.write_all(format!("data: {chunk}\n\n").as_bytes());
                    }
                }
                let fin = serde_json::json!({
                    "id": "chatcmpl-ergo", "object": "chat.completion.chunk",
                    "created": 0, "model": "ergo",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
                });
                let _ = stream.write_all(format!("data: {fin}\n\ndata: [DONE]\n\n").as_bytes());
                let _ = stream.flush();
            }
        } else {
            let obj = serde_json::json!({
                "id": "chatcmpl-ergo", "object": "chat.completion", "created": 0, "model": "ergo",
                "choices": [{"index": 0,
                    "message": {"role": "assistant", "content": full_text},
                    "finish_reason": "stop"}],
                "usage": {"prompt_tokens": ids.len(),
                          "completion_tokens": gen_ids.len(),
                          "total_tokens": ids.len() + gen_ids.len()}
            });
            reply(&mut stream, "200 OK", "application/json", obj.to_string().as_bytes());
        }
    }
    0
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut bestv = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > bestv {
            bestv = v;
            best = i;
        }
    }
    best as u32
}

/// ergo-engine forward <ckpt_dir> <prompt> <n_gen> [threads] [tier_dir]
/// Streams the checkpoint, runs the prompt, greedily generates.
/// Also writes the final prompt-position logits to logits.bin (f32 LE)
/// in the current directory for the Gate 3 reference comparison.
fn forward(args: &[String]) -> i32 {
    if args.len() < 3 {
        eprintln!("usage: forward <ckpt_dir> <prompt> <n_gen> [threads] [tier_dir]");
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
    let mut store = Store::open(dir).expect("store opens");
    if let Some(tier) = args.get(4) {
        store
            .attach_tier(std::path::Path::new(tier))
            .expect("tier attaches");
        println!("tier: attached from {tier}");
    }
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

/// ergo-engine stage-tier <ckpt_dir> <tier_dir> <ceiling_gb>
/// Stage the NVMe tier: backbone + a strided expert tranche, under the
/// ceiling, checksum-verified, manifest written last (see tier.rs).
fn stage_tier(args: &[String]) -> i32 {
    if args.len() < 3 {
        eprintln!("usage: stage-tier <ckpt_dir> <tier_dir> <ceiling_gb>");
        return 2;
    }
    let dir = std::path::Path::new(&args[0]);
    let tier_dir = std::path::Path::new(&args[1]);
    let ceiling_gb: f64 = args[2].parse().expect("ceiling_gb");
    let ceiling = (ceiling_gb * 1_000_000_000.0) as u64;

    let cfg_text = std::fs::read_to_string(dir.join("config.json")).expect("config.json");
    let cfg = ErgoConfig::from_json(&cfg_text).expect("config parses");
    let mut store = Store::open(dir).expect("store opens");
    match ergo_engine::tier::stage(&mut store, &cfg, tier_dir, ceiling) {
        Ok(m) => {
            println!(
                "tier staged: {} bytes of {} ceiling; {} tensors, {} experts",
                m.total_bytes,
                m.ceiling_bytes,
                m.tensors.len(),
                m.experts.len()
            );
            0
        }
        Err(e) => {
            eprintln!("stage-tier failed: {e}");
            1
        }
    }
}
