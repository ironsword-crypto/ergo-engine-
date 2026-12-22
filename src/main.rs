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
    if args.len() > 1 && args[1] == "stage-stripes" {
        std::process::exit(stage_stripes(&args[2..]));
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
        let mut logits = model.prefill(&ids);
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
        eprintln!("usage: serve <ckpt_dir> [threads] [port] [tier_dir] [stripe_dir_a stripe_dir_b]");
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
    if let (Some(sa), Some(sb)) = (args.get(4), args.get(5)) {
        store
            .attach_stripe(std::path::Path::new(sa), std::path::Path::new(sb))
            .expect("stripe attaches");
        eprintln!("serve: stripe attached from {sa} + {sb}");
    }
    if let Ok(t2) = std::env::var("ERGO_TIER2") {
        store
            .attach_tier2(std::path::Path::new(&t2))
            .expect("tier2 attaches");
        eprintln!("serve: tier2 attached from {t2}");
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
        if skip < ids.len() {
            // Batched prefill: the suffix is ingested chunk-wise —
            // backbone read once per chunk, experts once per chunk —
            // instead of one full pass per token.
            logits = model.prefill(&ids[skip..]);
            stepped.extend_from_slice(&ids[skip..]);
            eprintln!(
                "serve: ingested {} prompt tokens (batched), {}s elapsed",
                ids.len() - skip,
                started.elapsed().as_secs()
            );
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
        let mut write_failed = false;
        // Speculative generation (Phase 3): rounds feed the pending
        // token plus verified drafts in one batched pass; the fed
        // tokens are exactly the greedy stream the old step loop
        // produced, so every per-token check below (EOS, stop
        // strings, streaming deltas, token budget) behaves as it
        // did — a stop mid-round simply ends the request, and the
        // stepped bookkeeping below takes the state's fed history,
        // so prefix reuse stays exact.
        let mut spec = model.spec_begin(stepped.clone(), logits);
        let mut stop = false;
        while gen_ids.len() < max_tokens && !stop {
            if argmax(model.spec_logits(&spec)) == 1 {
                break; // EOS is the pending token: not emitted, not fed
            }
            let fed = model.spec_round(&mut spec);
            for tok in fed {
                if tok == 1 || gen_ids.len() >= max_tokens {
                    stop = true;
                    break;
                }
                gen_ids.push(tok);
                let text = tk.decode(&gen_ids).unwrap_or_default();
                if text.contains("\nUser:") || text.contains("\nSystem:") {
                    stop = true; // began speaking for the next turn
                    break;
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
                                stop = true;
                                break;
                            }
                        }
                    }
                }
                if gen_ids.len() % 16 == 0 {
                    eprintln!("serve: generated {} tokens, {}s elapsed", gen_ids.len(), started.elapsed().as_secs());
                }
            }
        }
        stepped = model.spec_history(&spec);
        eprintln!(
            "serve: spec rounds {}, drafted {}, draft-accepted {}",
            spec.rounds, spec.drafted, spec.accepted
        );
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
        eprintln!("usage: forward <ckpt_dir> <prompt> <n_gen> [threads] [tier_dir] [stripe_dir_a stripe_dir_b]");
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
    if let (Some(sa), Some(sb)) = (args.get(5), args.get(6)) {
        store
            .attach_stripe(std::path::Path::new(sa), std::path::Path::new(sb))
            .expect("stripe attaches");
        println!("stripe: attached from {sa} + {sb}");
    }
    if let Ok(t2) = std::env::var("ERGO_TIER2") {
        store
            .attach_tier2(std::path::Path::new(&t2))
            .expect("tier2 attaches");
        println!("tier2: attached from {t2}");
    }
    println!("checkpoint: {} tensors", store.tensor_count());
    let mut model = Forward::new(cfg, store, threads);

    let ids = tk.encode(prompt).expect("encode");
    println!("prompt tokens: {ids:?}");
    let prof_on = std::env::var_os("ERGO_PROFILE").is_some();
    let mut logits = Vec::new();
    if std::env::var_os("ERGO_PREFILL").is_some() {
        // Batched ingestion measurement: one prefill call for the
        // whole prompt (the sequential loop below stays the
        // per-step profiling instrument).
        let t = std::time::Instant::now();
        logits = model.prefill(&ids);
        eprintln!(
            "PROFILE prefill: {} tokens in {:.1} ms ({:.1} ms/token)",
            ids.len(),
            t.elapsed().as_secs_f64() * 1e3,
            t.elapsed().as_secs_f64() * 1e3 / ids.len() as f64
        );
    } else {
        for (i, &id) in ids.iter().enumerate() {
            let t = std::time::Instant::now();
            logits = model.step(id);
            if prof_on {
                eprintln!("PROFILE step {i} (prompt): {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
            }
        }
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
    if std::env::var_os("ERGO_SPEC").is_some() {
        // Speculative generation (Phase 3): same greedy stream,
        // produced in verified batches. The pending token is fed
        // by each round, so the emitted stream is exactly the fed
        // stream — identical accounting to the step loop below.
        let mut st = model.spec_begin(ids.clone(), logits.clone());
        let t_all = std::time::Instant::now();
        while generated.len() < n_gen {
            let pending = {
                let l = model.spec_logits(&st);
                let mut best = 0usize;
                let mut bestv = f32::NEG_INFINITY;
                for (i, &v) in l.iter().enumerate() {
                    if v > bestv {
                        bestv = v;
                        best = i;
                    }
                }
                best as u32
            };
            if pending == 1 {
                break; // EOS is the pending token: not emitted, not fed
            }
            let fed = model.spec_round(&mut st);
            generated.extend_from_slice(&fed);
        }
        generated.truncate(n_gen);
        eprintln!(
            "PROFILE spec: {} tokens in {:.1}s ({:.2} s/token), {} rounds, {} drafted, {} draft-accepted",
            generated.len(),
            t_all.elapsed().as_secs_f64(),
            t_all.elapsed().as_secs_f64() / generated.len().max(1) as f64,
            st.rounds,
            st.drafted,
            st.accepted
        );
    } else {
        let mut next = top[0].0 as u32;
        for gi in 0..n_gen {
            generated.push(next);
            if next == 1 {
                break; // EOS
            }
            let t = std::time::Instant::now();
            logits = model.step(next);
            if prof_on {
                eprintln!("PROFILE step gen {gi}: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
            }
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
    }
    println!("generated ids: {generated:?}");
    match tk.decode(&generated) {
        Ok(text) => println!("generated text: {text:?}"),
        Err(e) => println!("decode failed: {e}"),
    }
    if std::env::var_os("ERGO_ROUTE_TRACE").is_some() {
        eprintln!(
            "route trace: {} records written",
            model.route_trace_records()
        );
    }
    if prof_on {
        let cs = model.expert_cache_stats();
        eprintln!(
            "PROFILE expert cache: {} hits, {} misses, {} evictions, resident {:.1} MB of {:.0} MB budget",
            cs.hits,
            cs.misses,
            cs.evictions,
            cs.resident_bytes as f64 / 1e6,
            cs.budget_bytes as f64 / 1e6,
        );
    }
    if let Some(p) = &model.profile {
        let secs = |ns: u128| ns as f64 / 1e9;
        eprintln!(
            "PROFILE total {:.2}s over {} steps ({:.2} s/step): embed {:.2} | attn_proj {:.2} | attn_scores {:.2} | attn_wo {:.2} | dense {:.2} | moe_router {:.2} | moe_routed {:.2} | moe_shared {:.2} | head {:.2} | other {:.2}",
            secs(p.total_ns),
            p.steps,
            secs(p.total_ns) / p.steps.max(1) as f64,
            secs(p.embed_ns),
            secs(p.attn_proj_ns),
            secs(p.attn_scores_ns),
            secs(p.attn_wo_ns),
            secs(p.dense_ns),
            secs(p.moe_router_ns),
            secs(p.moe_routed_ns),
            secs(p.moe_shared_ns),
            secs(p.head_ns),
            secs(p.other_ns()),
        );
    }
    0
}

/// ergo-engine stage-tier <ckpt_dir> <tier_dir> <ceiling_gb> [heat_file] [experts-only]
/// Stage the NVMe tier: backbone + an expert tranche, under the
/// ceiling, checksum-verified, manifest written last (see tier.rs).
/// With a heat file (the route analyzer's "layer expert count"
/// lines) the tranche is chosen by measured routing heat instead
/// of stride (wave-2 step 3); with the literal fifth argument
/// "experts-only" no backbone is staged — a second-shelf layout.
fn stage_tier(args: &[String]) -> i32 {
    if args.len() < 3 {
        eprintln!("usage: stage-tier <ckpt_dir> <tier_dir> <ceiling_gb> [heat_file] [experts-only]");
        return 2;
    }
    let dir = std::path::Path::new(&args[0]);
    let tier_dir = std::path::Path::new(&args[1]);
    let ceiling_gb: f64 = args[2].parse().expect("ceiling_gb");
    let ceiling = (ceiling_gb * 1_000_000_000.0) as u64;

    let cfg_text = std::fs::read_to_string(dir.join("config.json")).expect("config.json");
    let cfg = ErgoConfig::from_json(&cfg_text).expect("config parses");
    let mut store = Store::open(dir).expect("store opens");
    let staged = match args.get(3) {
        Some(heat_path) => {
            let text = std::fs::read_to_string(heat_path).expect("heat file reads");
            let counts = ergo_engine::tier::parse_heat(&text).expect("heat file parses");
            let backbone = args.get(4).map(|s| s != "experts-only").unwrap_or(true);
            ergo_engine::tier::stage_heat(&mut store, &cfg, tier_dir, ceiling, &counts, backbone)
        }
        None => ergo_engine::tier::stage(&mut store, &cfg, tier_dir, ceiling),
    };
    match staged {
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

/// ergo-engine stage-stripes <ckpt_dir> <stripe_dir_a> <stripe_dir_b>
/// Stage the dense-set stripe: the dense tensors interleaved at
/// 4 MiB across two leg files on two drives, checksum-verified
/// through the interleave, manifest written last (see stripe.rs).
fn stage_stripes(args: &[String]) -> i32 {
    if args.len() < 3 {
        eprintln!("usage: stage-stripes <ckpt_dir> <stripe_dir_a> <stripe_dir_b>");
        return 2;
    }
    let dir = std::path::Path::new(&args[0]);
    let dir_a = std::path::Path::new(&args[1]);
    let dir_b = std::path::Path::new(&args[2]);

    let cfg_text = std::fs::read_to_string(dir.join("config.json")).expect("config.json");
    let cfg = ErgoConfig::from_json(&cfg_text).expect("config parses");
    let mut store = Store::open(dir).expect("store opens");
    match ergo_engine::stripe::stage(&mut store, &cfg, dir_a, dir_b) {
        Ok(m) => {
            println!(
                "stripes staged: {} bytes across two legs; {} tensors, block {} bytes",
                m.total_bytes,
                m.tensors.len(),
                m.block_bytes
            );
            0
        }
        Err(e) => {
            eprintln!("stage-stripes failed: {e}");
            1
        }
    }
}
