// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HTTP Passthrough Engine for SGLang workers.
//!
//! Implements [`AsyncEngine`] by forwarding requests directly to a co-located
//! SGLang FastAPI HTTP server (`/generate` endpoint) via `reqwest`, streaming
//! SSE responses back without crossing the Python GIL.
//!
//! This eliminates the 2N+1 GIL acquisitions per request that
//! [`PythonAsyncEngine`] requires (1 pythonize + N stream polls + N depythonize),
//! resolving GIL saturation at high concurrency (c>130).
//!
//! Enabled via `DYN_HTTP_PASSTHROUGH=1` environment variable.

use std::time::Duration;

use anyhow::{Error, Result};
use futures::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use dynamo_runtime::{
    pipeline::{AsyncEngine, AsyncEngineContextProvider, Data, ManyOut, ResponseStream, SingleIn},
    protocols::annotated::Annotated,
};

/// HTTP Passthrough Engine that forwards inference requests to a co-located
/// SGLang FastAPI server, bypassing the Python GIL for token streaming.
///
/// Architecture:
/// ```text
/// Rust Frontend → HttpPassthroughEngine → reqwest POST → SGLang /generate
///                                       ← SSE stream  ← SGLang scheduler
/// ```
///
/// vs. PythonAsyncEngine:
/// ```text
/// Rust Frontend → PythonAsyncEngine → GIL(pythonize) → Python handler
///               ← GIL(depythonize) per token ← Python async generator
/// ```
#[derive(Clone)]
pub struct HttpPassthroughEngine {
    client: Client,
    base_url: String,
}

impl HttpPassthroughEngine {
    /// Create a new HTTP passthrough engine targeting a SGLang server.
    ///
    /// # Arguments
    /// * `base_url` - The base URL of the SGLang FastAPI server (e.g., "http://127.0.0.1:30080")
    pub fn new(base_url: &str) -> Self {
        let client = Client::builder()
            .pool_max_idle_per_host(100)
            .pool_idle_timeout(Duration::from_secs(30))
            .tcp_nodelay(true)
            .timeout(Duration::from_secs(600))
            .build()
            .expect("failed to create reqwest client");

        HttpPassthroughEngine {
            client,
            base_url: base_url.trim_end_matches('/').to_string(),
        }
    }

    /// Return the base URL this engine connects to.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }
}

#[async_trait::async_trait]
impl<Req, Resp> AsyncEngine<SingleIn<Req>, ManyOut<Annotated<Resp>>, Error>
    for HttpPassthroughEngine
where
    Req: Data + Serialize,
    Resp: Data + for<'de> Deserialize<'de>,
{
    async fn generate(&self, request: SingleIn<Req>) -> Result<ManyOut<Annotated<Resp>>, Error> {
        let (request_data, context) = request.transfer(());
        let ctx = context.context();
        let request_id = context.id().to_string();

        tracing::debug!(request_id, "http passthrough: forwarding to {}", self.base_url);

        // Serialize Dynamo internal format, then transform to SGLang /generate format
        let dynamo_json: Value = serde_json::to_value(&request_data)?;
        let sglang_json = transform_request_to_sglang(dynamo_json, &request_id);
        let json_body = serde_json::to_vec(&sglang_json)?;

        // POST to SGLang /generate with streaming
        let response = self
            .client
            .post(format!("{}/generate", self.base_url))
            .header("Content-Type", "application/json")
            .body(json_body)
            .send()
            .await
            .map_err(|e| anyhow::anyhow!("HTTP passthrough: request failed: {}", e))?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response
                .text()
                .await
                .unwrap_or_else(|_| "unknown".to_string());
            return Err(anyhow::anyhow!(
                "HTTP passthrough: server returned {}: {}",
                status,
                body
            ));
        }

        // Stream SSE responses — zero GIL, zero Python
        let (tx, rx) = mpsc::channel::<Annotated<Resp>>(128);
        let byte_stream = response.bytes_stream();
        let ctx_clone = ctx.clone();

        tokio::spawn(async move {
            let mut stream = Box::pin(byte_stream);
            let mut buffer = String::new();

            while let Some(chunk_result) = stream.next().await {
                if ctx_clone.is_killed() {
                    tracing::debug!(request_id, "http passthrough: context killed, aborting");
                    break;
                }

                let chunk: bytes::Bytes = match chunk_result {
                    Ok(b) => b,
                    Err(e) => {
                        tracing::warn!(
                            request_id,
                            "http passthrough: stream error: {}",
                            e
                        );
                        let _ = tx
                            .send(Annotated::from_error(format!(
                                "HTTP stream error: {}",
                                e
                            )))
                            .await;
                        break;
                    }
                };

                buffer.push_str(&String::from_utf8_lossy(&chunk));

                // Process complete SSE lines from buffer
                while let Some(line_end) = buffer.find("\n\n") {
                    let event = buffer[..line_end].to_string();
                    buffer.drain(..line_end + 2);

                    // Parse SSE "data: " prefix
                    for line in event.lines() {
                        let line = line.trim();
                        if !line.starts_with("data: ") {
                            continue;
                        }
                        let data = &line[6..];

                        // Skip [DONE] sentinel
                        if data == "[DONE]" {
                            continue;
                        }

                        // Parse JSON response — pure Rust serde, no GIL
                        match serde_json::from_str::<Resp>(data) {
                            Ok(resp) => {
                                if tx.send(Annotated::from_data(resp)).await.is_err() {
                                    tracing::trace!(
                                        request_id,
                                        "http passthrough: channel closed"
                                    );
                                    return;
                                }
                            }
                            Err(e) => {
                                // Check if it's an error response
                                if let Ok(err_obj) =
                                    serde_json::from_str::<serde_json::Value>(data)
                                {
                                    if let Some(err_msg) = err_obj
                                        .get("error")
                                        .and_then(|e| e.get("message"))
                                        .and_then(|m| m.as_str())
                                    {
                                        let _ = tx
                                            .send(Annotated::from_error(
                                                err_msg.to_string(),
                                            ))
                                            .await;
                                        return;
                                    }
                                }
                                tracing::warn!(
                                    request_id,
                                    "http passthrough: JSON parse error: {} for data: {}",
                                    e,
                                    &data[..data.len().min(200)]
                                );
                            }
                        }
                    }
                }
            }

            tracing::debug!(request_id, "http passthrough: stream completed");
        });

        let stream = ReceiverStream::new(rx);
        Ok(ResponseStream::new(Box::pin(stream), context.context()))
    }
}

/// Transform a Dynamo PreprocessedRequest JSON into SGLang /generate format.
///
/// Field mapping (Dynamo → SGLang):
///   token_ids            → input_ids
///   sampling_options.*   → sampling_params.{temperature, top_p, top_k}
///   stop_conditions.*    → sampling_params.{max_new_tokens, ignore_eos, stop, stop_token_ids}
///   bootstrap_info       → bootstrap_host, bootstrap_port, bootstrap_room (flattened)
///   routing.dp_rank      → data_parallel_rank
///   (added)              → stream: true
fn transform_request_to_sglang(dynamo: Value, request_id: &str) -> Value {
    let obj = match dynamo {
        Value::Object(m) => m,
        other => {
            tracing::warn!(request_id, "http passthrough: request is not a JSON object, forwarding as-is");
            return other;
        }
    };

    let mut out = Map::new();

    // token_ids → input_ids
    if let Some(ids) = obj.get("token_ids") {
        out.insert("input_ids".to_string(), ids.clone());
    }

    // Build sampling_params from sampling_options + stop_conditions
    let mut sp = Map::new();
    if let Some(Value::Object(sampling)) = obj.get("sampling_options") {
        for key in &["temperature", "top_p", "top_k", "min_p", "repetition_penalty",
                      "frequency_penalty", "presence_penalty", "seed"] {
            if let Some(v) = sampling.get(*key) {
                if !v.is_null() {
                    sp.insert(key.to_string(), v.clone());
                }
            }
        }
    }
    if let Some(Value::Object(stop)) = obj.get("stop_conditions") {
        if let Some(v) = stop.get("max_tokens") {
            if !v.is_null() {
                sp.insert("max_new_tokens".to_string(), v.clone());
            }
        }
        if let Some(v) = stop.get("ignore_eos") {
            if !v.is_null() {
                sp.insert("ignore_eos".to_string(), v.clone());
            }
        }
        if let Some(v) = stop.get("stop") {
            if !v.is_null() {
                sp.insert("stop".to_string(), v.clone());
            }
        }
        if let Some(v) = stop.get("stop_token_ids_hidden") {
            if !v.is_null() {
                sp.insert("stop_token_ids".to_string(), v.clone());
            }
        }
    }
    if !sp.is_empty() {
        out.insert("sampling_params".to_string(), Value::Object(sp));
    }

    // Flatten bootstrap_info → top-level fields
    if let Some(Value::Object(bi)) = obj.get("bootstrap_info") {
        for key in &["bootstrap_host", "bootstrap_port", "bootstrap_room"] {
            if let Some(v) = bi.get(*key) {
                out.insert(key.to_string(), v.clone());
            }
        }
        // Pass prefill_dp_rank as disagg_prefill_dp_rank so decode scheduler
        // knows which prefill DP rank has the KV cache (bypasses wrong
        // bootstrap_room % dp_size inference from follow_bootstrap_room).
        if let Some(v) = bi.get("prefill_dp_rank") {
            if !v.is_null() {
                out.insert("disagg_prefill_dp_rank".to_string(), v.clone());
            }
        }
    }

    // routing.dp_rank → data_parallel_rank (decode-side DP rank only)
    // NOTE: disagg_prefill_dp_rank is NOT set here because routing.dp_rank
    // is the DECODE worker's rank, not the PREFILL rank. Setting it incorrectly
    // would route KV receiver bootstrap to the wrong prefill DP rank.
    if let Some(Value::Object(routing)) = obj.get("routing") {
        if let Some(v) = routing.get("dp_rank") {
            if !v.is_null() {
                out.insert("data_parallel_rank".to_string(), v.clone());
            }
        }
    }

    // multi_modal_data.image_url → image_data (flatten URL list)
    if let Some(Value::Object(mm)) = obj.get("multi_modal_data") {
        if let Some(Value::Array(items)) = mm.get("image_url") {
            let urls: Vec<Value> = items
                .iter()
                .filter_map(|item| match item {
                    Value::String(_) => Some(item.clone()),
                    Value::Object(m) => m.get("Url").cloned(),
                    _ => None,
                })
                .collect();
            if !urls.is_empty() {
                out.insert("image_data".to_string(), Value::Array(urls));
            }
        }
    }

    // Always stream
    out.insert("stream".to_string(), json!(true));

    // Pass through rid for request tracking
    out.insert("rid".to_string(), json!(request_id));

    // Return routed experts if present in extra_args
    if let Some(Value::Object(extra)) = obj.get("extra_args") {
        if let Some(v) = extra.get("return_routed_experts") {
            out.insert("return_routed_experts".to_string(), v.clone());
        }
    }

    Value::Object(out)
}

/// Check if HTTP passthrough mode is enabled via environment variable.
pub fn is_http_passthrough_enabled() -> bool {
    std::env::var("DYN_HTTP_PASSTHROUGH")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

/// Get the HTTP passthrough URL from environment, with a default.
pub fn http_passthrough_url() -> String {
    std::env::var("DYN_HTTP_PASSTHROUGH_URL")
        .unwrap_or_else(|_| "http://127.0.0.1:30080".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_env_check_default_off() {
        unsafe { std::env::remove_var("DYN_HTTP_PASSTHROUGH") };
        assert!(!is_http_passthrough_enabled());
    }

    #[test]
    fn test_default_url() {
        unsafe { std::env::remove_var("DYN_HTTP_PASSTHROUGH_URL") };
        assert_eq!(http_passthrough_url(), "http://127.0.0.1:30080");
    }

    #[test]
    fn test_engine_creation() {
        let engine = HttpPassthroughEngine::new("http://localhost:8080");
        assert_eq!(engine.base_url(), "http://localhost:8080");
    }

    #[test]
    fn test_transform_request_basic() {
        let dynamo = json!({
            "model": "DeepSeek-R1",
            "token_ids": [1, 2, 3, 4],
            "sampling_options": {
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 50
            },
            "stop_conditions": {
                "max_tokens": 1024,
                "ignore_eos": true
            },
            "bootstrap_info": {
                "bootstrap_host": "10.0.0.1",
                "bootstrap_port": 8998,
                "bootstrap_room": 12345
            },
            "routing": {
                "dp_rank": 3
            }
        });

        let result = transform_request_to_sglang(dynamo, "test-req");

        assert_eq!(result["input_ids"], json!([1, 2, 3, 4]));
        assert_eq!(result["sampling_params"]["temperature"], json!(0.7));
        assert_eq!(result["sampling_params"]["top_p"], json!(0.9));
        assert_eq!(result["sampling_params"]["top_k"], json!(50));
        assert_eq!(result["sampling_params"]["max_new_tokens"], json!(1024));
        assert_eq!(result["sampling_params"]["ignore_eos"], json!(true));
        assert_eq!(result["bootstrap_host"], json!("10.0.0.1"));
        assert_eq!(result["bootstrap_port"], json!(8998));
        assert_eq!(result["bootstrap_room"], json!(12345));
        assert_eq!(result["data_parallel_rank"], json!(3));
        assert_eq!(result["stream"], json!(true));
        assert_eq!(result["rid"], json!("test-req"));
        // model should NOT be in output (SGLang /generate doesn't use it)
        assert!(result.get("model").is_none());
    }

    #[test]
    fn test_transform_request_multimodal() {
        let dynamo = json!({
            "token_ids": [1, 2],
            "multi_modal_data": {
                "image_url": [
                    "https://example.com/img1.jpg",
                    {"Url": "https://example.com/img2.png"}
                ]
            }
        });

        let result = transform_request_to_sglang(dynamo, "mm-req");

        assert_eq!(
            result["image_data"],
            json!(["https://example.com/img1.jpg", "https://example.com/img2.png"])
        );
    }

    #[test]
    fn test_transform_request_minimal() {
        let dynamo = json!({
            "token_ids": [42]
        });

        let result = transform_request_to_sglang(dynamo, "min-req");

        assert_eq!(result["input_ids"], json!([42]));
        assert_eq!(result["stream"], json!(true));
        assert!(result.get("bootstrap_host").is_none());
        assert!(result.get("sampling_params").is_none());
    }
}
