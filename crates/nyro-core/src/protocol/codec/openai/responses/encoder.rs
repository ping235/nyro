//! OpenAI Responses API egress encoder (PR-09).
//!
//! PR-09 adds forwarding for:
//! - `background` (bool)
//! - `previous_response_id` (string)
//! - Built-in tools (`web_search_preview`, `file_search`, `computer_use_preview`)
//! - `store` (bool — default true per spec; we default false for privacy)
//! - `include` (array of field paths)
//! - `truncation` (object)
//! - `metadata` / `text` / `reasoning` / `parallel_tool_calls` / `service_tier` / `user`

use anyhow::Result;
use reqwest::header::HeaderMap;
use serde_json::Value;

use crate::protocol::RequestEncoder;
use crate::protocol::ir::AiRequest;
use crate::protocol::ir::request::{ContentBlock, MediaSource, Message, MessageContent, Role, ToolChoice};

/// Encoder for the OpenAI Responses API (`POST /v1/responses`).
///
/// Forces `stream: true` because the Responses backend only supports SSE;
/// non-streaming ingress is aggregated downstream in the proxy handler.
pub struct ResponsesEncoder;

// Fields that must NOT be copied blindly from extra into the egress body.
const SKIP_FROM_EXTRA: &[&str] = &["messages", "input", "instructions", "stream", "model"];

impl RequestEncoder for ResponsesEncoder {
    fn encode_request(&self, req: &AiRequest) -> Result<(Value, HeaderMap)> {
        let ingress = &req.meta.vendor.ingress;

        let mut instructions: Vec<String> = Vec::new();
        let mut input: Vec<Value> = Vec::new();

        for message in &req.messages {
            match message.role {
                Role::System => {
                    let text = message.content.to_text();
                    if !text.is_empty() {
                        instructions.push(text);
                    }
                }
                Role::User | Role::Assistant => {
                    let parts = encode_message_parts(message);
                    if !parts.is_empty() {
                        let role_str = match message.role {
                            Role::User => "user",
                            _ => "assistant",
                        };
                        input.push(serde_json::json!({
                            "type": "message",
                            "role": role_str,
                            "content": parts
                        }));
                    }
                    if let Some(tool_calls) = &message.tool_calls {
                        for tool_call in tool_calls {
                            input.push(serde_json::json!({
                                "type": "function_call",
                                "call_id": tool_call.id,
                                "name": tool_call.name,
                                "arguments": tool_call.arguments,
                            }));
                        }
                    }
                }
                Role::Tool => {
                    input.push(serde_json::json!({
                        "type": "function_call_output",
                        "call_id": message.tool_call_id.clone().unwrap_or_default(),
                        "output": message.content.to_text(),
                    }));
                }
            }
        }

        if input.is_empty() {
            anyhow::bail!("responses request requires at least one input item");
        }

        let instructions_value = if instructions.is_empty() {
            Value::String("You are a helpful assistant.".to_string())
        } else {
            Value::String(instructions.join("\n\n"))
        };

        // Determine `store` — default false unless the request explicitly set it.
        let store = ingress
            .get("store")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let mut body = serde_json::json!({
            "model": req.model,
            "store": store,
            "stream": true,
            "instructions": instructions_value,
            "input": input,
        });
        let obj = body.as_object_mut().unwrap();

        if let Some(t) = req.generation.temperature {
            obj.insert("temperature".into(), t.into());
        }
        if let Some(p) = req.generation.top_p {
            obj.insert("top_p".into(), p.into());
        }

        // ── Tools (function + built-in) ───────────────────────────────────────
        if let Some(ref tools) = req.tools {
            let tools_val: Vec<Value> = tools
                .iter()
                .map(|t| {
                    if t.name.starts_with("__builtin__") {
                        t.parameters.clone()
                    } else {
                        serde_json::json!({
                            "type": "function",
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.parameters,
                        })
                    }
                })
                .collect();
            obj.insert("tools".into(), Value::Array(tools_val));
        }
        if let Some(ref tc) = req.tool_choice {
            obj.insert("tool_choice".into(), tool_choice_to_value(tc));
        }

        for key in &[
            "background",
            "previous_response_id",
            "include",
            "truncation",
            "metadata",
            "text",
            "reasoning",
            "parallel_tool_calls",
            "service_tier",
            "user",
        ] {
            if let Some(v) = ingress.get(*key) {
                obj.entry(key.to_string()).or_insert_with(|| v.clone());
            }
        }

        // Passthrough remaining unknown extra fields.
        // Skip cross-protocol internal keys (e.g. __anthropic_*, __google_*)
        // that are only meaningful to their respective codecs.
        for (k, v) in ingress {
            if SKIP_FROM_EXTRA.contains(&k.as_str())
                || k.starts_with("__anthropic_")
                || k.starts_with("__google_")
            {
                continue;
            }
            obj.entry(k.clone()).or_insert_with(|| v.clone());
        }

        Ok((body, HeaderMap::new()))
    }

    fn egress_path(&self, _model: &str, _stream: bool) -> String {
        "/v1/responses".to_string()
    }
}

fn tool_choice_to_value(tc: &ToolChoice) -> Value {
    match tc {
        ToolChoice::Auto => Value::String("auto".into()),
        ToolChoice::None => Value::String("none".into()),
        ToolChoice::Required => Value::String("required".into()),
        ToolChoice::Named { name } => serde_json::json!({
            "type": "function",
            "function": {"name": name}
        }),
        ToolChoice::Raw(v) => v.clone(),
    }
}

/// Encode one message's content as Responses `content` parts.
///
/// Responses mirrors Chat's part list, so image blocks survive the transform
/// instead of being flattened by [`MessageContent::to_text`] (which keeps text
/// only). Assistant turns keep `output_text`; user turns use `input_text`.
fn encode_message_parts(message: &Message) -> Vec<Value> {
    let text_part_type = if message.role == Role::Assistant {
        "output_text"
    } else {
        "input_text"
    };

    match &message.content {
        MessageContent::Text(text) => {
            if text.is_empty() {
                Vec::new()
            } else {
                vec![serde_json::json!({"type": text_part_type, "text": text})]
            }
        }
        MessageContent::Blocks(blocks) => blocks
            .iter()
            .filter_map(|block| encode_content_block(block, text_part_type))
            .collect(),
    }
}

/// Encode a single IR block as a Responses content part.
///
/// Returns `None` for blocks already expressed elsewhere in the Responses
/// shape (assistant tool calls are emitted as `function_call` items, thinking
/// has no Responses counterpart) or for empty text, so callers never see an
/// empty part array.
fn encode_content_block(block: &ContentBlock, text_part_type: &str) -> Option<Value> {
    match block {
        ContentBlock::Text { text, .. } => (!text.is_empty())
            .then(|| serde_json::json!({"type": text_part_type, "text": text})),
        ContentBlock::Image { source, .. } => {
            let url = media_source_to_url(source);
            if url.trim().is_empty() {
                return None;
            }
            Some(serde_json::json!({"type": "input_image", "image_url": url}))
        }
        ContentBlock::Thinking { .. } | ContentBlock::RedactedThinking { .. } => None,
        other => {
            let text = other.as_text()?;
            (!text.is_empty()).then(|| serde_json::json!({"type": text_part_type, "text": text}))
        }
    }
}

/// Rebuild the Chat-style `data:` URL Responses expects for `input_image`.
fn media_source_to_url(source: &MediaSource) -> String {
    match source {
        MediaSource::Base64 { media_type, data } => {
            format!("data:{media_type};base64,{data}")
        }
        MediaSource::Url(url) => url.clone(),
        MediaSource::FileId { file_id, .. } => file_id.clone(),
    }
}
