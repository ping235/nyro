use serde_json::Value;
use uuid::Uuid;

use crate::protocol::ResponseEncoder;
use crate::protocol::ir::AiResponse;
use crate::protocol::ir::response::ResponseItem;

pub struct ResponsesResponseFormatter;

impl ResponseEncoder for ResponsesResponseFormatter {
    fn format_response(&self, resp: &AiResponse) -> Value {
        let resp_id = if resp.id.is_empty() {
            format!("resp_{}", Uuid::new_v4().simple())
        } else {
            resp.id.clone()
        };
        let msg_id = format!("msg_{}", Uuid::new_v4().simple());

        // Output items carry the same terminal status as the envelope; listing
        // them as `completed` under an `incomplete` response would contradict it.
        let (status, incomplete_details) = responses_status(resp);

        let mut output: Vec<Value> = Vec::new();
        let mut output_text = String::new();

        if let Some(items) = &resp.items {
            for item in items {
                match item {
                    ResponseItem::Thinking { text } => {
                        output.push(serde_json::json!({
                            "type": "reasoning",
                            "id": format!("rs_{}", Uuid::new_v4().simple()),
                            "summary": [{
                                "type": "summary_text",
                                "text": text
                            }]
                        }));
                    }
                    ResponseItem::FunctionCall {
                        call_id,
                        name,
                        arguments,
                    } => {
                        output.push(serde_json::json!({
                            "type": "function_call",
                            "id": format!("fc_{}", Uuid::new_v4().simple()),
                            "call_id": call_id,
                            "name": name,
                            "arguments": arguments,
                            "status": status
                        }));
                    }
                    ResponseItem::OutputText { text } => {
                        output_text.push_str(text);
                    }
                    _ => {}
                }
            }
        } else {
            if let Some(reasoning) = &resp.reasoning_content {
                output.push(serde_json::json!({
                    "type": "reasoning",
                    "id": format!("rs_{}", Uuid::new_v4().simple()),
                    "summary": [{
                        "type": "summary_text",
                        "text": reasoning
                    }]
                }));
            }
            for tc in &resp.tool_calls {
                output.push(serde_json::json!({
                    "type": "function_call",
                    "id": format!("fc_{}", Uuid::new_v4().simple()),
                    "call_id": tc.id,
                    "name": tc.name,
                    "arguments": tc.arguments,
                    "status": status
                }));
            }
            output_text.push_str(&resp.content);
        }

        if !output_text.is_empty() {
            output.push(serde_json::json!({
                "type": "message",
                "id": msg_id,
                "status": status,
                "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": output_text,
                    "annotations": []
                }]
            }));
        }

        let mut body = serde_json::json!({
            "id": resp_id,
            "object": "response",
            "status": status,
            "model": resp.model,
            "output": output,
            "output_text": output_text,
            "usage": {
                "input_tokens": resp.usage.prompt_tokens,
                "output_tokens": resp.usage.completion_tokens,
                "total_tokens": resp.usage.prompt_tokens + resp.usage.completion_tokens
            }
        });
        if let Some(details) = incomplete_details {
            // `incomplete_details` only belongs alongside `status: "incomplete"`.
            body["incomplete_details"] = details;
        }
        body
    }
}

/// Recover the Responses `status` (+ optional `incomplete_details`) from the IR.
///
/// The upstream status is not carried in the IR, so it is inferred from the
/// `stop_reason` the response parser already derived. Reporting a truncated
/// (`length`) or filtered response as `completed` told clients a partial answer
/// was whole; every other stop reason (`stop`, `tool_calls`, …) is a normal
/// completion.
fn responses_status(resp: &AiResponse) -> (&'static str, Option<Value>) {
    match resp.stop_reason.as_deref() {
        // `max_tokens` is the Anthropic spelling; the IR normalizes it to
        // `length`, but tolerate the raw vendor word so truncation is never
        // misreported as a complete answer.
        Some("length" | "max_tokens") => (
            "incomplete",
            Some(serde_json::json!({ "reason": "max_output_tokens" })),
        ),
        Some("content_filter") => (
            "incomplete",
            Some(serde_json::json!({ "reason": "content_filter" })),
        ),
        _ => ("completed", None),
    }
}
