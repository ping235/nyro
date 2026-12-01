//! Standard 7-step request/response pipeline shared by every
//! OpenAI-compatible vendor.
//!
//! # Usage
//!
//! Delegate `build_request` and `parse_response` to the free functions here:
//!
//! ```rust,ignore
//! use crate::provider::common::pipeline;
//!
//! async fn build_request(&self, req, ctx) -> Result<OutboundRequest> {
//!     pipeline::build_request(self, req, ctx).await
//! }
//! async fn parse_response(&self, resp, ctx) -> Result<AiResponse> {
//!     pipeline::parse_response(self, resp, ctx).await
//! }
//! ```

use reqwest::header::HeaderMap;

use crate::error::GatewayError;
use crate::provider::vendor::Vendor;

/// Standard `build_request` pipeline:
/// `pre_request → normalize_tool_results → pre_encode → codec_encode →
///  post_encode → auth_headers → build_url`.
pub async fn build_request<V>(
    vendor: &V,
    req: &mut crate::protocol::ir::AiRequest,
    ctx: &crate::provider::vendor::ProviderCtx<'_>,
) -> Result<crate::provider::outbound::OutboundRequest, GatewayError>
where
    V: crate::provider::vendor::Vendor,
{
    req.model = ctx.actual_model.to_string();

    let vendor_ctx = ctx.to_vendor_ctx();

    // 1. pre_request hook
    vendor
        .pre_request(&vendor_ctx, req, ctx.gw)
        .await
        .map_err(GatewayError::internal)?;

    // 2. normalize tool results
    crate::protocol::codec::tool_correlation::normalize_request_tool_results(req);

    // 3. pre_encode hook
    vendor
        .pre_encode(&vendor_ctx, req)
        .await
        .map_err(GatewayError::internal)?;

    // 4. codec encode
    let egress_handler = ctx.protocol.handler();
    ensure_image_supported(req, ctx)?;
    let encoder = egress_handler.make_request_encoder();
    let (mut body, mut extra_headers) = encoder
        .encode_request(req)
        .map_err(GatewayError::internal)?;

    // 5. post_encode hook
    vendor
        .post_encode(&vendor_ctx, &mut body, &mut extra_headers)
        .await
        .map_err(GatewayError::internal)?;

    // 5b. verify the encoded body still carries the client's image input.
    ensure_image_encoded(req, ctx, &body)?;

    // 6. auth headers
    //
    // OAuth drivers (codex, claude-code) stash their Bearer + provider-
    // specific headers in `RuntimeBinding.extra_headers` and ask the
    // dispatcher to skip the vendor's default `auth_headers` via
    // `ctx.disable_default_auth`. Skipping unconditionally would break
    // every API-key path; gating here keeps the OAuth invariant
    // ("no leaked empty x-api-key") in a single seam shared by every
    // openai-compatible adapter.
    let mut headers = if ctx.disable_default_auth {
        HeaderMap::new()
    } else {
        vendor.auth_headers(&vendor_ctx)
    };
    // Anthropic-protocol upstreams require `x-api-key` instead of
    // `Authorization: Bearer`. Most OpenAI-compatible vendors blindly emit
    // Bearer; rewrite here so any vendor with a declared anthropic endpoint
    // works out of the box.
    //
    // Skipped under `disable_default_auth`: when an OAuth driver owns auth
    // (claude-code uses `Bearer <oauth_token>` + `anthropic-beta=
    // oauth-2025-04-20`), `ctx.api_key` is the OAuth Bearer token, NOT a
    // real Anthropic API key. Rewriting it here would forward the Bearer
    // as a fake `x-api-key` and break the OAuth handshake.
    if !ctx.disable_default_auth
        && ctx.protocol.protocol == crate::protocol::ids::Protocol::AnthropicMessages
        && !headers.contains_key("x-api-key")
    {
        headers.remove(reqwest::header::AUTHORIZATION);
        if let Ok(v) = reqwest::header::HeaderValue::from_str(ctx.api_key) {
            headers.insert("x-api-key", v);
        }
    }
    headers.extend(extra_headers);

    // 7. build URL
    let egress_path = encoder.egress_path(ctx.actual_model, req.stream.enabled);
    let url = vendor.build_url(&vendor_ctx, ctx.egress_base_url, &egress_path);

    Ok(crate::provider::outbound::OutboundRequest { url, headers, body })
}

/// What to do when a request carries images and the egress endpoint declares
/// no vision support.
#[derive(Debug, PartialEq, Eq)]
enum ImageDropVerdict {
    /// Nothing to protect: no image, or the endpoint accepts images.
    Allow,
    /// Tool-result images only — handled per protocol, so report but continue.
    Warn,
    /// A directly attached image would vanish; reject the request.
    Reject,
}

/// Decide the verdict for `req` against an egress endpoint's vision support.
///
/// Kept pure so every branch is directly testable; [`ensure_image_supported`]
/// only maps the verdict onto logging and errors.
fn image_drop_verdict(req: &crate::protocol::ir::AiRequest, multimodal: bool) -> ImageDropVerdict {
    if !req.carries_image() || multimodal {
        return ImageDropVerdict::Allow;
    }
    if req.has_direct_image() {
        ImageDropVerdict::Reject
    } else {
        ImageDropVerdict::Warn
    }
}

/// Reject a request whose directly attached image the egress endpoint cannot
/// represent.
///
/// Cross-protocol encoders that lack image support flatten content through
/// `MessageContent::to_text()`, which drops every non-text block. The upstream
/// model then answers normally but reports that no image was attached — a
/// silent failure the client cannot diagnose. Fail loudly instead: the request
/// ends as `422 NYRO_PROTOCOL_LOSSY_REJECTED` naming the dropped field.
///
/// Tool-result images are reported but not rejected: they are not the client's
/// own attachment and some encoders inline them as a JSON payload.
fn ensure_image_supported(
    req: &crate::protocol::ir::AiRequest,
    ctx: &crate::provider::vendor::ProviderCtx<'_>,
) -> Result<(), GatewayError> {
    let multimodal = ctx.protocol.handler().capabilities().multimodal;
    match image_drop_verdict(req, multimodal) {
        ImageDropVerdict::Allow => Ok(()),
        ImageDropVerdict::Warn => {
            tracing::warn!(
                egress = %ctx.protocol,
                model = %req.model,
                "egress endpoint declares no vision support; tool-result images may be inlined as text"
            );
            Ok(())
        }
        ImageDropVerdict::Reject => Err(GatewayError::ProtocolLossyRejected {
            lost: vec!["messages[].content[].image".to_string()],
        }),
    }
}

/// Verify the encoded body still contains the image the caller attached.
///
/// [`ensure_image_supported`] catches endpoints that declare no vision support.
/// This second check covers the sharper case: an endpoint advertising
/// `multimodal` whose encoder still flattens content. It runs on the finished
/// body so it also sees vendor `post_encode` rewrites.
fn ensure_image_encoded(
    req: &crate::protocol::ir::AiRequest,
    ctx: &crate::provider::vendor::ProviderCtx<'_>,
    body: &serde_json::Value,
) -> Result<(), GatewayError> {
    if !req.has_direct_image() || body_has_image(body) {
        return Ok(());
    }
    tracing::warn!(
        egress = %ctx.protocol,
        model = %req.model,
        "encoded request body lost the client's image input"
    );
    Err(GatewayError::ProtocolLossyRejected {
        lost: vec!["messages[].content[].image".to_string()],
    })
}

/// Whether an encoded wire body carries any image part.
///
/// Each protocol spells images differently, so both the discriminator and the
/// payload key are inspected: Chat/Responses use `{"type": "image_url" |
/// "input_image"}`, Anthropic uses `{"type": "image", "source": …}` and Gemini
/// has no discriminator at all, only `inlineData` / `fileData`.
fn body_has_image(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Array(items) => items.iter().any(body_has_image),
        serde_json::Value::Object(map) => {
            let is_image_part = map
                .get("type")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|t| matches!(t, "image" | "input_image" | "image_url"))
                || map.contains_key("inlineData")
                || map.contains_key("fileData");
            is_image_part || map.values().any(body_has_image)
        }
        _ => false,
    }
}

/// Standard `parse_response` pipeline:/// `pre_parse → codec_parse → reasoning_normalization → post_parse`.
pub async fn parse_response<V>(
    vendor: &V,
    resp: crate::provider::inbound::InboundResponse,
    ctx: &crate::provider::vendor::ProviderCtx<'_>,
) -> Result<crate::protocol::ir::AiResponse, GatewayError>
where
    V: crate::provider::vendor::Vendor,
{
    let vendor_ctx = ctx.to_vendor_ctx();
    let mut body = resp.body;

    // 1. pre_parse hook
    vendor
        .pre_parse(&vendor_ctx, &mut body)
        .await
        .map_err(GatewayError::internal)?;

    // 2. codec parse
    let egress_handler = ctx.protocol.handler();
    let parser = egress_handler.make_response_decoder();
    let mut ai_resp = parser
        .parse_response(body)
        .map_err(GatewayError::internal)?;

    // 3. reasoning normalization
    crate::protocol::codec::reasoning::normalize_response_reasoning(&mut ai_resp);

    // 4. post_parse hook
    vendor
        .post_parse(&vendor_ctx, &mut ai_resp)
        .await
        .map_err(GatewayError::internal)?;

    Ok(ai_resp)
}

/// PassThrough request builder: skips the IR codec entirely.
///
/// Used when [`crate::proxy::planner::ProtocolMode::Native`] is in effect
/// (ingress == egress) and the vendor declares no request mutations via
/// [`Vendor::declared_request_mutations`]. Only auth headers and the egress
/// URL are computed; the client body is forwarded verbatim. `is_stream` must
/// come from the decoded ingress request, not just a raw body field: native
/// Gemini expresses streaming in the URL action (`:streamGenerateContent`)
/// rather than a JSON `stream` property.
pub async fn passthrough_run(
    vendor: &dyn Vendor,
    mut raw_body: serde_json::Value,
    ctx: &crate::provider::vendor::ProviderCtx<'_>,
    is_stream: bool,
) -> Result<crate::provider::outbound::OutboundRequest, GatewayError> {
    // Replace the model field with the route-configured actual model so the
    // upstream receives the real model name, not the client's virtual alias.
    if let Some(obj) = raw_body.as_object_mut() {
        obj.insert(
            "model".to_string(),
            serde_json::Value::String(ctx.actual_model.to_string()),
        );
    }

    let vendor_ctx = ctx.to_vendor_ctx();

    let mut headers = if ctx.disable_default_auth {
        HeaderMap::new()
    } else {
        vendor.auth_headers(&vendor_ctx)
    };

    // Anthropic-family egress: rewrite Bearer → x-api-key (mirrors build_request).
    if !ctx.disable_default_auth
        && ctx.protocol.protocol == crate::protocol::ids::Protocol::AnthropicMessages
        && !headers.contains_key("x-api-key")
    {
        headers.remove(reqwest::header::AUTHORIZATION);
        if let Ok(v) = reqwest::header::HeaderValue::from_str(ctx.api_key) {
            headers.insert("x-api-key", v);
        }
    }

    let egress_path = ctx
        .protocol
        .handler()
        .make_request_encoder()
        .egress_path(ctx.actual_model, is_stream);
    let url = vendor.build_url(&vendor_ctx, ctx.egress_base_url, &egress_path);

    Ok(crate::provider::outbound::OutboundRequest {
        url,
        headers,
        body: raw_body,
    })
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    //! Tests cover the `disable_default_auth` gate inside `build_request`.
    //! When `ProviderCtx.disable_default_auth` is set, the vendor's default
    //! `auth_headers` AND the Anthropic-egress `Authorization → x-api-key`
    //! rewrite MUST be suppressed. Both directions are pinned so a future
    //! refactor that flips a gate fails loudly.
    use super::*;
    use crate::Gateway;
    use crate::GatewayConfig;
    use crate::db::models::Provider;
    use crate::error::GatewayError;
    use crate::protocol::ids::{
        ANTHROPIC_MESSAGES_2023_06_01, GOOGLE_GEMINI_GENERATE_CONTENT_V1BETA,
        OPENAI_COMPATIBLE_CHAT_COMPLETIONS_V1, ProtocolId,
    };
    use crate::protocol::ir::{AiRequest, AiResponse};
    use crate::provider::inbound::InboundResponse;
    use crate::provider::outbound::OutboundRequest;
    use crate::provider::registry::VendorScope;
    use crate::provider::vendor::{ProviderCtx, Vendor};
    use crate::provider::vendor_ext::VendorCtx;
    use async_trait::async_trait;
    use reqwest::header::HeaderMap as ExtHeaderMap;
    use serde_json::Value;
    use uuid::Uuid;

    /// Stand-in vendor: injects `x-api-key: <ctx.api_key>`, mirroring
    /// how `AnthropicVendor::auth_headers` behaves.
    struct FakeApiKeyVendor;

    #[async_trait]
    impl Vendor for FakeApiKeyVendor {
        fn scope(&self) -> VendorScope {
            VendorScope::Vendor {
                vendor_id: "fake-test",
            }
        }
        fn auth_headers(&self, ctx: &VendorCtx<'_>) -> ExtHeaderMap {
            let mut h = ExtHeaderMap::new();
            if !ctx.api_key.is_empty() {
                h.insert(
                    "x-api-key",
                    reqwest::header::HeaderValue::from_str(ctx.api_key).unwrap(),
                );
            }
            h
        }
        fn vendor_id(&self) -> &'static str {
            "fake-test"
        }
        fn supported_protocols(&self) -> &'static [ProtocolId] {
            &[OPENAI_COMPATIBLE_CHAT_COMPLETIONS_V1]
        }
        async fn build_request(
            &self,
            _req: &mut AiRequest,
            _ctx: &ProviderCtx<'_>,
        ) -> Result<OutboundRequest, GatewayError> {
            unreachable!()
        }
        async fn parse_response(
            &self,
            _resp: InboundResponse,
            _ctx: &ProviderCtx<'_>,
        ) -> Result<AiResponse, GatewayError> {
            unreachable!()
        }
        fn map_error(&self, status: u16, _body: Value) -> GatewayError {
            GatewayError::upstream_status("fake-test", status, None)
        }
    }

    /// Emits `Authorization: Bearer <ctx.api_key>`, mirroring OpenAI-compat
    /// vendors. PR #105's rewrite turns this into `x-api-key` on Anthropic egress.
    struct FakeBearerVendor;

    #[async_trait]
    impl Vendor for FakeBearerVendor {
        fn scope(&self) -> VendorScope {
            VendorScope::Vendor {
                vendor_id: "fake-bearer",
            }
        }
        fn auth_headers(&self, ctx: &VendorCtx<'_>) -> ExtHeaderMap {
            let mut h = ExtHeaderMap::new();
            if !ctx.api_key.is_empty() {
                h.insert(
                    reqwest::header::AUTHORIZATION,
                    reqwest::header::HeaderValue::from_str(&format!("Bearer {}", ctx.api_key))
                        .unwrap(),
                );
            }
            h
        }
        fn vendor_id(&self) -> &'static str {
            "fake-bearer"
        }
        fn supported_protocols(&self) -> &'static [ProtocolId] {
            &[OPENAI_COMPATIBLE_CHAT_COMPLETIONS_V1]
        }
        async fn build_request(
            &self,
            _req: &mut AiRequest,
            _ctx: &ProviderCtx<'_>,
        ) -> Result<OutboundRequest, GatewayError> {
            unreachable!()
        }
        async fn parse_response(
            &self,
            _resp: InboundResponse,
            _ctx: &ProviderCtx<'_>,
        ) -> Result<AiResponse, GatewayError> {
            unreachable!()
        }
        fn map_error(&self, status: u16, _body: Value) -> GatewayError {
            GatewayError::upstream_status("fake-bearer", status, None)
        }
    }

    fn provider_with_api_key(api_key: &str) -> Provider {
        Provider {
            id: "p".into(),
            name: "p".into(),
            vendor: Some("fake-test".into()),
            protocol: "openai".into(),
            base_url: "https://upstream.local".into(),
            preset_key: Some("fake-test".into()),
            channel: Some("default".into()),
            models_source: None,
            static_models: None,
            api_key: api_key.into(),
            auth_mode: "apikey".into(),
            use_proxy: false,
            last_test_success: None,
            last_test_at: None,
            is_enabled: true,
            created_at: String::new(),
            updated_at: String::new(),
        }
    }

    fn minimal_chat_request() -> AiRequest {
        use crate::protocol::ir::{Message, MessageContent, Role};
        let messages = vec![Message {
            role: Role::User,
            content: MessageContent::Text("ping".into()),
            tool_calls: None,
            tool_call_id: None,
            meta: None,
        }];
        let mut req = AiRequest::new("ignored-by-actual-model", messages);
        req.meta.source_protocol = Some(OPENAI_COMPATIBLE_CHAT_COMPLETIONS_V1);
        req
    }

    async fn build_test_gateway() -> Gateway {
        let config = GatewayConfig {
            data_dir: std::env::temp_dir().join(format!("nyro-pipeline-test-{}", Uuid::new_v4())),
            ..Default::default()
        };
        let (gw, _log_rx) = Gateway::new(config).await.expect("gateway init");
        gw
    }

    #[tokio::test]
    async fn build_request_suppresses_default_auth_when_oauth_owns_it() {
        let gw = build_test_gateway().await;
        let provider = provider_with_api_key("would-leak-if-bypassed");
        let mut req = minimal_chat_request();
        let ctx = ProviderCtx {
            provider: &provider,
            protocol: OPENAI_COMPATIBLE_CHAT_COMPLETIONS_V1,
            egress_base_url: "https://upstream.local",
            api_key: &provider.api_key,
            actual_model: "gpt-test",
            credential: None,
            gw: &gw,
            disable_default_auth: true,
        };
        let out = build_request(&FakeApiKeyVendor, &mut req, &ctx)
            .await
            .expect("build_request succeeds");
        assert!(
            out.headers.get("x-api-key").is_none(),
            "OAuth provider must not emit fallback x-api-key, got: {:?}",
            out.headers.get("x-api-key"),
        );
    }

    #[tokio::test]
    async fn build_request_keeps_default_auth_when_no_oauth() {
        let gw = build_test_gateway().await;
        let provider = provider_with_api_key("apikey-abc");
        let mut req = minimal_chat_request();
        let ctx = ProviderCtx {
            provider: &provider,
            protocol: OPENAI_COMPATIBLE_CHAT_COMPLETIONS_V1,
            egress_base_url: "https://upstream.local",
            api_key: &provider.api_key,
            actual_model: "gpt-test",
            credential: None,
            gw: &gw,
            disable_default_auth: false,
        };
        let out = build_request(&FakeApiKeyVendor, &mut req, &ctx)
            .await
            .expect("build_request succeeds");
        assert_eq!(
            out.headers.get("x-api-key").and_then(|v| v.to_str().ok()),
            Some("apikey-abc"),
            "API-key path must still propagate x-api-key to upstream",
        );
    }

    /// Pins the interaction: when an OAuth driver owns auth
    /// (`disable_default_auth=true`) AND the egress family is Anthropic, the
    /// `Authorization → x-api-key` rewrite must NOT fire.
    #[tokio::test]
    async fn build_request_does_not_rewrite_oauth_bearer_to_xapikey_on_anthropic_egress() {
        let gw = build_test_gateway().await;
        let provider = provider_with_api_key("");
        let mut req = minimal_chat_request();
        let ctx = ProviderCtx {
            provider: &provider,
            protocol: ANTHROPIC_MESSAGES_2023_06_01,
            egress_base_url: "https://api.anthropic.com",
            api_key: "oauth_bearer_token_should_not_become_xapikey",
            actual_model: "claude-sonnet-4-6",
            credential: None,
            gw: &gw,
            disable_default_auth: true,
        };
        let out = build_request(&FakeBearerVendor, &mut req, &ctx)
            .await
            .expect("build_request succeeds");
        assert!(
            out.headers.get("x-api-key").is_none(),
            "OAuth Bearer must not be rewritten as x-api-key, got: {:?}",
            out.headers.get("x-api-key"),
        );
        assert!(
            out.headers.get(reqwest::header::AUTHORIZATION).is_none(),
            "default Authorization must be suppressed under disable_default_auth too, got: {:?}",
            out.headers.get(reqwest::header::AUTHORIZATION),
        );
    }

    /// Mirror of #105's main use case: API-key-mode OpenAI-compat vendor
    /// hitting Anthropic egress — the rewrite block MUST fire and turn
    /// `Authorization: Bearer` into `x-api-key`.
    #[tokio::test]
    async fn build_request_rewrites_bearer_to_xapikey_on_anthropic_egress_for_apikey_path() {
        let gw = build_test_gateway().await;
        let provider = provider_with_api_key("real-anthropic-key");
        let mut req = minimal_chat_request();
        let ctx = ProviderCtx {
            provider: &provider,
            protocol: ANTHROPIC_MESSAGES_2023_06_01,
            egress_base_url: "https://api.anthropic.com",
            api_key: &provider.api_key,
            actual_model: "claude-sonnet-4-6",
            credential: None,
            gw: &gw,
            disable_default_auth: false,
        };
        let out = build_request(&FakeBearerVendor, &mut req, &ctx)
            .await
            .expect("build_request succeeds");
        assert_eq!(
            out.headers.get("x-api-key").and_then(|v| v.to_str().ok()),
            Some("real-anthropic-key"),
            "API-key path on Anthropic egress must produce x-api-key",
        );
        assert!(
            out.headers.get(reqwest::header::AUTHORIZATION).is_none(),
            "Authorization must be removed once x-api-key is set",
        );
    }

    #[tokio::test]
    async fn passthrough_native_gemini_stream_uses_stream_generate_content_path() {
        let gw = build_test_gateway().await;
        let provider = provider_with_api_key("gemini-key");
        let ctx = ProviderCtx {
            provider: &provider,
            protocol: GOOGLE_GEMINI_GENERATE_CONTENT_V1BETA,
            egress_base_url: "https://gemini-proxy.local",
            api_key: &provider.api_key,
            actual_model: "gemini-2.5-flash",
            credential: None,
            gw: &gw,
            disable_default_auth: false,
        };

        let out = passthrough_run(
            &FakeApiKeyVendor,
            serde_json::json!({ "contents": [{ "parts": [{ "text": "ping" }] }] }),
            &ctx,
            true,
        )
        .await
        .expect("passthrough succeeds");

        assert_eq!(
            out.url,
            "https://gemini-proxy.local/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse",
            "Gemini stream passthrough selects streaming from the URL action, not a body stream flag",
        );
    }

    // ── Image fidelity guards ────────────────────────────────────────────────

    fn chat_request_with_image() -> AiRequest {
        use crate::protocol::ir::{ContentBlock, MediaSource, Message, MessageContent, Role};
        let messages = vec![Message {
            role: Role::User,
            content: MessageContent::Blocks(vec![
                ContentBlock::Text {
                    text: "describe this".into(),
                    cache_control: None,
                },
                ContentBlock::Image {
                    source: MediaSource::Base64 {
                        media_type: "image/png".into(),
                        data: "iVBORw0KGgo=".into(),
                    },
                    cache_control: None,
                },
            ]),
            tool_calls: None,
            tool_call_id: None,
            meta: None,
        }];
        let mut req = AiRequest::new("ignored-by-actual-model", messages);
        req.meta.source_protocol = Some(OPENAI_COMPATIBLE_CHAT_COMPLETIONS_V1);
        req
    }

    /// The body guard is the safety net behind `ensure_image_supported`: a body
    /// that lost the image must be rejected, not forwarded as text.
    #[test]
    fn body_has_image_detects_every_protocol_spelling() {
        let chat = serde_json::json!({
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}
            ]}]
        });
        let responses = serde_json::json!({
            "input": [{"content": [{"type": "input_image", "image_url": "data:image/png;base64,AA"}]}]
        });
        let anthropic = serde_json::json!({
            "messages": [{"content": [{"type": "image", "source": {"type": "base64"}}]}]
        });
        let gemini = serde_json::json!({
            "contents": [{"parts": [{"inlineData": {"mimeType": "image/png", "data": "AA"}}]}]
        });

        assert!(body_has_image(&chat), "chat image_url must be detected");
        assert!(body_has_image(&responses), "responses input_image must be detected");
        assert!(body_has_image(&anthropic), "anthropic image must be detected");
        assert!(body_has_image(&gemini), "gemini inlineData must be detected");

        let text_only = serde_json::json!({"messages": [{"content": "hello"}]});
        assert!(!body_has_image(&text_only), "text-only bodies are not images");
    }

    #[test]
    fn request_carries_image_reports_user_image_and_tool_result_image() {
        use crate::protocol::ir::{ContentBlock, Message, MessageContent, Role};

        assert!(
            chat_request_with_image().carries_image(),
            "a user image block must be detected"
        );

        let mut tool_req = minimal_chat_request();
        tool_req.messages.push(Message {
            role: Role::Tool,
            content: MessageContent::Blocks(vec![ContentBlock::ToolResult {
                tool_use_id: "call_1".into(),
                content: serde_json::json!([
                    {"type": "image", "source": {"type": "base64", "data": "AA"}}
                ]),
                is_error: None,
                cache_control: None,
            }]),
            tool_calls: None,
            tool_call_id: Some("call_1".into()),
            meta: None,
        });
        assert!(
            tool_req.carries_image(),
            "an image nested in a tool result must be detected"
        );

        assert!(
            !minimal_chat_request().carries_image(),
            "text-only requests carry no image"
        );
        assert!(
            !minimal_chat_request().carries_image(),
            "an empty text block list carries no image"
        );
    }

    #[test]
    fn image_drop_verdict_rejects_only_lost_direct_images() {
        use crate::protocol::ir::{ContentBlock, Message, MessageContent, Role};

        let with_image = chat_request_with_image();
        assert_eq!(
            image_drop_verdict(&with_image, false),
            ImageDropVerdict::Reject,
            "a direct image on a non-vision endpoint must be rejected"
        );
        assert_eq!(
            image_drop_verdict(&with_image, true),
            ImageDropVerdict::Allow,
            "a vision endpoint may receive the image"
        );

        let text_only = minimal_chat_request();
        assert_eq!(
            image_drop_verdict(&text_only, false),
            ImageDropVerdict::Allow,
            "text-only requests never trip the guard"
        );

        // Tool-result images survive as an inlined JSON payload on some
        // encoders, so they warn instead of failing the client's request.
        let mut tool_req = minimal_chat_request();
        tool_req.messages.push(Message {
            role: Role::Tool,
            content: MessageContent::Blocks(vec![ContentBlock::ToolResult {
                tool_use_id: "call_1".into(),
                content: serde_json::json!([
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}
                ]),
                is_error: None,
                cache_control: None,
            }]),
            tool_calls: None,
            tool_call_id: Some("call_1".into()),
            meta: None,
        });
        assert_eq!(
            image_drop_verdict(&tool_req, false),
            ImageDropVerdict::Warn,
            "tool-result images warn rather than reject"
        );
    }

    /// End-to-end: a Chat request with an image that egresses to Responses must
    /// keep the image (guarded above) instead of reaching the model as text.
    #[tokio::test]
    async fn build_request_keeps_image_on_responses_egress() {
        use crate::protocol::ids::OPENAI_RESPONSES_V1;

        let gw = build_test_gateway().await;
        let provider = provider_with_api_key("k");
        let mut req = chat_request_with_image();
        let ctx = ProviderCtx {
            provider: &provider,
            protocol: OPENAI_RESPONSES_V1,
            egress_base_url: "https://upstream.local",
            api_key: &provider.api_key,
            actual_model: "gpt-test",
            credential: None,
            gw: &gw,
            disable_default_auth: false,
        };

        let out = build_request(&FakeBearerVendor, &mut req, &ctx)
            .await
            .expect("image must survive chat → responses");
        assert!(
            body_has_image(&out.body),
            "upstream body lost the image: {}",
            out.body
        );
    }
}
