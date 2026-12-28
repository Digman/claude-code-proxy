pub mod auth;
pub mod chat_completions;
pub mod client;
pub mod compaction;
pub mod continuation;
pub mod count_tokens;
pub(crate) mod events;
pub mod images;
pub mod native;
pub mod request_summary;
mod reset_credits;
pub mod search;
pub mod transcription;
pub mod translate;
pub mod websocket;

pub use self::reset_credits::refresh_codex_reset_credits;
pub use self::websocket::maintain_codex_websocket_pool;

use async_trait::async_trait;
use axum::Json;
use axum::body::Body;
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::anthropic::error::json_error;
use crate::anthropic::schema::{CountTokensResponse, MessagesRequest};
use crate::anthropic::sse::parse_sse_events;
use crate::config;
use crate::logging::create_logger;
use crate::monitor::usage_from_anthropic_sse;
use crate::provider::{CliHandlers, Provider, RequestContext, ResponseOutcome};
use crate::registry;
use crate::request_identity::ConversationIdentity;
use crate::retry::{compute_backoff_delay, sleep};

use self::auth::browser_login::run_browser_login;
use self::auth::device::DeviceAuthClient;
use self::auth::manager::CodexAuthManager;
use self::auth::token_store::file_store;
use self::client::CodexHttpClient;
use self::compaction::{
    CompactionAttempt, CompactionError, abort_compaction_attempt, activate_compaction,
    apply_compaction_replay, begin_compaction, request_compaction, store_compaction,
};
use self::continuation::{
    ContinuationReservation, abort_continuation_for_owner, continuation_candidate_for_owner,
    record_continuation_for_owner,
};
use self::count_tokens::count_translated_tokens;
use self::translate::accumulate::accumulate_response_with_traffic;
use self::translate::live_stream::LiveStreamTranslator;
use self::translate::model_allowlist::{
    assert_allowed_model, full_lane_web_search_model, resolve_model_request_with_config_override,
    uses_responses_lite,
};
use self::translate::reducer::finish_metadata_from_upstream;
use self::translate::request::{
    TranslateOptions, has_hosted_web_search, is_compact_messages_request, translate_request,
};

const MAX_RETRYABLE_LIVE_STREAM_RETRIES: u32 = 10;
const MAX_RESPONSE_TIMEOUT_RETRIES: u32 = 1;
/// One corrective retry preserves transient recovery without multiplying subscription usage.
const MAX_EMPTY_COMPLETION_RETRIES: u32 = 1;
const EMPTY_CODEX_COMPLETION_DETAIL: &str = "empty_codex_completion";
const LIVE_STREAM_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(15);
use self::translate::stream::translate_stream_bytes_with_traffic;

// ---------------------------------------------------------------------------
// Provider
// ---------------------------------------------------------------------------

pub(crate) fn clear_session_compaction(session_id: &str) {
    compaction::clear_compaction(session_id);
}

pub struct CodexProvider {
    client: Arc<CodexHttpClient>,
}

impl Default for CodexProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl CodexProvider {
    pub fn new() -> Self {
        Self {
            client: Arc::new(CodexHttpClient::new()),
        }
    }
}

impl CodexProvider {
    async fn handle_messages_inner(
        &self,
        body: MessagesRequest,
        ctx: RequestContext,
        conversation_identity: Option<ConversationIdentity>,
    ) -> Response {
        let message_id = format!("msg_{}", uuid::Uuid::new_v4().to_string().replace('-', ""));
        let want_stream = body.stream;
        let model = body.model.as_deref().unwrap_or("gpt-5.6-sol");

        let mut resolved =
            resolve_model_request_with_config_override(model, !body.bypass_provider_model_override);
        if let Err(e) = assert_allowed_model(&resolved.model) {
            return json_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!(
                    "Model \"{model}\" resolves to unsupported model \"{}\"",
                    e.model
                ),
            );
        }
        if search::is_standalone_search_request(&body) {
            if let Some(monitor) = ctx.monitor.as_ref() {
                monitor.model_resolved(&ctx.req_id, &resolved.model);
            }
            let (search_request, query) = match search::build_search_request(
                &body,
                &resolved.model,
                ctx.session_id.as_deref(),
            ) {
                Ok(request) => request,
                Err(error) => {
                    return json_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        error.to_string(),
                    );
                }
            };
            let log = create_logger("codex");
            let started_at = Instant::now();
            log.info(
                "codex_standalone_search_started",
                Some(serde_json::Map::from_iter([
                    ("reqId".to_string(), serde_json::json!(&ctx.req_id)),
                    ("model".to_string(), serde_json::json!(&resolved.model)),
                    ("stream".to_string(), serde_json::json!(want_stream)),
                ])),
            );
            if let Some(monitor) = ctx.monitor.as_ref() {
                monitor.upstream_started(&ctx.req_id);
            }
            let search_response = match self.client.post_search(&search_request, &ctx).await {
                Ok(response) => response,
                Err(error) => {
                    log.warn(
                        "codex_standalone_search_failed",
                        Some(serde_json::Map::from_iter([
                            ("reqId".to_string(), serde_json::json!(&ctx.req_id)),
                            ("model".to_string(), serde_json::json!(&resolved.model)),
                            ("status".to_string(), serde_json::json!(error.status)),
                            (
                                "ms".to_string(),
                                serde_json::json!(started_at.elapsed().as_millis()),
                            ),
                        ])),
                    );
                    return map_codex_error_to_response(&error);
                }
            };
            log.info(
                "codex_standalone_search_completed",
                Some(serde_json::Map::from_iter([
                    ("reqId".to_string(), serde_json::json!(&ctx.req_id)),
                    ("model".to_string(), serde_json::json!(&resolved.model)),
                    (
                        "resultCount".to_string(),
                        serde_json::json!(search_response.results.as_ref().map(Vec::len)),
                    ),
                    (
                        "ms".to_string(),
                        serde_json::json!(started_at.elapsed().as_millis()),
                    ),
                ])),
            );
            let input_tokens = search::search_request_input_tokens(&search_request);
            let output_tokens = search::search_response_output_tokens(&search_response);
            if let Some(monitor) = ctx.monitor.as_ref() {
                monitor.usage_updated(&ctx.req_id, Some(input_tokens), Some(output_tokens));
            }
            return search::anthropic_search_response(
                &search_response,
                &query,
                &message_id,
                model,
                want_stream,
                input_tokens,
                ctx.traffic.as_deref(),
            );
        }
        let use_responses_lite = apply_model_lane_for_request(&mut resolved.model, &body);
        if let Some(monitor) = ctx.monitor.as_ref() {
            monitor.model_resolved(&ctx.req_id, &resolved.model);
        }

        let mut translated = match translate_request(
            &body,
            TranslateOptions {
                session_id: ctx.session_id.clone(),
                service_tier: resolved.service_tier.clone(),
                model: resolved.model.clone(),
                use_responses_lite,
            },
        ) {
            Ok(t) => t,
            Err(e) => {
                return json_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    e.to_string(),
                );
            }
        };

        let compact_boundary = is_compact_messages_request(&body);
        let successful_tool_result_tail = tail_is_all_successful_tool_results(&body);
        let server_compaction_enabled = config::codex_server_compaction();
        let mut compaction_attempt = None;
        if !server_compaction_enabled && let Some(session_id) = ctx.session_id.as_deref() {
            compaction::clear_compaction(session_id);
        }
        if server_compaction_enabled
            && compact_boundary
            && let Some(session_id) = ctx.session_id.as_deref()
        {
            let attempt = begin_compaction(session_id, &translated.model);
            compaction_attempt = Some(attempt);
            log_compaction_event(
                "server_compaction_triggered",
                &ctx,
                translated.input.len(),
                None,
            );
            if let Some(monitor) = ctx.monitor.as_ref() {
                monitor.compaction_started(&ctx.req_id);
            }
            let mut compaction_ctx = ctx.clone();
            compaction_ctx.monitor = None;
            match request_compaction(self.client.as_ref(), &translated, &compaction_ctx).await {
                Ok(native_history) => {
                    if store_compaction(session_id, attempt, native_history) {
                        log_compaction_event(
                            "server_compaction_completed",
                            &ctx,
                            translated.input.len(),
                            None,
                        );
                    } else {
                        log_compaction_event(
                            "server_compaction_failed",
                            &ctx,
                            translated.input.len(),
                            Some("compaction state was superseded or exceeded the in-memory limit"),
                        );
                    }
                }
                Err(CompactionError::Upstream(error)) if error.usage_limit.is_some() => {
                    abort_compaction_attempt(Some(session_id), Some(attempt));
                    log_compaction_event(
                        "server_compaction_failed",
                        &ctx,
                        translated.input.len(),
                        Some(&error.to_string()),
                    );
                    return map_codex_error_to_response(&error);
                }
                Err(error) => {
                    abort_compaction_attempt(Some(session_id), Some(attempt));
                    log_compaction_event(
                        "server_compaction_failed",
                        &ctx,
                        translated.input.len(),
                        Some(&error.to_string()),
                    );
                }
            }
        } else if server_compaction_enabled
            && !compact_boundary
            && let Some(replay) = apply_compaction_replay(ctx.session_id.as_deref(), &translated)
        {
            translated = replay.request;
            compaction_attempt = Some(replay.attempt);
        }

        // Check continuation
        let previous_response_id_enabled = config::codex_previous_response_id();
        let continuation = continuation_candidate_for_owner(
            conversation_identity.as_ref(),
            &translated,
            previous_response_id_enabled,
        );
        let turn_id = continuation.turn_id();
        let configured_transport = config::codex_transport();
        let transport = configured_transport.as_str();
        let upstream_started_at = Instant::now();
        let log = create_logger("codex");
        let req_id = ctx.req_id.clone();
        let mut upstream_request_fields = serde_json::Map::from_iter([
            ("reqId".to_string(), serde_json::json!(&req_id)),
            ("transport".to_string(), serde_json::json!(transport)),
            ("model".to_string(), serde_json::json!(&resolved.model)),
            ("stream".to_string(), serde_json::json!(want_stream)),
            (
                "responsesLite".to_string(),
                serde_json::json!(use_responses_lite),
            ),
            (
                "previousResponseIdEnabled".to_string(),
                serde_json::json!(previous_response_id_enabled),
            ),
            (
                "hasPreviousResponseId".to_string(),
                serde_json::json!(continuation.candidate().previous_response_id.is_some()),
            ),
            (
                "inputDeltaCount".to_string(),
                serde_json::json!(continuation.candidate().input_delta.as_ref().map(Vec::len)),
            ),
            (
                "continuationDisabledReason".to_string(),
                serde_json::json!(continuation.candidate().disabled_reason.as_deref()),
            ),
            (
                "fullInputCount".to_string(),
                serde_json::json!(translated.input.len()),
            ),
            (
                "effectiveInputCount".to_string(),
                serde_json::json!(
                    continuation
                        .candidate()
                        .input_delta
                        .as_ref()
                        .map_or(translated.input.len(), Vec::len)
                ),
            ),
            ("turnId".to_string(), serde_json::json!(turn_id)),
        ]);
        if let Some(mismatch) = continuation.mismatch() {
            upstream_request_fields.insert(
                "continuationMismatch".to_string(),
                continuation_mismatch_log_value(mismatch),
            );
        }
        log.info(
            "codex_upstream_request_started",
            Some(upstream_request_fields),
        );

        // Post to upstream with continuation
        let client = self.client.clone();
        if let Some(monitor) = ctx.monitor.as_ref() {
            monitor.upstream_started(&ctx.req_id);
        }
        if want_stream {
            let stream_request = translated.clone();
            let response = live_stream_response(
                client,
                message_id,
                model,
                ctx,
                stream_request,
                continuation,
                LiveStreamCompaction {
                    compact_boundary,
                    attempt: compaction_attempt,
                },
                configured_transport,
                successful_tool_result_tail,
            )
            .await;
            log.info(
                "codex_upstream_response_ready",
                Some(serde_json::Map::from_iter([
                    ("reqId".to_string(), serde_json::json!(&req_id)),
                    ("transport".to_string(), serde_json::json!(transport)),
                    (
                        "status".to_string(),
                        serde_json::json!(response.status().as_u16()),
                    ),
                    (
                        "ms".to_string(),
                        serde_json::json!(upstream_started_at.elapsed().as_millis()),
                    ),
                ])),
            );
            return response;
        }

        let request_continuation = continuation.clone();
        let mut continuation = Some(continuation);
        let mut attempt = 0_u32;
        let upstream = loop {
            let response = match client
                .post_codex_for_owner(&translated, &ctx, continuation.as_ref())
                .await
            {
                Ok(r) => r,
                Err(e) => {
                    log.warn(
                        "codex_upstream_request_failed",
                        Some(serde_json::Map::from_iter([
                            ("reqId".to_string(), serde_json::json!(&req_id)),
                            ("transport".to_string(), serde_json::json!(transport)),
                            ("status".to_string(), serde_json::json!(e.status)),
                            (
                                "origin".to_string(),
                                serde_json::json!(format!("{:?}", e.origin)),
                            ),
                            ("error".to_string(), serde_json::json!(&e.message)),
                            (
                                "ms".to_string(),
                                serde_json::json!(upstream_started_at.elapsed().as_millis()),
                            ),
                        ])),
                    );
                    abort_compaction_attempt(ctx.session_id.as_deref(), compaction_attempt);
                    abort_continuation_for_owner(&request_continuation);
                    return map_codex_error_to_response(&e);
                }
            };
            if !is_empty_codex_success_completion(&response.body) {
                break response;
            }
            let actual_transport = match response.transport {
                client::ActualTransport::Http => "http",
                client::ActualTransport::WebSocket => "websocket",
            };
            match empty_completion_disposition(successful_tool_result_tail, attempt) {
                EmptyCompletionDisposition::Accept => {
                    log_empty_completion_accepted(
                        &ctx,
                        configured_transport,
                        actual_transport,
                        attempt + 1,
                    );
                    break response;
                }
                EmptyCompletionDisposition::Exhaust => {
                    let error = empty_buffered_completion_error();
                    let dropped_continuation = drop_live_continuation_for_retry(&mut continuation);
                    log.warn(
                        "empty_completion_retry_exhausted",
                        Some(serde_json::Map::from_iter([
                            ("reqId".to_string(), serde_json::json!(&req_id)),
                            (
                                "actualTransport".to_string(),
                                serde_json::json!(actual_transport),
                            ),
                            ("attempts".to_string(), serde_json::json!(attempt + 1)),
                            (
                                "maxAttempts".to_string(),
                                serde_json::json!(MAX_EMPTY_COMPLETION_RETRIES + 1),
                            ),
                            (
                                "droppedContinuation".to_string(),
                                serde_json::json!(dropped_continuation),
                            ),
                        ])),
                    );
                    abort_compaction_attempt(ctx.session_id.as_deref(), compaction_attempt);
                    abort_continuation_for_owner(&request_continuation);
                    return map_codex_error_to_response(&error);
                }
                EmptyCompletionDisposition::Retry {
                    preserve_continuation,
                } => {
                    let error = empty_buffered_completion_error();
                    let dropped_continuation = if preserve_continuation {
                        false
                    } else {
                        drop_live_continuation_for_retry(&mut continuation)
                    };
                    let delay = compute_backoff_delay(attempt, None);
                    if delay.exceeds_budget {
                        abort_compaction_attempt(ctx.session_id.as_deref(), compaction_attempt);
                        abort_continuation_for_owner(&request_continuation);
                        return map_codex_error_to_response(&error);
                    }
                    log.info(
                        "empty_completion_retry",
                        Some(serde_json::Map::from_iter([
                            ("reqId".to_string(), serde_json::json!(&req_id)),
                            (
                                "actualTransport".to_string(),
                                serde_json::json!(actual_transport),
                            ),
                            ("failedAttempt".to_string(), serde_json::json!(attempt + 1)),
                            ("nextAttempt".to_string(), serde_json::json!(attempt + 2)),
                            (
                                "maxAttempts".to_string(),
                                serde_json::json!(MAX_EMPTY_COMPLETION_RETRIES + 1),
                            ),
                            ("delayMs".to_string(), serde_json::json!(delay.wait_ms)),
                            (
                                "droppedContinuation".to_string(),
                                serde_json::json!(dropped_continuation),
                            ),
                            (
                                "preservedContinuation".to_string(),
                                serde_json::json!(preserve_continuation),
                            ),
                        ])),
                    );
                    attempt += 1;
                    sleep(delay.wait_ms).await;
                }
            }
        };
        if let Some(failure) = events::first_event_failure(&upstream.body) {
            abort_compaction_attempt(ctx.session_id.as_deref(), compaction_attempt);
            abort_continuation_for_owner(&request_continuation);
            return map_codex_event_failure_to_response(&failure);
        }
        log.info(
            "codex_upstream_response_received",
            Some(serde_json::Map::from_iter([
                ("reqId".to_string(), serde_json::json!(&req_id)),
                ("transport".to_string(), serde_json::json!(transport)),
                ("status".to_string(), serde_json::json!(upstream.status)),
                (
                    "bodyBytes".to_string(),
                    serde_json::json!(upstream.body.len()),
                ),
                (
                    "ms".to_string(),
                    serde_json::json!(upstream_started_at.elapsed().as_millis()),
                ),
            ])),
        );

        if want_stream {
            let estimated_input_tokens = count_translated_tokens(&translated);
            let sse_bytes = match translate_stream_bytes_with_traffic(
                &upstream.body,
                &message_id,
                model,
                estimated_input_tokens,
                ctx.traffic.as_deref(),
            ) {
                Ok(b) => b,
                Err(e) => {
                    abort_compaction_attempt(ctx.session_id.as_deref(), compaction_attempt);
                    abort_continuation_for_owner(&request_continuation);
                    return map_codex_failure_to_response(&format!(
                        "Stream translation error: {e}"
                    ));
                }
            };
            if let Some(monitor) = ctx.monitor.as_ref() {
                let (input_tokens, output_tokens) = usage_from_anthropic_sse(&sse_bytes);
                monitor.stream_progress(
                    &ctx.req_id,
                    sse_bytes.len() as u64,
                    count_sse_events(&sse_bytes),
                    input_tokens,
                    output_tokens,
                );
            }
            update_continuation_from_upstream(
                ctx.session_id.as_deref(),
                &request_continuation,
                compaction_attempt,
                &translated,
                &upstream.body,
                upstream.socket_id,
                compact_boundary,
            );

            let headers = [
                (http::header::CONTENT_TYPE, "text/event-stream"),
                (http::header::CACHE_CONTROL, "no-cache"),
                (http::header::CONNECTION, "keep-alive"),
            ];
            (headers, sse_bytes).into_response()
        } else {
            match accumulate_response_with_traffic(
                &upstream.body,
                &message_id,
                model,
                ctx.traffic.as_deref(),
            ) {
                Ok(json) => {
                    if let Some(monitor) = ctx.monitor.as_ref() {
                        monitor.usage_updated(
                            &ctx.req_id,
                            json.pointer("/usage/input_tokens").and_then(|v| v.as_u64()),
                            json.pointer("/usage/output_tokens")
                                .and_then(|v| v.as_u64()),
                        );
                    }
                    update_continuation_from_upstream(
                        ctx.session_id.as_deref(),
                        &request_continuation,
                        compaction_attempt,
                        &translated,
                        &upstream.body,
                        upstream.socket_id,
                        compact_boundary,
                    );
                    (StatusCode::OK, Json(json)).into_response()
                }
                Err(e) => {
                    abort_compaction_attempt(ctx.session_id.as_deref(), compaction_attempt);
                    abort_continuation_for_owner(&request_continuation);
                    map_codex_failure_to_response(&format!("Accumulation error: {e}"))
                }
            }
        }
    }
}

#[async_trait]
impl Provider for CodexProvider {
    fn name(&self) -> &'static str {
        "codex"
    }

    fn supported_models(&self) -> Vec<String> {
        let mut models: Vec<String> = registry::CODEX_MODELS
            .iter()
            .map(|m| m.to_string())
            .collect();
        for m in registry::CODEX_MODELS {
            models.push(format!("{m}-fast"));
        }
        models.sort_unstable();
        models.dedup();
        models
    }

    fn cli(&self) -> &'static dyn CliHandlers {
        &CODEX_CLI
    }

    async fn handle_messages(&self, body: MessagesRequest, ctx: RequestContext) -> Response {
        self.handle_messages_inner(body, ctx, None).await
    }

    async fn handle_messages_with_conversation_identity(
        &self,
        body: MessagesRequest,
        ctx: RequestContext,
        conversation_identity: Option<ConversationIdentity>,
    ) -> Response {
        self.handle_messages_inner(body, ctx, conversation_identity)
            .await
    }

    async fn handle_count_tokens(&self, body: MessagesRequest, ctx: RequestContext) -> Response {
        let model = body.model.as_deref().unwrap_or("gpt-5.6-sol");
        let mut resolved =
            resolve_model_request_with_config_override(model, !body.bypass_provider_model_override);
        if let Err(e) = assert_allowed_model(&resolved.model) {
            return json_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!(
                    "Model \"{model}\" resolves to unsupported model \"{}\"",
                    e.model
                ),
            );
        }
        let use_responses_lite = apply_model_lane_for_request(&mut resolved.model, &body);
        if let Some(monitor) = ctx.monitor.as_ref() {
            monitor.model_resolved(&ctx.req_id, &resolved.model);
        }

        let translated = match translate_request(
            &body,
            TranslateOptions {
                session_id: None,
                service_tier: resolved.service_tier.clone(),
                model: resolved.model.clone(),
                use_responses_lite,
            },
        ) {
            Ok(t) => t,
            Err(e) => {
                return json_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    e.to_string(),
                );
            }
        };

        let tokens = count_translated_tokens(&translated);
        if let Some(monitor) = ctx.monitor.as_ref() {
            monitor.usage_updated(&ctx.req_id, Some(tokens), None);
        }
        (
            StatusCode::OK,
            Json(CountTokensResponse {
                input_tokens: tokens,
            }),
        )
            .into_response()
    }
}

/// Picks the upstream model and lane for a request. Hosted web_search must
/// run on the full Responses API (the lite lane rejects hosted tools), and
/// lite-only Luna models don't exist there, so such requests are upgraded to
/// the matching full-lane model. Returns whether to use the lite lane.
fn apply_model_lane_for_request(model: &mut String, body: &MessagesRequest) -> bool {
    if has_hosted_web_search(body) {
        *model = full_lane_web_search_model(model).to_string();
        return false;
    }
    uses_responses_lite(model)
}

fn count_sse_events(bytes: &[u8]) -> u64 {
    String::from_utf8_lossy(bytes).matches("event:").count() as u64
}

fn continuation_mismatch_log_value(
    mismatch: &continuation::ContinuationMismatch,
) -> serde_json::Value {
    serde_json::json!({
        "mismatchKind": mismatch.mismatch_kind,
        "expectedPrefixCount": mismatch.expected_prefix_count,
        "actualInputCount": mismatch.actual_input_count,
        "firstMismatchIndex": mismatch.first_mismatch_index,
        "expectedItemType": mismatch.expected_item_type,
        "actualItemType": mismatch.actual_item_type,
        "diagnosticCoverage": mismatch.diagnostic_coverage,
    })
}

fn log_compaction_event(
    event: &str,
    ctx: &RequestContext,
    input_items: usize,
    error: Option<&str>,
) {
    let mut fields = serde_json::Map::new();
    fields.insert("reqId".into(), serde_json::json!(ctx.req_id));
    fields.insert("inputItems".into(), serde_json::json!(input_items));
    if let Some(error) = error {
        fields.insert("error".into(), serde_json::json!(error));
        create_logger("codex").warn(event, Some(fields));
    } else {
        create_logger("codex").info(event, Some(fields));
    }
}

fn live_recovery_error_kind(error: &client::CodexError) -> &'static str {
    match error.detail.as_deref() {
        Some(websocket::WEBSOCKET_CONTINUATION_SOCKET_MISSING_DETAIL) => {
            return "continuation_socket_missing";
        }
        Some("previous_response_not_found") => return "previous_response_not_found",
        Some(websocket::WEBSOCKET_CONNECTION_LIFETIME_DETAIL) => {
            return "connection_lifetime";
        }
        Some(websocket::WEBSOCKET_KEEPALIVE_FAILURE_DETAIL) => return "keepalive_failure",
        Some(websocket::WEBSOCKET_RESPONSE_START_TIMEOUT_DETAIL)
        | Some(websocket::WEBSOCKET_RESPONSE_IDLE_TIMEOUT_DETAIL) => return "timeout",
        Some(websocket::WEBSOCKET_MISSING_TERMINAL_DETAIL) => return "premature_eof",
        Some(EMPTY_CODEX_COMPLETION_DETAIL) => return "empty_completion",
        _ => {}
    }

    let message = error.message.to_ascii_lowercase();
    if message.contains("connection reset")
        || message.contains("econnreset")
        || message.contains("without closing handshake")
    {
        return "connection_reset";
    }
    if message.contains("broken pipe") {
        return "broken_pipe";
    }
    if message.contains("timed out") || message.contains("timeout") {
        return "timeout";
    }
    if message.contains("unexpected eof")
        || message.contains("close_notify")
        || message.contains("closed before terminal")
        || message.contains("ended before a terminal")
    {
        return "premature_eof";
    }

    match error.detail.as_deref() {
        Some("http_response_body") => "premature_eof",
        Some("http_response_sse") if message.contains("incomplete frame") => "premature_eof",
        Some("http_response_sse") => "protocol_error",
        _ if error.status == 429 => "rate_limited",
        _ if error.status >= 500 => "upstream_error",
        _ => "transport_error",
    }
}

fn actual_transport_from_error(error: &client::CodexError) -> websocket::CodexLiveTransport {
    match error.origin {
        client::CodexErrorOrigin::Http | client::CodexErrorOrigin::BufferedHttp => {
            websocket::CodexLiveTransport::Http
        }
        client::CodexErrorOrigin::WebSocket
        | client::CodexErrorOrigin::WebSocketHandshake
        | client::CodexErrorOrigin::BufferedWebSocket => websocket::CodexLiveTransport::WebSocket,
        client::CodexErrorOrigin::Auth => websocket::CodexLiveTransport::Unknown,
    }
}

fn live_transport_error_origin(
    actual_transport: websocket::CodexLiveTransport,
) -> client::CodexErrorOrigin {
    match actual_transport {
        websocket::CodexLiveTransport::Http => client::CodexErrorOrigin::Http,
        websocket::CodexLiveTransport::WebSocket | websocket::CodexLiveTransport::Unknown => {
            client::CodexErrorOrigin::WebSocket
        }
    }
}

fn premature_live_stream_end_error(
    actual_transport: websocket::CodexLiveTransport,
) -> client::CodexError {
    client::CodexError {
        status: 0,
        message: "Upstream event stream closed before terminal Codex response event".to_string(),
        detail: Some(websocket::WEBSOCKET_MISSING_TERMINAL_DETAIL.to_string()),
        retry_after: None,
        usage_limit: None,
        origin: live_transport_error_origin(actual_transport),
    }
}

#[derive(Clone, Copy)]
struct LiveRecoveryRoute {
    configured_transport: config::CodexTransport,
    actual_transport: websocket::CodexLiveTransport,
}

#[derive(Clone, Copy)]
struct LiveRetryTelemetry {
    route: LiveRecoveryRoute,
    attempt_scope: &'static str,
    max_attempts: u32,
    timeout_retries_used: Option<u32>,
}

fn provider_retry_telemetry(
    configured_transport: config::CodexTransport,
    actual_transport: websocket::CodexLiveTransport,
    timeout_retries_used: u32,
) -> LiveRetryTelemetry {
    LiveRetryTelemetry {
        route: LiveRecoveryRoute {
            configured_transport,
            actual_transport,
        },
        attempt_scope: "provider",
        max_attempts: MAX_RETRYABLE_LIVE_STREAM_RETRIES + 1,
        timeout_retries_used: Some(timeout_retries_used),
    }
}

fn empty_completion_retry_telemetry(
    configured_transport: config::CodexTransport,
    actual_transport: websocket::CodexLiveTransport,
) -> LiveRetryTelemetry {
    LiveRetryTelemetry {
        route: LiveRecoveryRoute {
            configured_transport,
            actual_transport,
        },
        attempt_scope: "empty_completion",
        max_attempts: MAX_EMPTY_COMPLETION_RETRIES + 1,
        timeout_retries_used: None,
    }
}

fn log_empty_completion_accepted(
    ctx: &RequestContext,
    configured_transport: config::CodexTransport,
    actual_transport: &str,
    attempts: u32,
) {
    create_logger("codex").info(
        "empty_completion_accepted",
        Some(serde_json::Map::from_iter([
            ("reqId".to_string(), serde_json::json!(ctx.req_id)),
            (
                "configuredTransport".to_string(),
                serde_json::json!(configured_transport.as_str()),
            ),
            (
                "actualTransport".to_string(),
                serde_json::json!(actual_transport),
            ),
            ("attempts".to_string(), serde_json::json!(attempts)),
            (
                "tailScope".to_string(),
                serde_json::json!("all_successful_tool_results"),
            ),
        ])),
    );
}

fn live_recovery_fields(
    ctx: &RequestContext,
    route: LiveRecoveryRoute,
    recovery_phase: &str,
    error: &client::CodexError,
) -> serde_json::Map<String, serde_json::Value> {
    serde_json::Map::from_iter([
        ("reqId".to_string(), serde_json::json!(ctx.req_id)),
        (
            "configuredTransport".to_string(),
            serde_json::json!(route.configured_transport.as_str()),
        ),
        (
            "actualTransport".to_string(),
            serde_json::json!(route.actual_transport.as_str()),
        ),
        (
            "errorOrigin".to_string(),
            serde_json::json!(client::codex_error_origin_name(error.origin)),
        ),
        (
            "recoveryPhase".to_string(),
            serde_json::json!(recovery_phase),
        ),
        ("status".to_string(), serde_json::json!(error.status)),
        (
            "errorKind".to_string(),
            serde_json::json!(live_recovery_error_kind(error)),
        ),
    ])
}

fn add_retry_policy_fields(
    fields: &mut serde_json::Map<String, serde_json::Value>,
    telemetry: LiveRetryTelemetry,
) {
    fields.insert(
        "attemptScope".into(),
        serde_json::json!(telemetry.attempt_scope),
    );
    fields.insert(
        "maxAttempts".into(),
        serde_json::json!(telemetry.max_attempts),
    );
    if let Some(timeout_retries_used) = telemetry.timeout_retries_used {
        fields.insert(
            "timeoutRetriesUsed".into(),
            serde_json::json!(timeout_retries_used),
        );
        fields.insert(
            "maxTimeoutRetries".into(),
            serde_json::json!(MAX_RESPONSE_TIMEOUT_RETRIES),
        );
    }
}

fn log_live_transport_retry(
    ctx: &RequestContext,
    error: &client::CodexError,
    telemetry: LiveRetryTelemetry,
    failed_attempt: u32,
    delay_ms: u64,
) {
    let mut fields = live_recovery_fields(ctx, telemetry.route, "pre_output", error);
    add_retry_policy_fields(&mut fields, telemetry);
    fields.insert("failedAttempt".into(), serde_json::json!(failed_attempt));
    fields.insert("nextAttempt".into(), serde_json::json!(failed_attempt + 1));
    fields.insert("delayMs".into(), serde_json::json!(delay_ms));
    create_logger("codex").info("live_transport_retry", Some(fields));
}

fn log_live_transport_retry_exhausted(
    ctx: &RequestContext,
    error: &client::CodexError,
    telemetry: LiveRetryTelemetry,
    attempts: u32,
    exhausted_reason: &str,
) {
    let mut fields = live_recovery_fields(ctx, telemetry.route, "pre_output", error);
    add_retry_policy_fields(&mut fields, telemetry);
    fields.insert("attempts".into(), serde_json::json!(attempts));
    fields.insert(
        "exhaustedReason".into(),
        serde_json::json!(exhausted_reason),
    );
    create_logger("codex").warn("live_transport_retry_exhausted", Some(fields));
}

fn log_live_client_retry_handoff(
    ctx: &RequestContext,
    route: LiveRecoveryRoute,
    open_content_blocks: usize,
    error: &client::CodexError,
) {
    let mut fields = live_recovery_fields(ctx, route, "post_output", error);
    fields.insert(
        "openContentBlocks".into(),
        serde_json::json!(open_content_blocks),
    );
    create_logger("codex").info("live_client_retry_handoff", Some(fields));
}

fn abort_request_state(
    session_id: Option<&str>,
    continuation: &ContinuationReservation,
    compaction_attempt: Option<CompactionAttempt>,
) {
    abort_compaction_attempt(session_id, compaction_attempt);
    abort_continuation_for_owner(continuation);
}

struct LiveRequestStateCleanup {
    continuation: ContinuationReservation,
    session_id: Option<String>,
    compaction_attempt: Option<CompactionAttempt>,
    armed: bool,
}

impl LiveRequestStateCleanup {
    fn new(
        continuation: ContinuationReservation,
        session_id: Option<String>,
        compaction_attempt: Option<CompactionAttempt>,
    ) -> Self {
        Self {
            continuation,
            session_id,
            compaction_attempt,
            armed: true,
        }
    }

    fn abort(&mut self) {
        if self.armed {
            abort_request_state(
                self.session_id.as_deref(),
                &self.continuation,
                self.compaction_attempt,
            );
            self.armed = false;
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for LiveRequestStateCleanup {
    fn drop(&mut self) {
        if self.armed {
            abort_request_state(
                self.session_id.as_deref(),
                &self.continuation,
                self.compaction_attempt,
            );
        }
    }
}

enum LiveStreamStart {
    Response(Response),
    Retry {
        error: client::CodexError,
        actual_transport: websocket::CodexLiveTransport,
        full_context_retry_attempted: bool,
        response_timeout_retry_attempted: bool,
    },
}

#[derive(Clone, Copy)]
struct LiveStreamCompaction {
    compact_boundary: bool,
    attempt: Option<CompactionAttempt>,
}

#[allow(clippy::too_many_arguments)]
async fn live_stream_response(
    client: Arc<CodexHttpClient>,
    message_id: String,
    model: &str,
    ctx: RequestContext,
    request_body: translate::request::ResponsesRequest,
    continuation: ContinuationReservation,
    compaction: LiveStreamCompaction,
    transport: config::CodexTransport,
    successful_tool_result_tail: bool,
) -> Response {
    let model = model.to_string();
    let request_continuation = continuation.clone();
    let mut cleanup = LiveRequestStateCleanup::new(
        request_continuation.clone(),
        ctx.session_id.clone(),
        compaction.attempt,
    );
    let mut attempt = 0_u32;
    let mut response_timeout_retries = 0_u32;
    let mut empty_completion_retries = 0_u32;
    let mut continuation = Some(continuation);

    loop {
        let upstream_events = match transport {
            config::CodexTransport::Http => {
                client
                    .stream_codex_http_events_for_owner(&request_body, &ctx, transport)
                    .await
            }
            config::CodexTransport::WebSocket => {
                client
                    .stream_codex_websocket_events_for_owner(
                        &request_body,
                        &ctx,
                        continuation.as_ref(),
                        transport,
                    )
                    .await
            }
            config::CodexTransport::Auto => {
                client
                    .stream_codex_auto_events_for_owner(&request_body, &ctx, continuation.as_ref())
                    .await
            }
        };
        let upstream_events = match upstream_events {
            Ok(events) => events,
            Err(err) if err.origin == client::CodexErrorOrigin::Http => {
                cleanup.abort();
                return map_codex_error_to_response(&err);
            }
            Err(err) if retryable_live_start_codex_error(&err) => {
                let dropped = drop_live_continuation_for_retry(&mut continuation);
                if dropped && is_missing_previous_response_error(&err) {
                    attempt += 1;
                    continue;
                }
                if live_retry_limit_reached(&err, attempt, response_timeout_retries) {
                    let exhausted_reason = if is_websocket_response_timeout(&err)
                        && response_timeout_retries >= MAX_RESPONSE_TIMEOUT_RETRIES
                    {
                        "response_timeout_limit"
                    } else {
                        "retry_limit"
                    };
                    log_live_transport_retry_exhausted(
                        &ctx,
                        &err,
                        provider_retry_telemetry(
                            transport,
                            actual_transport_from_error(&err),
                            response_timeout_retries,
                        ),
                        attempt + 1,
                        exhausted_reason,
                    );
                    cleanup.abort();
                    return map_codex_error_to_response(&err);
                }
                if is_websocket_response_timeout(&err) {
                    response_timeout_retries += 1;
                }
                let delay = compute_backoff_delay(attempt, err.retry_after.as_deref());
                if delay.exceeds_budget {
                    log_live_transport_retry_exhausted(
                        &ctx,
                        &err,
                        provider_retry_telemetry(
                            transport,
                            actual_transport_from_error(&err),
                            response_timeout_retries,
                        ),
                        attempt + 1,
                        "backoff_budget",
                    );
                    cleanup.abort();
                    return map_codex_error_to_response(&err);
                }
                log_live_transport_retry(
                    &ctx,
                    &err,
                    provider_retry_telemetry(
                        transport,
                        actual_transport_from_error(&err),
                        response_timeout_retries,
                    ),
                    attempt + 1,
                    delay.wait_ms,
                );
                attempt += 1;
                sleep(delay.wait_ms).await;
                continue;
            }
            Err(err) => {
                cleanup.abort();
                return map_codex_error_to_response(&err);
            }
        };

        match live_stream_response_once(
            upstream_events,
            message_id.clone(),
            &model,
            ctx.clone(),
            request_continuation.clone(),
            request_body.clone(),
            compaction,
            transport,
            matches!(
                empty_completion_disposition(
                    successful_tool_result_tail,
                    empty_completion_retries,
                ),
                EmptyCompletionDisposition::Accept
            ),
        )
        .await
        {
            LiveStreamStart::Response(response) => {
                cleanup.disarm();
                return response;
            }
            LiveStreamStart::Retry {
                error,
                actual_transport,
                full_context_retry_attempted,
                response_timeout_retry_attempted,
            } => {
                // The incremental HTTP reader performs its own bounded
                // pre-semantic retries so it can stop immediately when the
                // consumer disappears. Do not multiply that exhausted retry
                // loop by the provider-level WebSocket retry policy.
                if error.origin == client::CodexErrorOrigin::Http
                    && error.detail.as_deref() != Some(EMPTY_CODEX_COMPLETION_DETAIL)
                {
                    cleanup.abort();
                    return map_codex_error_to_response(&error);
                }
                let empty_completion = is_empty_completion_error(&error);
                let empty_disposition = empty_completion.then(|| {
                    empty_completion_disposition(
                        successful_tool_result_tail,
                        empty_completion_retries,
                    )
                });
                let preserve_continuation = matches!(
                    empty_disposition,
                    Some(EmptyCompletionDisposition::Retry {
                        preserve_continuation: true
                    })
                ) && !full_context_retry_attempted;
                let dropped = if preserve_continuation {
                    false
                } else {
                    drop_live_continuation_for_retry(&mut continuation)
                };
                if full_context_retry_attempted && client::is_continuation_retry_error(&error) {
                    log_live_transport_retry_exhausted(
                        &ctx,
                        &error,
                        LiveRetryTelemetry {
                            route: LiveRecoveryRoute {
                                configured_transport: transport,
                                actual_transport,
                            },
                            attempt_scope: "websocket_continuation",
                            max_attempts: 2,
                            timeout_retries_used: Some(u32::from(response_timeout_retry_attempted)),
                        },
                        2,
                        "continuation_retry_limit",
                    );
                    cleanup.abort();
                    return map_codex_error_to_response(&error);
                }
                if dropped && is_missing_previous_response_error(&error) {
                    attempt += 1;
                    continue;
                }
                if matches!(
                    empty_disposition,
                    Some(EmptyCompletionDisposition::Exhaust)
                ) {
                    log_live_transport_retry_exhausted(
                        &ctx,
                        &error,
                        empty_completion_retry_telemetry(transport, actual_transport),
                        empty_completion_retries + 1,
                        "empty_completion_limit",
                    );
                    cleanup.abort();
                    return map_codex_error_to_response(&error);
                }
                if response_timeout_retry_attempted {
                    response_timeout_retries = response_timeout_retries.max(1);
                }
                if live_retry_limit_reached(&error, attempt, response_timeout_retries) {
                    let exhausted_reason = if is_websocket_response_timeout(&error)
                        && response_timeout_retries >= MAX_RESPONSE_TIMEOUT_RETRIES
                    {
                        "response_timeout_limit"
                    } else {
                        "retry_limit"
                    };
                    log_live_transport_retry_exhausted(
                        &ctx,
                        &error,
                        provider_retry_telemetry(
                            transport,
                            actual_transport,
                            response_timeout_retries,
                        ),
                        attempt + 1,
                        exhausted_reason,
                    );
                    cleanup.abort();
                    return map_codex_error_to_response(&error);
                }
                if is_websocket_response_timeout(&error) {
                    response_timeout_retries += 1;
                }
                let retry_attempt_index = if empty_completion {
                    empty_completion_retries
                } else {
                    attempt
                };
                let retry_telemetry = if empty_completion {
                    empty_completion_retry_telemetry(transport, actual_transport)
                } else {
                    provider_retry_telemetry(transport, actual_transport, response_timeout_retries)
                };
                let failed_attempt = retry_attempt_index + 1;
                let delay =
                    compute_backoff_delay(retry_attempt_index, error.retry_after.as_deref());
                if delay.exceeds_budget {
                    log_live_transport_retry_exhausted(
                        &ctx,
                        &error,
                        retry_telemetry,
                        failed_attempt,
                        "backoff_budget",
                    );
                    cleanup.abort();
                    return map_codex_error_to_response(&error);
                }
                log_live_transport_retry(
                    &ctx,
                    &error,
                    retry_telemetry,
                    failed_attempt,
                    delay.wait_ms,
                );
                if empty_completion {
                    empty_completion_retries += 1;
                }
                attempt += 1;
                sleep(delay.wait_ms).await;
            }
        }
    }
}

fn provider_retry(
    upstream_events: &websocket::CodexWebSocketEventStream,
    error: client::CodexError,
) -> LiveStreamStart {
    let actual_transport = upstream_events.actual_transport();
    let full_context_retry_attempted = upstream_events.used_full_context_retry();
    let response_timeout_retry_attempted = upstream_events.used_response_timeout_retry();
    upstream_events.mark_provider_retry_handoff();
    LiveStreamStart::Retry {
        error,
        actual_transport,
        full_context_retry_attempted,
        response_timeout_retry_attempted,
    }
}

#[allow(clippy::too_many_arguments)]
async fn live_stream_response_once(
    mut upstream_events: websocket::CodexWebSocketEventStream,
    message_id: String,
    model: &str,
    ctx: RequestContext,
    request_continuation: ContinuationReservation,
    request_body: translate::request::ResponsesRequest,
    compaction: LiveStreamCompaction,
    transport: config::CodexTransport,
    accept_empty_completion: bool,
) -> LiveStreamStart {
    let estimated_input_tokens = count_translated_tokens(&request_body);
    let mut translator = LiveStreamTranslator::with_estimated_input_tokens(
        message_id,
        model.to_string(),
        estimated_input_tokens,
    );
    let mut upstream_sse_body = Vec::new();
    // Keep protocol framing private until real output makes a transparent retry unsafe.
    // Every branch that consumes pending_chunk returns, so it is never flushed twice.
    let mut pending_chunk = Vec::new();
    let mut generation_started = false;

    while let Some(item) = upstream_events.recv().await {
        let payload = match item {
            Ok(payload) => payload,
            Err(err) => {
                if retryable_live_start_codex_error(&err) {
                    return provider_retry(&upstream_events, err);
                }
                abort_request_state(
                    ctx.session_id.as_deref(),
                    &request_continuation,
                    compaction.attempt,
                );
                return LiveStreamStart::Response(map_codex_error_to_response(&err));
            }
        };
        if !generation_started && codex_generation_event(&payload) {
            if let Some(monitor) = ctx.monitor.as_ref() {
                monitor.generation_started(&ctx.req_id);
            }
            generation_started = true;
        }
        append_upstream_sse_payload(&mut upstream_sse_body, &payload);
        let (chunk, terminal) = match translate_live_stream_payload(&mut translator, &payload, None)
        {
            Ok(result) => result,
            Err(message) => {
                // A spent subscription window reopens hours from now, so the
                // retry budget can only burn the request down to the same 429.
                // Report it once, with the reset clock upstream supplied.
                if let Some(limit) = events::usage_limit_from_event(&payload) {
                    abort_request_state(
                        ctx.session_id.as_deref(),
                        &request_continuation,
                        compaction.attempt,
                    );
                    return LiveStreamStart::Response(usage_limit_response(&limit));
                }
                if let Some(failure) = events::classify_event_failure(&payload) {
                    if failure.retryable() {
                        return provider_retry(
                            &upstream_events,
                            codex_event_failure_error(
                                &failure,
                                client::CodexErrorOrigin::WebSocket,
                            ),
                        );
                    }
                    abort_request_state(
                        ctx.session_id.as_deref(),
                        &request_continuation,
                        compaction.attempt,
                    );
                    return LiveStreamStart::Response(map_codex_event_failure_to_response(
                        &failure,
                    ));
                }
                abort_request_state(
                    ctx.session_id.as_deref(),
                    &request_continuation,
                    compaction.attempt,
                );
                return LiveStreamStart::Response(map_codex_failure_to_response(&message));
            }
        };
        pending_chunk.extend_from_slice(&chunk);
        if terminal
            && is_codex_success_terminal_event(&payload)
            && !translator.has_semantic_output()
        {
            if !accept_empty_completion {
                return provider_retry(
                    &upstream_events,
                    empty_live_completion_error(upstream_events.actual_transport()),
                );
            }
            log_empty_completion_accepted(
                &ctx,
                transport,
                upstream_events.actual_transport().as_str(),
                MAX_EMPTY_COMPLETION_RETRIES + 1,
            );
        }
        if translator.has_semantic_output() && !pending_chunk.is_empty() {
            record_live_stream_downstream_capture(&ctx, &pending_chunk);
            record_live_stream_progress(&ctx, &pending_chunk);
            if terminal {
                update_continuation_from_upstream(
                    ctx.session_id.as_deref(),
                    &request_continuation,
                    compaction.attempt,
                    &request_body,
                    &upstream_sse_body,
                    upstream_events.socket_id(),
                    compaction.compact_boundary,
                );
                return LiveStreamStart::Response(single_live_stream_response(pending_chunk));
            }
            return LiveStreamStart::Response(remaining_live_stream_response(
                upstream_events,
                translator,
                pending_chunk,
                ctx,
                request_continuation,
                request_body,
                upstream_sse_body,
                compaction,
                transport,
            ));
        }
        if terminal {
            update_continuation_from_upstream(
                ctx.session_id.as_deref(),
                &request_continuation,
                compaction.attempt,
                &request_body,
                &upstream_sse_body,
                upstream_events.socket_id(),
                compaction.compact_boundary,
            );
            if pending_chunk.is_empty() {
                return LiveStreamStart::Response(empty_live_stream_response());
            }
            record_live_stream_downstream_capture(&ctx, &pending_chunk);
            record_live_stream_progress(&ctx, &pending_chunk);
            return LiveStreamStart::Response(single_live_stream_response(pending_chunk));
        }
    }

    provider_retry(
        &upstream_events,
        client::CodexError {
            status: 0,
            message: "WebSocket connection closed before terminal Codex response event".to_string(),
            detail: Some(websocket::WEBSOCKET_MISSING_TERMINAL_DETAIL.to_string()),
            retry_after: None,
            usage_limit: None,
            origin: client::CodexErrorOrigin::WebSocket,
        },
    )
}

fn empty_live_completion_error(
    actual_transport: websocket::CodexLiveTransport,
) -> client::CodexError {
    client::CodexError {
        status: 503,
        message: "Codex completed without producing output".to_string(),
        detail: Some(EMPTY_CODEX_COMPLETION_DETAIL.to_string()),
        retry_after: None,
        usage_limit: None,
        origin: live_transport_error_origin(actual_transport),
    }
}

fn codex_generation_event(payload: &serde_json::Value) -> bool {
    !matches!(
        payload.get("type").and_then(|value| value.as_str()),
        Some("codex.rate_limits" | "keepalive") | None
    )
}

fn translate_live_stream_payload(
    translator: &mut LiveStreamTranslator,
    payload: &serde_json::Value,
    traffic: Option<&crate::traffic::TrafficCapture>,
) -> Result<(Vec<u8>, bool), String> {
    let chunk = translator.accept(payload, traffic)?;
    let terminal = events::event_is_terminal(payload) || translator.is_finished();
    Ok((chunk, terminal))
}

fn record_live_stream_downstream_capture(ctx: &RequestContext, chunk: &[u8]) {
    let Some(traffic) = ctx.traffic.as_ref() else {
        return;
    };
    for event in parse_sse_events(chunk) {
        let Ok(data) = serde_json::from_str::<serde_json::Value>(&event.data) else {
            continue;
        };
        traffic.write_json_event(
            "050-downstream-event",
            &serde_json::json!({
                "event": event.event.as_deref().unwrap_or("message"),
                "data": data,
            }),
        );
    }
}

fn record_live_stream_progress(ctx: &RequestContext, chunk: &[u8]) {
    if let Some(monitor) = ctx.monitor.as_ref() {
        let (input_tokens, output_tokens) = usage_from_anthropic_sse(chunk);
        monitor.stream_progress(
            &ctx.req_id,
            chunk.len() as u64,
            count_sse_events(chunk),
            input_tokens,
            output_tokens,
        );
    }
}

fn track_open_content_blocks(open_blocks: &mut usize, chunk: &[u8]) {
    for event in parse_sse_events(chunk) {
        match event.event.as_deref() {
            Some("content_block_start") => *open_blocks += 1,
            Some("content_block_stop") => *open_blocks = open_blocks.saturating_sub(1),
            _ => {}
        }
    }
}

fn single_live_stream_response(chunk: Vec<u8>) -> Response {
    event_stream_response(futures_util::stream::once(async move {
        Ok::<Bytes, std::io::Error>(Bytes::from(chunk))
    }))
}

fn empty_live_stream_response() -> Response {
    event_stream_response(futures_util::stream::empty::<Result<Bytes, std::io::Error>>())
}

#[allow(clippy::too_many_arguments)]
fn remaining_live_stream_response(
    mut upstream_events: websocket::CodexWebSocketEventStream,
    mut translator: LiveStreamTranslator,
    first_chunk: Vec<u8>,
    ctx: RequestContext,
    request_continuation: ContinuationReservation,
    request_body: translate::request::ResponsesRequest,
    mut upstream_sse_body: Vec<u8>,
    compaction: LiveStreamCompaction,
    transport: config::CodexTransport,
) -> Response {
    let outcome = ResponseOutcome::default();
    let task_outcome = outcome.clone();
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(64);
    tokio::spawn(async move {
        let mut open_content_blocks = 0;
        track_open_content_blocks(&mut open_content_blocks, &first_chunk);
        if tx.send(Ok(Bytes::from(first_chunk))).await.is_err() {
            abort_request_state(
                ctx.session_id.as_deref(),
                &request_continuation,
                compaction.attempt,
            );
            return;
        }
        let mut heartbeat = tokio::time::interval(LIVE_STREAM_HEARTBEAT_INTERVAL);
        heartbeat.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        heartbeat.tick().await;
        loop {
            let item = tokio::select! {
                biased;
                _ = tx.closed() => {
                    abort_request_state(
                        ctx.session_id.as_deref(),
                        &request_continuation,
                        compaction.attempt,
                    );
                    return;
                }
                item = upstream_events.recv() => item,
                _ = heartbeat.tick() => {
                    let chunk = translator.ping_chunk(ctx.traffic.as_deref());
                    if !chunk.is_empty() {
                        record_live_stream_progress(&ctx, &chunk);
                        if tx.send(Ok(Bytes::from(chunk))).await.is_err() {
                            abort_request_state(
                                ctx.session_id.as_deref(),
                                &request_continuation,
                                compaction.attempt,
                            );
                            return;
                        }
                    }
                    continue;
                }
            };
            let Some(item) = item else {
                break;
            };
            match item {
                Ok(payload) => {
                    append_upstream_sse_payload(&mut upstream_sse_body, &payload);
                    let (chunk, terminal) = match translate_live_stream_payload(
                        &mut translator,
                        &payload,
                        ctx.traffic.as_deref(),
                    ) {
                        Ok(result) => result,
                        Err(message) => {
                            abort_request_state(
                                ctx.session_id.as_deref(),
                                &request_continuation,
                                compaction.attempt,
                            );
                            let failure = events::classify_event_failure(&payload);
                            let error_type = failure
                                .as_ref()
                                .map_or("api_error", events::CodexEventFailure::client_error_type);
                            let error_message = failure
                                .as_ref()
                                .map_or(message.as_str(), |failure| failure.message.as_str());
                            task_outcome.fail(error_message.to_string());
                            let chunk = translator.error_chunk(
                                error_message,
                                error_type,
                                ctx.traffic.as_deref(),
                            );
                            if !chunk.is_empty() {
                                record_live_stream_progress(&ctx, &chunk);
                                let _ = tx.send(Ok(Bytes::from(chunk))).await;
                            }
                            return;
                        }
                    };
                    if !chunk.is_empty() {
                        track_open_content_blocks(&mut open_content_blocks, &chunk);
                        record_live_stream_progress(&ctx, &chunk);
                        if tx.send(Ok(Bytes::from(chunk))).await.is_err() {
                            abort_request_state(
                                ctx.session_id.as_deref(),
                                &request_continuation,
                                compaction.attempt,
                            );
                            return;
                        }
                    }
                    if terminal {
                        update_continuation_from_upstream(
                            ctx.session_id.as_deref(),
                            &request_continuation,
                            compaction.attempt,
                            &request_body,
                            &upstream_sse_body,
                            upstream_events.socket_id(),
                            compaction.compact_boundary,
                        );
                        return;
                    }
                }
                Err(err) => {
                    abort_request_state(
                        ctx.session_id.as_deref(),
                        &request_continuation,
                        compaction.attempt,
                    );
                    let chunk =
                        translator.finish_after_closed_completed_tool_call(ctx.traffic.as_deref());
                    if !chunk.is_empty() {
                        record_live_stream_progress(&ctx, &chunk);
                        let _ = tx.send(Ok(Bytes::from(chunk))).await;
                        return;
                    }
                    let error_type = codex_stream_error_type(&err);
                    let error_message = codex_error_message(&err);
                    task_outcome.fail(error_message.to_string());
                    if post_output_stream_interrupted(&err) {
                        log_live_client_retry_handoff(
                            &ctx,
                            LiveRecoveryRoute {
                                configured_transport: transport,
                                actual_transport: upstream_events.actual_transport(),
                            },
                            open_content_blocks,
                            &err,
                        );
                        let _ = tx
                            .send(Err(std::io::Error::new(
                                std::io::ErrorKind::ConnectionReset,
                                error_message.to_string(),
                            )))
                            .await;
                        return;
                    }
                    let chunk =
                        translator.error_chunk(error_message, error_type, ctx.traffic.as_deref());
                    if !chunk.is_empty() {
                        record_live_stream_progress(&ctx, &chunk);
                        let _ = tx.send(Ok(Bytes::from(chunk))).await;
                    }
                    return;
                }
            }
        }

        abort_request_state(
            ctx.session_id.as_deref(),
            &request_continuation,
            compaction.attempt,
        );
        let chunk = translator.finish_after_closed_completed_tool_call(ctx.traffic.as_deref());
        if !chunk.is_empty() {
            record_live_stream_progress(&ctx, &chunk);
            let _ = tx.send(Ok(Bytes::from(chunk))).await;
            return;
        }
        let actual_transport = upstream_events.actual_transport();
        let error = premature_live_stream_end_error(actual_transport);
        task_outcome.fail(error.message.clone());
        log_live_client_retry_handoff(
            &ctx,
            LiveRecoveryRoute {
                configured_transport: transport,
                actual_transport,
            },
            open_content_blocks,
            &error,
        );
        let _ = tx
            .send(Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                error.message,
            )))
            .await;
    });

    let stream = futures_util::stream::unfold(rx, |mut rx| async {
        rx.recv().await.map(|item| (item, rx))
    });
    let mut response = event_stream_response(stream);
    response.extensions_mut().insert(outcome);
    response
}

fn append_upstream_sse_payload(buffer: &mut Vec<u8>, payload: &serde_json::Value) {
    let text = payload.to_string();
    for line in text.lines() {
        buffer.extend_from_slice(b"data: ");
        buffer.extend_from_slice(line.as_bytes());
        buffer.push(b'\n');
    }
    buffer.push(b'\n');
}

fn event_stream_response<S>(stream: S) -> Response
where
    S: futures_util::Stream<Item = Result<Bytes, std::io::Error>> + Send + 'static,
{
    let headers = [
        (http::header::CONTENT_TYPE, "text/event-stream"),
        (http::header::CACHE_CONTROL, "no-cache"),
        (http::header::CONNECTION, "keep-alive"),
    ];
    (headers, Body::from_stream(stream)).into_response()
}

fn empty_buffered_completion_error() -> client::CodexError {
    client::CodexError {
        status: 503,
        message: "Codex completed without producing output".to_string(),
        detail: Some(EMPTY_CODEX_COMPLETION_DETAIL.to_string()),
        retry_after: None,
        usage_limit: None,
        origin: match config::codex_transport() {
            config::CodexTransport::Http => client::CodexErrorOrigin::BufferedHttp,
            _ => client::CodexErrorOrigin::BufferedWebSocket,
        },
    }
}

fn tail_is_all_successful_tool_results(body: &MessagesRequest) -> bool {
    let Some(last_message) = body.messages.last() else {
        return false;
    };
    if last_message.role != "user" {
        return false;
    }
    let Some(blocks) = last_message
        .content
        .as_array()
        .filter(|blocks| !blocks.is_empty())
    else {
        return false;
    };

    blocks.iter().all(|block| {
        block.get("type").and_then(serde_json::Value::as_str) == Some("tool_result")
            && block
                .get("tool_use_id")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|tool_use_id| !tool_use_id.is_empty())
            && match block.get("is_error") {
                None | Some(serde_json::Value::Bool(false)) => true,
                Some(_) => false,
            }
    })
}

/// True when the buffered upstream body ended in a successful terminal event
/// without ever producing semantic output (text, thinking, tool, web search).
fn is_empty_codex_success_completion(upstream_sse: &[u8]) -> bool {
    use self::translate::reducer::{ReducerEvent, TERM_COMPLETED, TERM_DONE};

    let Ok(events) = self::translate::reducer::reduce_upstream_bytes(upstream_sse) else {
        return false;
    };
    let mut saw_success_terminal = false;
    for event in &events {
        match event {
            ReducerEvent::TextDelta { text, .. } if !text.is_empty() => return false,
            ReducerEvent::ThinkingStart { .. }
            | ReducerEvent::ToolStart { .. }
            | ReducerEvent::WebSearch { .. } => return false,
            ReducerEvent::Finish { terminal_type, .. }
                if terminal_type == TERM_COMPLETED || terminal_type == TERM_DONE =>
            {
                saw_success_terminal = true;
            }
            _ => {}
        }
    }
    saw_success_terminal
}

fn is_codex_success_terminal_event(payload: &serde_json::Value) -> bool {
    events::event_is_success_terminal(payload)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EmptyCompletionDisposition {
    Retry { preserve_continuation: bool },
    Accept,
    Exhaust,
}

fn empty_completion_disposition(
    successful_tool_result_tail: bool,
    retries: u32,
) -> EmptyCompletionDisposition {
    if retries == 0 {
        return EmptyCompletionDisposition::Retry {
            preserve_continuation: successful_tool_result_tail,
        };
    }
    if successful_tool_result_tail {
        EmptyCompletionDisposition::Accept
    } else {
        EmptyCompletionDisposition::Exhaust
    }
}

fn is_empty_completion_error(error: &client::CodexError) -> bool {
    error.detail.as_deref() == Some(EMPTY_CODEX_COMPLETION_DETAIL)
}

fn live_retry_limit_reached(
    err: &client::CodexError,
    attempt: u32,
    response_timeout_retries: u32,
) -> bool {
    attempt >= MAX_RETRYABLE_LIVE_STREAM_RETRIES
        || (is_websocket_response_timeout(err)
            && response_timeout_retries >= MAX_RESPONSE_TIMEOUT_RETRIES)
}

fn is_websocket_response_timeout(err: &client::CodexError) -> bool {
    websocket::is_response_timeout_error(err)
}

fn retryable_live_start_codex_error(err: &client::CodexError) -> bool {
    if err.origin == client::CodexErrorOrigin::WebSocketHandshake {
        if err.detail.as_deref() == Some(websocket::WEBSOCKET_PROXY_TUNNEL_REJECTED_DETAIL) {
            return false;
        }
        return err.status == 0 || matches!(err.status, 429 | 500 | 502 | 503 | 504 | 529);
    }
    if err.detail.as_deref() == Some(websocket::WEBSOCKET_CONNECTION_LIFETIME_DETAIL) {
        return true;
    }
    if err.detail.as_deref() == Some(websocket::WEBSOCKET_KEEPALIVE_FAILURE_DETAIL) {
        return true;
    }
    is_websocket_response_timeout(err)
        || websocket::is_stream_transport_error(err)
        || matches!(err.status, 429 | 500 | 502 | 503 | 504 | 529)
        || (err.status == 0 && retryable_live_message(codex_error_message(err)))
}

fn post_output_stream_interrupted(err: &client::CodexError) -> bool {
    if err.status != 0 {
        return false;
    }

    match err.origin {
        client::CodexErrorOrigin::Http => client::retryable_http_stream_error(err),
        client::CodexErrorOrigin::WebSocket => retryable_live_start_codex_error(err),
        _ => false,
    }
}

fn is_missing_previous_response_error(err: &client::CodexError) -> bool {
    matches!(
        err.detail.as_deref(),
        Some("previous_response_not_found")
            | Some(websocket::WEBSOCKET_CONTINUATION_SOCKET_MISSING_DETAIL)
    )
}

fn drop_live_continuation_for_retry(continuation: &mut Option<ContinuationReservation>) -> bool {
    if continuation
        .as_ref()
        .and_then(|reservation| reservation.candidate().previous_response_id.as_deref())
        .is_none()
    {
        return false;
    }

    if let Some(reservation) = continuation.as_ref() {
        *continuation = Some(reservation.full_context_retry());
    }
    true
}

fn retryable_live_message(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    [
        "overloaded",
        "rate limit",
        "you can retry your request",
        "temporarily unavailable",
        "timed out",
        "connection closed",
        "connection reset",
        "broken pipe",
        "epipe",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

fn codex_event_failure_error(
    failure: &events::CodexEventFailure,
    origin: client::CodexErrorOrigin,
) -> client::CodexError {
    client::CodexError {
        status: failure.status,
        message: failure.message.clone(),
        detail: Some(failure.message.clone()),
        retry_after: failure.retry_after.clone(),
        usage_limit: None,
        origin,
    }
}

fn codex_stream_error_type(err: &client::CodexError) -> &'static str {
    match err.status {
        429 => "rate_limit_error",
        529 => "overloaded_error",
        _ if codex_error_message(err)
            .to_lowercase()
            .contains("overloaded") =>
        {
            "overloaded_error"
        }
        _ => "api_error",
    }
}

#[allow(clippy::too_many_arguments)]
fn update_continuation_from_upstream(
    session_id: Option<&str>,
    continuation: &ContinuationReservation,
    compaction_attempt: Option<CompactionAttempt>,
    request_body: &translate::request::ResponsesRequest,
    upstream_body: &[u8],
    socket_id: Option<u64>,
    compact_boundary: bool,
) {
    match finish_metadata_from_upstream(upstream_body) {
        Ok(Some(finish)) if finish.continuation_eligible => {
            if compact_boundary {
                activate_compaction(
                    session_id,
                    compaction_attempt,
                    &request_body.model,
                    &finish.output_items,
                );
            }
            record_continuation_for_owner(
                continuation,
                request_body,
                finish.response_id.as_deref(),
                socket_id,
                &finish.output_items,
            );
        }
        _ => {
            abort_compaction_attempt(session_id, compaction_attempt);
            abort_continuation_for_owner(continuation);
        }
    }
}

// ---------------------------------------------------------------------------
// Error mapping
// ---------------------------------------------------------------------------

/// Answer a spent subscription window with the rate limit headers the client
/// reads, so it can name the exhausted window and show when it reopens.
///
/// `Retry-After` is deliberately absent: clients sleep for its full value, and
/// here that is hours. `x-should-retry: false` stops the retry loop instead,
/// which is the honest signal — a spent window does not reopen on a backoff.
fn usage_limit_response(limit: &events::CodexUsageLimit) -> Response {
    let mut headers = HeaderMap::new();
    headers.insert(
        HeaderName::from_static("x-should-retry"),
        HeaderValue::from_static("false"),
    );
    headers.insert(
        HeaderName::from_static("anthropic-ratelimit-unified-status"),
        HeaderValue::from_static("rejected"),
    );
    if let Some(resets_at) = limit.resets_at
        && let Ok(value) = HeaderValue::from_str(&resets_at.to_string())
    {
        headers.insert(
            HeaderName::from_static("anthropic-ratelimit-unified-reset"),
            value,
        );
    }
    if let Some(window) = limit.window {
        headers.insert(
            HeaderName::from_static("anthropic-ratelimit-unified-representative-claim"),
            HeaderValue::from_static(window.claim()),
        );
    }

    (
        headers,
        json_error(
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit_error",
            &limit.message,
        ),
    )
        .into_response()
}

fn map_codex_error_to_response(err: &client::CodexError) -> Response {
    if let Some(limit) = err.usage_limit.as_ref() {
        return usage_limit_response(limit);
    }
    let message = codex_error_message(err);
    if is_context_window_overflow(message) {
        return map_codex_failure_to_response(message);
    }
    if err.detail.as_deref() == Some(EMPTY_CODEX_COMPLETION_DETAIL) {
        return json_error(StatusCode::SERVICE_UNAVAILABLE, "api_error", &err.message);
    }

    match err.status {
        401 => json_error(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            err.detail.as_deref().unwrap_or("Authentication failed"),
        ),
        403 => json_error(
            StatusCode::FORBIDDEN,
            "permission_error",
            err.detail.as_deref().unwrap_or("Permission denied"),
        ),
        429 => {
            let response = json_error(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_error",
                &err.message,
            );
            if let Some(retry_after) = err.retry_after.as_deref() {
                ([(http::header::RETRY_AFTER, retry_after)], response).into_response()
            } else {
                response
            }
        }
        status @ (400..=599) => {
            let response = json_error(
                StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY),
                if status == 529 {
                    "overloaded_error"
                } else {
                    "api_error"
                },
                codex_error_message(err),
            );
            if let Some(retry_after) = err.retry_after.as_deref() {
                ([(http::header::RETRY_AFTER, retry_after)], response).into_response()
            } else {
                response
            }
        }
        _ => json_error(
            StatusCode::BAD_GATEWAY,
            "api_error",
            codex_error_message(err),
        ),
    }
}

fn map_codex_failure_to_response(message: &str) -> Response {
    if is_context_window_overflow(message) {
        json_error(StatusCode::PAYLOAD_TOO_LARGE, "request_too_large", message)
    } else {
        json_error(StatusCode::BAD_GATEWAY, "api_error", message)
    }
}

fn map_codex_event_failure_to_response(failure: &events::CodexEventFailure) -> Response {
    let status = StatusCode::from_u16(failure.client_status()).unwrap_or(StatusCode::BAD_GATEWAY);
    let response = json_error(status, failure.client_error_type(), &failure.message);
    if let Some(retry_after) = failure.retry_after.as_deref() {
        ([(http::header::RETRY_AFTER, retry_after)], response).into_response()
    } else {
        response
    }
}

fn is_context_window_overflow(message: &str) -> bool {
    message.to_ascii_lowercase().contains("context window")
}

fn codex_error_message(err: &client::CodexError) -> &str {
    if err.status == 0 || websocket::is_connection_lifetime_error(err) {
        err.message.as_str()
    } else {
        err.detail.as_deref().unwrap_or("Upstream error")
    }
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

pub(crate) struct CodexCli;

impl CliHandlers for CodexCli {
    fn login(&self) -> Result<(), anyhow::Error> {
        let tokens = run_browser_login()?;
        let store = file_store();
        let manager = CodexAuthManager::new(store);
        let saved = manager.persist_initial_tokens(&tokens)?;
        print!(
            "{}",
            format_auth_saved_output(&manager.store.auth_path(), saved.account_id.as_deref())
        );
        Ok(())
    }

    fn device(&self) -> Result<(), anyhow::Error> {
        let tokens = DeviceAuthClient::new().run()?;
        let store = file_store();
        let manager = CodexAuthManager::new(store);
        let saved = manager.persist_initial_tokens(&tokens)?;
        print!(
            "{}",
            format_auth_saved_output(&manager.store.auth_path(), saved.account_id.as_deref())
        );
        Ok(())
    }

    fn status(&self) -> Result<(), anyhow::Error> {
        let store = file_store();
        let stored = store.load_auth()?;
        match stored {
            Some(auth) => {
                println!(
                    "Account: {}",
                    auth.account_id.as_deref().unwrap_or("(none)")
                );
                println!("{}", format_expiry(auth.expires, now_ms()));
                println!("Storage: {}", store.auth_path());
                Ok(())
            }
            None => {
                anyhow::bail!("Not authenticated");
            }
        }
    }

    fn logout(&self) -> Result<(), anyhow::Error> {
        let store = file_store();
        store.clear_auth()?;
        println!("Logged out");
        Ok(())
    }
}

pub(crate) static CODEX_CLI: CodexCli = CodexCli;

// ---------------------------------------------------------------------------
// CLI helpers
// ---------------------------------------------------------------------------

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn format_expiry(expires: u64, now: u64) -> String {
    let remaining = (i128::from(expires) - i128::from(now)).div_euclid(1000);
    let iso = time::OffsetDateTime::from_unix_timestamp_nanos(i128::from(expires) * 1_000_000)
        .ok()
        .and_then(|dt| {
            let fmt = time::format_description::parse_borrowed::<2>(
                "[year]-[month]-[day]T[hour]:[minute]:[second].[subsecond digits:3]Z",
            )
            .ok()?;
            dt.format(&fmt).ok()
        })
        .unwrap_or_else(|| "invalid".to_string());
    format!("Expires: {iso} (in {remaining}s)")
}

fn format_auth_saved_output(auth_path: &str, account_id: Option<&str>) -> String {
    let mut out = format!("Auth saved in {auth_path}\n");
    if let Some(account_id) = account_id {
        out.push_str(&format!("Account: {account_id}\n"));
    }
    out
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use futures_util::{SinkExt, StreamExt};
    use http_body_util::BodyExt;
    use tokio::net::{TcpListener, TcpStream};
    use tokio_tungstenite::tungstenite::Message;

    use super::*;

    fn live_test_request(text: &str) -> translate::request::ResponsesRequest {
        translate::request::ResponsesRequest {
            model: "gpt-5.6-sol".to_string(),
            instructions: None,
            input: vec![translate::request::ResponsesInputItem::Message {
                role: "user".to_string(),
                content: vec![translate::request::ResponsesContentPart::InputText {
                    text: text.to_string(),
                }],
            }],
            tools: None,
            tool_choice: None,
            store: false,
            stream: true,
            parallel_tool_calls: true,
            include: None,
            client_metadata: None,
            service_tier: None,
            prompt_cache_key: None,
            text: translate::request::ResponsesText {
                verbosity: None,
                format: None,
            },
            reasoning: None,
        }
    }

    fn live_test_context(session_id: &str) -> RequestContext {
        RequestContext {
            req_id: format!("request-{session_id}"),
            session_id: Some(session_id.to_string()),
            session_seq: None,
            provider: "codex".to_string(),
            traffic: None,
            monitor: None,
        }
    }

    fn authenticated_live_test_client(base_url: String) -> Arc<CodexHttpClient> {
        let client = CodexHttpClient::new_for_test(
            reqwest::Client::builder().no_proxy().build().unwrap(),
            base_url,
            1_000,
            1_000,
            0,
        );
        client
            .auth_manager()
            .set_test_auth(auth::token_store::StoredAuth {
                access: "test".to_string(),
                refresh: String::new(),
                expires: u64::MAX,
                account_id: Some("acct".to_string()),
            });
        Arc::new(client)
    }

    async fn next_live_websocket_request(
        websocket: &mut tokio_tungstenite::WebSocketStream<TcpStream>,
    ) -> serde_json::Value {
        loop {
            match websocket.next().await {
                Some(Ok(Message::Ping(payload))) => {
                    websocket.send(Message::Pong(payload)).await.unwrap();
                }
                Some(Ok(Message::Text(text))) => return serde_json::from_str(&text).unwrap(),
                other => panic!("unexpected WebSocket request frame: {other:?}"),
            }
        }
    }

    async fn emit_live_event(
        websocket: &mut tokio_tungstenite::WebSocketStream<TcpStream>,
        event: &serde_json::Value,
    ) {
        websocket
            .send(Message::Text(event.to_string()))
            .await
            .unwrap();
    }

    fn upstream_sse(events: &[serde_json::Value]) -> Vec<u8> {
        let mut bytes = Vec::new();
        for event in events {
            bytes.extend_from_slice(format!("data: {event}\n\n").as_bytes());
        }
        bytes
    }

    #[test]
    fn terminal_only_completed_upstream_is_empty_completion() {
        let body = upstream_sse(&[serde_json::json!({
            "type": "response.completed",
            "response": {"id": "resp_1", "status": "completed", "incomplete_details": null, "usage": {"input_tokens": 5, "output_tokens": 0}}
        })]);
        assert!(is_empty_codex_success_completion(&body));
    }

    #[test]
    fn terminal_only_done_upstream_is_empty_completion() {
        let body = upstream_sse(&[serde_json::json!({
            "type": "response.done",
            "response": {"id": "resp_1", "usage": {}}
        })]);
        assert!(is_empty_codex_success_completion(&body));
    }

    #[test]
    fn empty_message_item_is_empty_completion() {
        let body = upstream_sse(&[
            serde_json::json!({
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"type": "message", "id": "msg_1"}
            }),
            serde_json::json!({
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {"type": "message"}
            }),
            serde_json::json!({
                "type": "response.completed",
                "response": {"id": "resp_1", "usage": {}}
            }),
        ]);
        assert!(is_empty_codex_success_completion(&body));
    }

    #[test]
    fn upstream_with_text_is_not_empty_completion() {
        let body = upstream_sse(&[
            serde_json::json!({
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"type": "message", "id": "msg_1"}
            }),
            serde_json::json!({
                "type": "response.output_text.delta",
                "output_index": 0,
                "delta": "hello"
            }),
            serde_json::json!({
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {"type": "message"}
            }),
            serde_json::json!({
                "type": "response.completed",
                "response": {"id": "resp_1", "usage": {}}
            }),
        ]);
        assert!(!is_empty_codex_success_completion(&body));
    }

    #[test]
    fn upstream_with_tool_call_is_not_empty_completion() {
        let body = upstream_sse(&[
            serde_json::json!({
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"type": "function_call", "call_id": "call_1", "name": "Read", "arguments": ""}
            }),
            serde_json::json!({
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {"type": "function_call", "call_id": "call_1", "name": "Read", "arguments": "{}"}
            }),
            serde_json::json!({
                "type": "response.completed",
                "response": {"id": "resp_1", "usage": {}}
            }),
        ]);
        assert!(!is_empty_codex_success_completion(&body));
    }

    #[test]
    fn terminal_only_incomplete_upstream_is_not_empty_completion() {
        let body = upstream_sse(&[serde_json::json!({
            "type": "response.incomplete",
            "response": {"id": "resp_1", "incomplete_details": {"reason": "max_output_tokens"}, "usage": {}}
        })]);
        assert!(!is_empty_codex_success_completion(&body));
    }

    #[test]
    fn upstream_without_terminal_event_is_not_empty_completion() {
        assert!(!is_empty_codex_success_completion(&upstream_sse(&[])));
    }

    fn request_with_tools(tools: serde_json::Value) -> MessagesRequest {
        serde_json::from_value(serde_json::json!({
            "model": "gpt-5.6-luna",
            "messages": [{"role":"user", "content":"find it"}],
            "tools": tools
        }))
        .unwrap()
    }

    #[test]
    fn web_search_requests_leave_lite_lane_and_upgrade_luna() {
        let body = request_with_tools(serde_json::json!([
            {"type":"web_search_20250305", "name":"web_search"}
        ]));
        for (resolved, expected) in [
            ("gpt-5.6-luna", "gpt-5.6-sol"),
            ("gpt-5.6-sol", "gpt-5.6-sol"),
            ("gpt-5.6-terra", "gpt-5.6-terra"),
            ("gpt-6-luna", "gpt-6-sol"),
            ("gpt-6-sol", "gpt-6-sol"),
            ("gpt-6.1-sol", "gpt-6.1-sol"),
            ("gpt-6-astra", "gpt-6-astra"),
            ("gpt-5.4", "gpt-5.4"),
        ] {
            let mut model = resolved.to_string();
            let lite = apply_model_lane_for_request(&mut model, &body);
            assert!(!lite, "{resolved} with web_search must use the full lane");
            assert_eq!(model, expected);
        }
    }

    #[test]
    fn requests_without_web_search_keep_model_and_lite_lane() {
        let body = request_with_tools(serde_json::json!([
            {"name":"Bash", "input_schema":{}}
        ]));
        for (resolved, lite_expected) in [
            ("gpt-5.6-luna", true),
            ("gpt-5.6-sol", true),
            ("gpt-6-luna", true),
            ("gpt-6-sol", true),
            ("gpt-6.1-sol", true),
            ("gpt-6-astra", true),
            ("gpt-5.4", false),
        ] {
            let mut model = resolved.to_string();
            let lite = apply_model_lane_for_request(&mut model, &body);
            assert_eq!(model, resolved, "model must not change without web_search");
            assert_eq!(lite, lite_expected);
        }
    }

    #[test]
    fn generation_timing_ignores_control_events() {
        assert!(!codex_generation_event(&serde_json::json!({
            "type": "codex.rate_limits"
        })));
        assert!(!codex_generation_event(&serde_json::json!({
            "type": "keepalive"
        })));
        assert!(codex_generation_event(&serde_json::json!({
            "type": "response.created"
        })));
    }

    #[test]
    fn live_stream_progress_records_terminal_usage() {
        let monitor = crate::monitor::MonitorHandle::new(10);
        monitor.request_started(
            "request",
            None,
            None,
            crate::monitor::EndpointKind::Messages,
        );
        let ctx = RequestContext {
            req_id: "request".to_string(),
            session_id: None,
            session_seq: None,
            provider: "codex".to_string(),
            traffic: None,
            monitor: Some(monitor.clone()),
        };
        let chunk = b"event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"input_tokens\":12,\"output_tokens\":48}}\n\n";

        record_live_stream_progress(&ctx, chunk);

        let state = monitor.snapshot();
        assert_eq!(state.active[0].input_tokens, Some(12));
        assert_eq!(state.active[0].output_tokens, Some(48));
    }

    #[tokio::test]
    async fn live_stream_response_emits_downstream_frames_before_terminal_event() {
        use http_body_util::BodyExt as _;

        let body = request_with_tools(serde_json::json!([]));
        let request_body = translate_request(
            &body,
            TranslateOptions {
                session_id: None,
                service_tier: None,
                model: "gpt-5.6-sol".to_string(),
                use_responses_lite: true,
            },
        )
        .unwrap();
        let ctx = RequestContext {
            req_id: "incremental-http".to_string(),
            session_id: None,
            session_seq: None,
            provider: "codex".to_string(),
            traffic: None,
            monitor: None,
        };
        let (tx, rx) = tokio::sync::mpsc::channel(8);
        tx.send(Ok(serde_json::json!({"type": "keepalive"})))
            .await
            .unwrap();
        tx.send(Ok(serde_json::json!({
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {"type": "message", "id": "msg_up"}
        })))
        .await
        .unwrap();
        tx.send(Ok(serde_json::json!({
            "type": "response.output_text.delta",
            "output_index": 0,
            "delta": "first"
        })))
        .await
        .unwrap();

        let (rx, _) = websocket::CodexWebSocketEventStream::pending(rx);
        let continuation = ContinuationReservation::for_owner_turn(None, None);
        let response = match live_stream_response_once(
            rx,
            "msg_test".to_string(),
            "claude-opus-4-8",
            ctx,
            continuation,
            request_body,
            LiveStreamCompaction {
                compact_boundary: false,
                attempt: None,
            },
            config::CodexTransport::WebSocket,
            false,
        )
        .await
        {
            LiveStreamStart::Response(response) => response,
            LiveStreamStart::Retry { error, .. } => panic!("unexpected retry: {error}"),
        };
        let mut body = response.into_body();
        let first = tokio::time::timeout(Duration::from_millis(200), body.frame())
            .await
            .expect("initial downstream frame must be available immediately")
            .unwrap()
            .unwrap()
            .into_data()
            .unwrap();
        let first = String::from_utf8(first.to_vec()).unwrap();
        assert!(first.contains("event: message_start"));
        assert!(first.contains("event: ping"));
        assert!(first.contains("event: content_block_start"));
        assert!(first.contains("event: content_block_delta"));

        tx.send(Ok(serde_json::json!({
            "type": "response.output_text.delta",
            "output_index": 0,
            "delta": "second"
        })))
        .await
        .unwrap();
        let second = tokio::time::timeout(Duration::from_millis(200), body.frame())
            .await
            .expect("text delta must arrive before the terminal event")
            .unwrap()
            .unwrap()
            .into_data()
            .unwrap();
        assert!(
            String::from_utf8(second.to_vec())
                .unwrap()
                .contains("event: content_block_delta")
        );

        for payload in [
            serde_json::json!({
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {"type": "message"}
            }),
            serde_json::json!({
                "type": "response.completed",
                "response": {
                    "id": "resp_1",
                    "status": "completed",
                    "incomplete_details": null,
                    "usage": {"input_tokens": 1, "output_tokens": 1}
                }
            }),
        ] {
            tx.send(Ok(payload)).await.unwrap();
        }
        drop(tx);
        while let Some(frame) = body.frame().await {
            frame.unwrap();
        }
    }

    #[tokio::test]
    async fn live_stream_transport_failure_after_semantic_output_leaves_stream_incomplete() {
        assert_transport_failure_after_semantic_output_leaves_stream_incomplete(
            vec![
                serde_json::json!({
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {"type": "message", "id": "msg_up"}
                }),
                serde_json::json!({
                    "type": "response.output_text.delta",
                    "output_index": 0,
                    "delta": "first"
                }),
            ],
            "WebSocket idle timeout after 300000ms",
            websocket::WEBSOCKET_RESPONSE_IDLE_TIMEOUT_DETAIL,
        )
        .await;
    }

    async fn assert_transport_failure_after_semantic_output_leaves_stream_incomplete(
        initial_events: Vec<serde_json::Value>,
        message: &str,
        detail: &str,
    ) {
        assert_stream_interruption_after_semantic_output_leaves_stream_incomplete(
            initial_events,
            Some(client::CodexError {
                status: 0,
                message: message.to_string(),
                detail: Some(detail.to_string()),
                retry_after: None,
                usage_limit: None,
                origin: client::CodexErrorOrigin::WebSocket,
            }),
            message,
        )
        .await;
    }

    async fn assert_eof_after_semantic_output_leaves_stream_incomplete(
        initial_events: Vec<serde_json::Value>,
    ) {
        let message = "Upstream event stream closed before terminal Codex response event";
        assert_stream_interruption_after_semantic_output_leaves_stream_incomplete(
            initial_events,
            None,
            message,
        )
        .await;
    }

    async fn assert_stream_interruption_after_semantic_output_leaves_stream_incomplete(
        initial_events: Vec<serde_json::Value>,
        interruption: Option<client::CodexError>,
        expected_failure: &str,
    ) {
        use http_body_util::BodyExt as _;

        let body = request_with_tools(serde_json::json!([]));
        let request_body = translate_request(
            &body,
            TranslateOptions {
                session_id: None,
                service_tier: None,
                model: "gpt-5.6-sol".to_string(),
                use_responses_lite: true,
            },
        )
        .unwrap();
        let ctx = RequestContext {
            req_id: "stream-outcome-failure".to_string(),
            session_id: None,
            session_seq: None,
            provider: "codex".to_string(),
            traffic: None,
            monitor: None,
        };
        let (tx, rx) = tokio::sync::mpsc::channel(8);
        for event in initial_events {
            tx.send(Ok(event)).await.unwrap();
        }

        let (rx, _) = websocket::CodexWebSocketEventStream::pending(rx);
        let continuation = ContinuationReservation::for_owner_turn(None, None);
        let response = match live_stream_response_once(
            rx,
            "msg_test".to_string(),
            "claude-opus-4-8",
            ctx,
            continuation,
            request_body,
            LiveStreamCompaction {
                compact_boundary: false,
                attempt: None,
            },
            config::CodexTransport::WebSocket,
            false,
        )
        .await
        {
            LiveStreamStart::Response(response) => response,
            LiveStreamStart::Retry { error, .. } => panic!("unexpected retry: {error}"),
        };
        let outcome = response
            .extensions()
            .get::<ResponseOutcome>()
            .cloned()
            .expect("remaining stream must expose an outcome");
        let mut body = response.into_body();

        if let Some(error) = interruption {
            tx.send(Err(error)).await.unwrap();
        }
        drop(tx);

        let mut downstream = Vec::new();
        let mut body_error = None;
        while let Some(frame) = body.frame().await {
            match frame {
                Ok(frame) => {
                    if let Ok(data) = frame.into_data() {
                        downstream.extend_from_slice(&data);
                    }
                }
                Err(error) => {
                    assert!(
                        body_error.is_none(),
                        "stream emitted more than one body error"
                    );
                    body_error = Some(error.to_string());
                }
            }
        }
        let downstream = String::from_utf8_lossy(&downstream);
        assert!(downstream.contains("event: content_block_start"));
        assert!(!downstream.contains("event: error"));
        assert!(
            downstream.matches("event: content_block_start").count()
                > downstream.matches("event: content_block_stop").count(),
            "at least one content block must remain open at the transport boundary"
        );
        assert!(!downstream.contains("event: message_stop"));
        assert!(
            body_error
                .as_deref()
                .is_some_and(|message| message.contains(expected_failure)),
            "stream must surface the upstream interruption as a body error: {body_error:?}"
        );
        assert_eq!(outcome.failure().as_deref(), Some(expected_failure));
    }

    #[tokio::test]
    async fn transport_failure_after_completed_tool_call_finishes_without_body_error() {
        use http_body_util::BodyExt as _;

        let body = request_with_tools(serde_json::json!([]));
        let request_body = translate_request(
            &body,
            TranslateOptions {
                session_id: None,
                service_tier: None,
                model: "gpt-5.6-sol".to_string(),
                use_responses_lite: true,
            },
        )
        .unwrap();
        let ctx = RequestContext {
            req_id: "completed-tool-stream-interruption".to_string(),
            session_id: None,
            session_seq: None,
            provider: "codex".to_string(),
            traffic: None,
            monitor: None,
        };
        let (tx, rx) = tokio::sync::mpsc::channel(8);
        for event in [
            serde_json::json!({
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"type": "function_call", "call_id": "call_1", "name": "Bash"}
            }),
            serde_json::json!({
                "type": "response.function_call_arguments.delta",
                "output_index": 0,
                "delta": "{\"command\":\"pwd\"}"
            }),
            serde_json::json!({
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "Bash",
                    "arguments": "{\"command\":\"pwd\"}"
                }
            }),
        ] {
            tx.send(Ok(event)).await.unwrap();
        }

        let (rx, _) = websocket::CodexWebSocketEventStream::pending(rx);
        let response = match live_stream_response_once(
            rx,
            "msg_test".to_string(),
            "claude-opus-4-8",
            ctx,
            ContinuationReservation::for_owner_turn(None, None),
            request_body,
            LiveStreamCompaction {
                compact_boundary: false,
                attempt: None,
            },
            config::CodexTransport::WebSocket,
            false,
        )
        .await
        {
            LiveStreamStart::Response(response) => response,
            LiveStreamStart::Retry { error, .. } => panic!("unexpected retry: {error}"),
        };
        let outcome = response
            .extensions()
            .get::<ResponseOutcome>()
            .cloned()
            .expect("remaining stream must expose an outcome");
        let mut body = response.into_body();
        tx.send(Err(client::CodexError {
            status: 0,
            message: "WebSocket stream error: connection reset".to_string(),
            detail: Some(websocket::WEBSOCKET_STREAM_TRANSPORT_ERROR_DETAIL.to_string()),
            retry_after: None,
            usage_limit: None,
            origin: client::CodexErrorOrigin::WebSocket,
        }))
        .await
        .unwrap();
        drop(tx);

        let mut downstream = Vec::new();
        while let Some(frame) = body.frame().await {
            let frame = frame.expect("a completed tool call must close as a valid SSE stream");
            if let Ok(data) = frame.into_data() {
                downstream.extend_from_slice(&data);
            }
        }
        let downstream = String::from_utf8_lossy(&downstream);
        assert!(downstream.contains(r#""type":"tool_use""#));
        assert!(downstream.contains(r#""stop_reason":"tool_use""#));
        assert!(downstream.contains("event: message_stop"));
        assert!(!downstream.contains("event: error"));
        assert_eq!(outcome.failure(), None);
    }

    #[tokio::test]
    async fn transport_failure_after_completed_reasoning_summary_leaves_stream_incomplete() {
        assert_transport_failure_after_semantic_output_leaves_stream_incomplete(
            vec![
                serde_json::json!({
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque"}
                }),
                serde_json::json!({
                    "type": "response.reasoning_summary_text.delta",
                    "output_index": 0,
                    "delta": "plan"
                }),
                serde_json::json!({
                    "type": "response.output_item.done",
                    "output_index": 0,
                    "item": {"type": "reasoning", "id": "rs_1"}
                }),
                serde_json::json!({
                    "type": "response.output_item.added",
                    "output_index": 1,
                    "item": {"type": "reasoning", "id": "rs_2", "encrypted_content": "opaque-2"}
                }),
                serde_json::json!({
                    "type": "response.reasoning_summary_text.delta",
                    "output_index": 1,
                    "delta": "verify"
                }),
                serde_json::json!({
                    "type": "response.output_item.done",
                    "output_index": 1,
                    "item": {"type": "reasoning", "id": "rs_2"}
                }),
            ],
            "WebSocket stream error: WebSocket protocol error: Connection reset without closing handshake",
            websocket::WEBSOCKET_STREAM_TRANSPORT_ERROR_DETAIL,
        )
        .await;
    }

    #[tokio::test]
    async fn transport_failure_after_signature_only_reasoning_leaves_stream_incomplete() {
        assert_transport_failure_after_semantic_output_leaves_stream_incomplete(
            vec![
                serde_json::json!({
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque"}
                }),
                serde_json::json!({
                    "type": "response.output_item.done",
                    "output_index": 0,
                    "item": {"type": "reasoning", "id": "rs_1"}
                }),
            ],
            "WebSocket stream error: WebSocket protocol error: Connection reset without closing handshake",
            websocket::WEBSOCKET_STREAM_TRANSPORT_ERROR_DETAIL,
        )
        .await;
    }

    fn reasoning_web_search_deferred_events(with_summary: bool) -> Vec<serde_json::Value> {
        let mut events = vec![serde_json::json!({
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque"}
        })];
        if with_summary {
            events.push(serde_json::json!({
                "type": "response.reasoning_summary_text.delta",
                "output_index": 0,
                "delta": "plan"
            }));
        }
        events.extend([
            serde_json::json!({
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {"type": "reasoning", "id": "rs_1"}
            }),
            serde_json::json!({
                "type": "response.output_item.added",
                "output_index": 1,
                "item": {"type": "web_search_call", "id": "ws_1"}
            }),
            serde_json::json!({
                "type": "response.output_item.done",
                "output_index": 1,
                "item": {
                    "type": "web_search_call",
                    "id": "ws_1",
                    "action": {"query": "claude-code-proxy"}
                }
            }),
            serde_json::json!({
                "type": "response.output_item.added",
                "output_index": 2,
                "item": {"type": "message", "id": "msg_up"}
            }),
            serde_json::json!({
                "type": "response.output_text.delta",
                "output_index": 2,
                "delta": "deferred answer"
            }),
            serde_json::json!({
                "type": "response.output_item.done",
                "output_index": 2,
                "item": {"type": "message", "id": "msg_up"}
            }),
        ]);
        events
    }

    #[tokio::test]
    async fn transport_failure_during_deferred_web_search_keeps_reasoning_open() {
        assert_transport_failure_after_semantic_output_leaves_stream_incomplete(
            reasoning_web_search_deferred_events(true),
            "WebSocket stream error: WebSocket protocol error: Connection reset without closing handshake",
            websocket::WEBSOCKET_STREAM_TRANSPORT_ERROR_DETAIL,
        )
        .await;
    }

    #[tokio::test]
    async fn eof_during_deferred_web_search_keeps_reasoning_open() {
        assert_eof_after_semantic_output_leaves_stream_incomplete(
            reasoning_web_search_deferred_events(true),
        )
        .await;
    }

    #[tokio::test]
    async fn transport_failure_during_signature_only_web_search_keeps_reasoning_open() {
        assert_transport_failure_after_semantic_output_leaves_stream_incomplete(
            reasoning_web_search_deferred_events(false),
            "WebSocket stream error: WebSocket protocol error: Connection reset without closing handshake",
            websocket::WEBSOCKET_STREAM_TRANSPORT_ERROR_DETAIL,
        )
        .await;
    }

    #[tokio::test]
    async fn eof_during_signature_only_web_search_keeps_reasoning_open() {
        assert_eof_after_semantic_output_leaves_stream_incomplete(
            reasoning_web_search_deferred_events(false),
        )
        .await;
    }

    #[tokio::test]
    async fn transport_failure_during_buffered_web_search_retries_before_downstream_output() {
        let body = request_with_tools(serde_json::json!([]));
        let request_body = translate_request(
            &body,
            TranslateOptions {
                session_id: None,
                service_tier: None,
                model: "gpt-5.6-sol".to_string(),
                use_responses_lite: true,
            },
        )
        .unwrap();
        let ctx = RequestContext {
            req_id: "buffered-web-search-retry".to_string(),
            session_id: None,
            session_seq: None,
            provider: "codex".to_string(),
            traffic: None,
            monitor: None,
        };
        let (tx, rx) = tokio::sync::mpsc::channel(16);
        for event in [
            serde_json::json!({"type": "response.created"}),
            serde_json::json!({
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"type": "web_search_call", "id": "ws_1"}
            }),
            serde_json::json!({
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "web_search_call",
                    "id": "ws_1",
                    "action": {"query": "claude-code-proxy"}
                }
            }),
            serde_json::json!({
                "type": "response.output_item.added",
                "output_index": 1,
                "item": {"type": "message", "id": "msg_up"}
            }),
            serde_json::json!({
                "type": "response.output_text.delta",
                "output_index": 1,
                "delta": "deferred answer"
            }),
            serde_json::json!({
                "type": "response.output_item.done",
                "output_index": 1,
                "item": {"type": "message", "id": "msg_up"}
            }),
        ] {
            tx.send(Ok(event)).await.unwrap();
        }
        let message = "WebSocket stream error: connection reset";
        tx.send(Err(client::CodexError {
            status: 0,
            message: message.to_string(),
            detail: Some(websocket::WEBSOCKET_STREAM_TRANSPORT_ERROR_DETAIL.to_string()),
            retry_after: None,
            usage_limit: None,
            origin: client::CodexErrorOrigin::WebSocket,
        }))
        .await
        .unwrap();
        drop(tx);

        let (rx, _) = websocket::CodexWebSocketEventStream::pending(rx);
        let continuation = ContinuationReservation::for_owner_turn(None, None);
        match live_stream_response_once(
            rx,
            "msg_test".to_string(),
            "claude-opus-4-8",
            ctx,
            continuation,
            request_body,
            LiveStreamCompaction {
                compact_boundary: false,
                attempt: None,
            },
            config::CodexTransport::WebSocket,
            false,
        )
        .await
        {
            LiveStreamStart::Retry { error, .. } => {
                assert_eq!(error.message, message);
                assert_eq!(error.origin, client::CodexErrorOrigin::WebSocket);
            }
            LiveStreamStart::Response(_) => {
                panic!("buffered web search must remain retryable before downstream output")
            }
        }
    }

    #[test]
    fn supported_models_includes_fast_variants() {
        let provider = CodexProvider::new();
        let models = provider.supported_models();
        assert!(models.contains(&"gpt-5.6-sol".to_string()));
        assert!(models.contains(&"gpt-5.6-sol-fast".to_string()));
        assert!(models.contains(&"gpt-5.6-terra".to_string()));
        assert!(models.contains(&"gpt-5.6-luna".to_string()));
        assert!(models.contains(&"gpt-6-luna".to_string()));
        assert!(models.contains(&"gpt-6-luna-fast".to_string()));
        assert!(models.contains(&"gpt-6-sol".to_string()));
        assert!(models.contains(&"gpt-6-sol-fast".to_string()));
        assert!(models.contains(&"gpt-6.1-sol".to_string()));
        assert!(models.contains(&"gpt-6.1-sol-fast".to_string()));
        assert!(models.contains(&"gpt-6-astra".to_string()));
        assert!(models.contains(&"gpt-5.4".to_string()));
        assert!(models.contains(&"gpt-5.4-mini".to_string()));
    }

    #[test]
    fn format_auth_saved_output_with_account() {
        assert_eq!(
            format_auth_saved_output("/tmp/auth.json", Some("acct_1")),
            "Auth saved in /tmp/auth.json\nAccount: acct_1\n"
        );
    }

    #[test]
    fn format_auth_saved_output_without_account() {
        assert_eq!(
            format_auth_saved_output("/tmp/auth.json", None),
            "Auth saved in /tmp/auth.json\n"
        );
    }

    #[test]
    fn format_expiry_with_future_expiry() {
        // 2100-01-01T00:00:00Z in ms
        let expires = 4102444800000;
        let now = 4102444790000; // 10s before
        let output = format_expiry(expires, now);
        assert!(output.starts_with("Expires: 2100-01-01T00:00:00.000Z (in "));
        assert!(output.ends_with("s)"));
    }

    #[test]
    fn format_expiry_with_past_expiry() {
        // 2000-01-01T00:00:00Z in ms
        let expires = 946684800000;
        let now = 946684810000; // 10s after
        let output = format_expiry(expires, now);
        assert!(output.starts_with("Expires: 2000-01-01T00:00:00.000Z (in -"));
    }

    #[tokio::test]
    async fn live_upstream_status_and_retry_after_are_preserved() {
        let err = client::CodexError {
            status: 422,
            message: "invalid request".to_string(),
            detail: Some("invalid request".to_string()),
            retry_after: Some("7".to_string()),
            usage_limit: None,
            origin: client::CodexErrorOrigin::WebSocketHandshake,
        };
        let response = map_codex_error_to_response(&err);
        assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(
            response.headers().get(http::header::RETRY_AFTER).unwrap(),
            "7"
        );
    }

    #[tokio::test]
    async fn statusless_codex_error_returns_source_message() {
        let err = client::CodexError {
            status: 0,
            message: "WebSocket connect error: HTTP error: 502 Bad Gateway".to_string(),
            detail: None,
            retry_after: None,
            usage_limit: None,
            origin: client::CodexErrorOrigin::WebSocket,
        };

        let response = map_codex_error_to_response(&err);
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);

        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            body.pointer("/error/message").and_then(|v| v.as_str()),
            Some("WebSocket connect error: HTTP error: 502 Bad Gateway")
        );
    }

    #[tokio::test]
    async fn empty_live_completion_maps_to_explicit_service_unavailable() {
        let err = empty_live_completion_error(websocket::CodexLiveTransport::WebSocket);

        assert_eq!(err.status, 503);
        assert_eq!(err.detail.as_deref(), Some(EMPTY_CODEX_COMPLETION_DETAIL));
        assert_eq!(err.origin, client::CodexErrorOrigin::WebSocket);
        assert_eq!(
            map_codex_error_to_response(&err).status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
    }

    #[test]
    fn live_start_response_timeouts_use_structured_retry_classification() {
        for detail in [
            websocket::WEBSOCKET_RESPONSE_START_TIMEOUT_DETAIL,
            websocket::WEBSOCKET_RESPONSE_IDLE_TIMEOUT_DETAIL,
        ] {
            let err = client::CodexError {
                status: 0,
                message: "timeout wording does not control retry".to_string(),
                detail: Some(detail.to_string()),
                retry_after: None,
                usage_limit: None,
                origin: client::CodexErrorOrigin::WebSocket,
            };

            assert!(is_websocket_response_timeout(&err));
            assert!(retryable_live_start_codex_error(&err));
            assert!(!live_retry_limit_reached(&err, 0, 0));
            assert!(live_retry_limit_reached(
                &err,
                1,
                MAX_RESPONSE_TIMEOUT_RETRIES
            ));
        }
    }

    #[test]
    fn provider_retry_telemetry_keeps_global_and_timeout_budgets_distinct() {
        let telemetry = provider_retry_telemetry(
            config::CodexTransport::Auto,
            websocket::CodexLiveTransport::WebSocket,
            MAX_RESPONSE_TIMEOUT_RETRIES,
        );

        assert_eq!(telemetry.attempt_scope, "provider");
        assert_eq!(
            telemetry.max_attempts,
            MAX_RETRYABLE_LIVE_STREAM_RETRIES + 1
        );
        assert_eq!(
            telemetry.timeout_retries_used,
            Some(MAX_RESPONSE_TIMEOUT_RETRIES)
        );
    }

    #[test]
    fn continuation_mismatch_log_value_contains_only_safe_structure() {
        let value = continuation_mismatch_log_value(&continuation::ContinuationMismatch {
            mismatch_kind: "item_fingerprint_mismatch",
            expected_prefix_count: 878,
            actual_input_count: 877,
            first_mismatch_index: Some(876),
            expected_item_type: Some("reasoning"),
            actual_item_type: Some("message"),
            diagnostic_coverage: "full",
        });

        assert_eq!(value["mismatchKind"], "item_fingerprint_mismatch");
        assert_eq!(value["expectedPrefixCount"], 878);
        assert_eq!(value["actualInputCount"], 877);
        assert_eq!(value["firstMismatchIndex"], 876);
        assert_eq!(value["expectedItemType"], "reasoning");
        assert_eq!(value["actualItemType"], "message");
        assert_eq!(value["diagnosticCoverage"], "full");
        assert_eq!(value.as_object().map(serde_json::Map::len), Some(7));
        for forbidden in [
            "text",
            "arguments",
            "toolOutput",
            "transcriptFingerprint",
            "hash",
            "sessionId",
        ] {
            assert!(
                value.get(forbidden).is_none(),
                "unexpected field: {forbidden}"
            );
        }
    }

    #[test]
    fn empty_completion_policy_preserves_safe_delta_then_accepts() {
        assert_eq!(
            empty_completion_disposition(true, 0),
            EmptyCompletionDisposition::Retry {
                preserve_continuation: true
            }
        );
        assert_eq!(
            empty_completion_disposition(true, 1),
            EmptyCompletionDisposition::Accept
        );
        assert_eq!(
            empty_completion_disposition(false, 0),
            EmptyCompletionDisposition::Retry {
                preserve_continuation: false
            }
        );
        assert_eq!(
            empty_completion_disposition(false, 1),
            EmptyCompletionDisposition::Exhaust
        );

        let telemetry = empty_completion_retry_telemetry(
            config::CodexTransport::Auto,
            websocket::CodexLiveTransport::WebSocket,
        );
        assert_eq!(telemetry.attempt_scope, "empty_completion");
        assert_eq!(telemetry.max_attempts, 2);
        assert_eq!(telemetry.timeout_retries_used, None);
    }

    #[test]
    fn successful_tool_result_tail_requires_every_block_to_be_valid_and_successful() {
        let request = |content: serde_json::Value| -> MessagesRequest {
            serde_json::from_value(serde_json::json!({
                "model": "gpt-5.6-sol",
                "messages": [{"role": "user", "content": content}]
            }))
            .unwrap()
        };
        let success = request(serde_json::json!([
            {"type":"tool_result","tool_use_id":"tool_1","content":"done"},
            {"type":"tool_result","tool_use_id":"tool_2","content":"done","is_error":false}
        ]));
        assert!(tail_is_all_successful_tool_results(&success));

        let earlier_error = request(serde_json::json!([
            {"type":"tool_result","tool_use_id":"tool_1","content":"failed","is_error":true},
            {"type":"tool_result","tool_use_id":"tool_2","content":"done"}
        ]));
        assert!(!tail_is_all_successful_tool_results(&earlier_error));

        for invalid in [
            serde_json::json!([
                {"type":"tool_result","tool_use_id":"tool_1","content":"done"},
                {"type":"text","text":"continue"}
            ]),
            serde_json::json!([
                {"type":"tool_result","tool_use_id":"","content":"done"}
            ]),
            serde_json::json!([
                {"type":"tool_result","tool_use_id":"tool_1","content":"done","is_error":null}
            ]),
            serde_json::json!([]),
        ] {
            assert!(!tail_is_all_successful_tool_results(&request(invalid)));
        }
    }

    #[test]
    fn internal_continuation_timeout_consumes_provider_timeout_budget() {
        let err = client::CodexError {
            status: 0,
            message: "WebSocket idle timeout after 300000ms".to_string(),
            detail: Some(websocket::WEBSOCKET_RESPONSE_IDLE_TIMEOUT_DETAIL.to_string()),
            retry_after: None,
            usage_limit: None,
            origin: client::CodexErrorOrigin::WebSocket,
        };
        let (tx, rx) = tokio::sync::mpsc::channel(1);
        let (stream, publisher) = websocket::CodexWebSocketEventStream::pending(rx);
        publisher.mark_full_context_retry();
        publisher.mark_response_timeout_retry();
        let retry = provider_retry(&stream, err);
        drop(tx);

        let LiveStreamStart::Retry {
            error,
            response_timeout_retry_attempted,
            ..
        } = retry
        else {
            panic!("expected provider retry");
        };
        let response_timeout_retries = u32::from(response_timeout_retry_attempted);
        assert!(live_retry_limit_reached(
            &error,
            0,
            response_timeout_retries
        ));
    }

    #[test]
    fn response_timeout_classification_requires_websocket_origin() {
        let err = client::CodexError {
            status: 0,
            message: "timeout wording does not control retry".to_string(),
            detail: Some(websocket::WEBSOCKET_RESPONSE_IDLE_TIMEOUT_DETAIL.to_string()),
            retry_after: None,
            usage_limit: None,
            origin: client::CodexErrorOrigin::Http,
        };

        assert!(!is_websocket_response_timeout(&err));
        assert!(!retryable_live_start_codex_error(&err));
    }

    #[test]
    fn live_start_websocket_transport_errors_use_structured_retry_classification() {
        let message = concat!(
            "WebSocket stream error: IO error: peer closed connection without sending TLS ",
            "close_notify: https://docs.rs/rustls/latest/rustls/manual/_03_howto/",
            "index.html#unexpected-eof"
        );
        let mut err = client::CodexError {
            status: 0,
            message: message.to_string(),
            detail: Some(websocket::WEBSOCKET_STREAM_TRANSPORT_ERROR_DETAIL.to_string()),
            retry_after: None,
            usage_limit: None,
            origin: client::CodexErrorOrigin::WebSocket,
        };

        assert!(retryable_live_start_codex_error(&err));
        err.origin = client::CodexErrorOrigin::Http;
        assert!(!retryable_live_start_codex_error(&err));
    }

    #[test]
    fn live_recovery_telemetry_normalizes_connection_reset_without_raw_error() {
        let ctx = live_test_context("recovery-telemetry");
        let error = client::CodexError {
            status: 0,
            message: concat!(
                "WebSocket stream error: WebSocket protocol error: ",
                "Connection reset without closing handshake"
            )
            .to_string(),
            detail: Some(websocket::WEBSOCKET_STREAM_TRANSPORT_ERROR_DETAIL.to_string()),
            retry_after: None,
            usage_limit: None,
            origin: client::CodexErrorOrigin::WebSocket,
        };

        assert_eq!(live_recovery_error_kind(&error), "connection_reset");
        let fields = live_recovery_fields(
            &ctx,
            LiveRecoveryRoute {
                configured_transport: config::CodexTransport::Auto,
                actual_transport: websocket::CodexLiveTransport::WebSocket,
            },
            "pre_output",
            &error,
        );
        assert_eq!(fields.get("reqId"), Some(&serde_json::json!(ctx.req_id)));
        assert_eq!(
            fields.get("configuredTransport"),
            Some(&serde_json::json!("auto"))
        );
        assert_eq!(
            fields.get("actualTransport"),
            Some(&serde_json::json!("websocket"))
        );
        assert_eq!(
            fields.get("errorOrigin"),
            Some(&serde_json::json!("websocket"))
        );
        assert_eq!(
            fields.get("recoveryPhase"),
            Some(&serde_json::json!("pre_output"))
        );
        assert_eq!(
            fields.get("errorKind"),
            Some(&serde_json::json!("connection_reset"))
        );
        assert!(!fields.contains_key("error"));
        assert!(!fields.contains_key("message"));
    }

    #[test]
    fn live_recovery_telemetry_classifies_structured_timeout_and_eof() {
        let mut error = client::CodexError {
            status: 0,
            message: "structured failure".to_string(),
            detail: Some(websocket::WEBSOCKET_RESPONSE_IDLE_TIMEOUT_DETAIL.to_string()),
            retry_after: None,
            usage_limit: None,
            origin: client::CodexErrorOrigin::WebSocket,
        };
        assert_eq!(live_recovery_error_kind(&error), "timeout");

        error.detail = Some(websocket::WEBSOCKET_MISSING_TERMINAL_DETAIL.to_string());
        assert_eq!(live_recovery_error_kind(&error), "premature_eof");

        error.message = "WebSocket keepalive send timed out after 10000ms".to_string();
        error.detail = Some(websocket::WEBSOCKET_KEEPALIVE_FAILURE_DETAIL.to_string());
        assert_eq!(live_recovery_error_kind(&error), "keepalive_failure");

        error.origin = client::CodexErrorOrigin::Http;
        error.message = "Codex SSE frame contains invalid JSON".to_string();
        error.detail = Some("http_response_sse".to_string());
        assert_eq!(live_recovery_error_kind(&error), "protocol_error");

        error.message = "Codex SSE stream ended with an incomplete frame".to_string();
        assert_eq!(live_recovery_error_kind(&error), "premature_eof");
    }

    #[test]
    fn connection_lifetime_recovery_is_retryable_and_uses_safe_telemetry() {
        let error = client::CodexError {
            status: 400,
            message: "Responses websocket connection limit reached (60 minutes). Create a new websocket connection to continue.".to_string(),
            detail: Some(websocket::WEBSOCKET_CONNECTION_LIFETIME_DETAIL.to_string()),
            retry_after: None,
            usage_limit: None,
            origin: client::CodexErrorOrigin::WebSocket,
        };

        assert!(retryable_live_start_codex_error(&error));
        assert_eq!(live_recovery_error_kind(&error), "connection_lifetime");
        assert_eq!(codex_error_message(&error), error.message);
        let fields = live_recovery_fields(
            &live_test_context("connection-lifetime-telemetry"),
            LiveRecoveryRoute {
                configured_transport: config::CodexTransport::WebSocket,
                actual_transport: websocket::CodexLiveTransport::WebSocket,
            },
            "pre_output",
            &error,
        );
        assert_eq!(
            fields.get("errorKind"),
            Some(&serde_json::json!("connection_lifetime"))
        );
        assert!(!fields.contains_key("message"));
        assert!(!fields.contains_key("error"));
    }

    #[test]
    fn post_output_recovery_only_hands_off_statusless_stream_interruptions() {
        let mut err = client::CodexError {
            status: 0,
            message: "Transport error reading Codex response body: connection reset".to_string(),
            detail: Some("http_response_body".to_string()),
            retry_after: None,
            usage_limit: None,
            origin: client::CodexErrorOrigin::Http,
        };

        assert!(post_output_stream_interrupted(&err));
        err.status = 503;
        assert!(!post_output_stream_interrupted(&err));
        err.status = 0;
        err.origin = client::CodexErrorOrigin::BufferedHttp;
        assert!(!post_output_stream_interrupted(&err));
    }

    #[test]
    fn live_start_statusless_websocket_handshake_error_is_retryable() {
        let err = client::CodexError {
            status: 0,
            message: "WebSocket connect timeout after 15000ms".to_string(),
            detail: None,
            retry_after: None,
            usage_limit: None,
            origin: client::CodexErrorOrigin::WebSocketHandshake,
        };

        assert!(retryable_live_start_codex_error(&err));
    }

    #[test]
    fn live_start_proxy_tunnel_rejection_is_not_retryable() {
        let err = client::CodexError {
            status: 0,
            message: "WebSocket proxy tunnel was rejected".to_string(),
            detail: Some(websocket::WEBSOCKET_PROXY_TUNNEL_REJECTED_DETAIL.to_string()),
            retry_after: None,
            usage_limit: None,
            origin: client::CodexErrorOrigin::WebSocketHandshake,
        };

        assert!(!retryable_live_start_codex_error(&err));
    }

    #[test]
    fn live_start_keepalive_failure_is_retryable() {
        let err = client::CodexError {
            status: 0,
            message: "WebSocket keepalive error: test write failed".to_string(),
            detail: Some(websocket::WEBSOCKET_KEEPALIVE_FAILURE_DETAIL.to_string()),
            retry_after: None,
            usage_limit: None,
            origin: client::CodexErrorOrigin::WebSocket,
        };

        assert!(retryable_live_start_codex_error(&err));
    }

    #[test]
    fn live_start_payload_retry_detection_uses_event_failure_classification() {
        assert!(
            events::classify_event_failure(&serde_json::json!({
                "type": "codex.rate_limits",
                "rate_limits": {"limit_reached": true}
            }))
            .is_none()
        );
        assert!(
            events::classify_event_failure(&serde_json::json!({
                "type": "response.failed",
                "response": {"error": {"type": "overloaded_error", "message": "overloaded"}}
            }))
            .is_some_and(|failure| failure.retryable())
        );
        assert!(
            !events::classify_event_failure(&serde_json::json!({
                "type": "response.failed",
                "response": {"error": {"status": 400, "code": "invalid_prompt", "message": "bad request"}}
            }))
            .is_some_and(|failure| failure.retryable())
        );
    }

    async fn run_live_failure_case(
        session_id: &str,
        event: serde_json::Value,
        expected_attempts: usize,
    ) -> Response {
        let owner = ConversationIdentity::Main(session_id.to_string());
        continuation::clear_continuation_for_owner(Some(&owner));
        websocket::invalidate_codex_websocket_pool_owner(&owner);
        let request = live_test_request("one");
        let continuation = continuation_candidate_for_owner(Some(&owner), &request, true);
        let compaction_attempt = begin_compaction(session_id, &request.model);

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            for _ in 0..expected_attempts {
                let (socket, _) = listener.accept().await.unwrap();
                let mut websocket = tokio_tungstenite::accept_async(socket).await.unwrap();
                let _ = next_live_websocket_request(&mut websocket).await;
                emit_live_event(&mut websocket, &event).await;
                drop(websocket);
            }
        });
        let client = authenticated_live_test_client(format!("http://{addr}/responses"));
        let response = tokio::time::timeout(
            std::time::Duration::from_secs(15),
            live_stream_response(
                client,
                "message".to_string(),
                &request.model,
                live_test_context(session_id),
                request.clone(),
                continuation.clone(),
                LiveStreamCompaction {
                    compact_boundary: false,
                    attempt: Some(compaction_attempt),
                },
                config::CodexTransport::WebSocket,
                false,
            ),
        )
        .await
        .expect("live failure case timed out");
        tokio::time::timeout(std::time::Duration::from_secs(5), server)
            .await
            .expect("live failure server timed out")
            .expect("live failure server failed");

        assert!(!continuation::is_current_turn_for_owner(&continuation));
        assert!(!store_compaction(
            session_id,
            compaction_attempt,
            Vec::new()
        ));
        websocket::invalidate_codex_websocket_pool_owner(&owner);
        response
    }

    #[tokio::test]
    async fn usage_limit_fast_fails_websocket_and_aborts_request_state() {
        let _registry_guard = continuation::lock_continuation_registry_for_async_tests().await;
        let _pool_guard = websocket::lock_codex_websocket_pool_for_tests().await;
        let response = run_live_failure_case(
            "live-usage-limit-cleanup",
            serde_json::json!({
                "type": "error",
                "status_code": 429,
                "error": {
                    "type": "usage_limit_reached",
                    "message": "The usage limit has been reached",
                    "resets_at": 1788879437u64,
                    "resets_in_seconds": 9568
                },
                "headers": {
                    "X-Codex-Primary-Window-Minutes": "300",
                    "X-Codex-Primary-Reset-After-Seconds": "9569",
                    "X-Codex-Secondary-Window-Minutes": "10080",
                    "X-Codex-Secondary-Reset-After-Seconds": "596369"
                }
            }),
            1,
        )
        .await;

        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(response.headers()["x-should-retry"], "false");
        assert_eq!(
            response.headers()["anthropic-ratelimit-unified-status"],
            "rejected"
        );
        assert_eq!(
            response.headers()["anthropic-ratelimit-unified-reset"],
            "1788879437"
        );
        assert_eq!(
            response.headers()["anthropic-ratelimit-unified-representative-claim"],
            "five_hour"
        );
        assert!(!response.headers().contains_key(http::header::RETRY_AFTER));
        let body = response.into_body().collect().await.unwrap().to_bytes();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["error"]["type"], "rate_limit_error");
        assert_eq!(body["error"]["message"], "The usage limit has been reached");
    }

    #[tokio::test]
    async fn dropping_live_stream_during_retry_backoff_aborts_request_state() {
        let _registry_guard = continuation::lock_continuation_registry_for_async_tests().await;
        let _pool_guard = websocket::lock_codex_websocket_pool_for_tests().await;
        let session_id = "live-retry-backoff-cleanup";
        let owner = ConversationIdentity::Main(session_id.to_string());
        continuation::clear_continuation_for_owner(Some(&owner));
        websocket::invalidate_codex_websocket_pool_owner(&owner);
        let request = live_test_request("one");
        let continuation = continuation_candidate_for_owner(Some(&owner), &request, true);
        let compaction_attempt = begin_compaction(session_id, &request.model);

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (event_sent_tx, event_sent_rx) = tokio::sync::oneshot::channel();
        let (socket_closed_tx, socket_closed_rx) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(async move {
            let (socket, _) = listener.accept().await.unwrap();
            let mut websocket = tokio_tungstenite::accept_async(socket).await.unwrap();
            let _ = next_live_websocket_request(&mut websocket).await;
            emit_live_event(
                &mut websocket,
                &serde_json::json!({
                    "type": "codex.rate_limits",
                    "rate_limits": {"allowed": false, "limit_reached": true}
                }),
            )
            .await;
            event_sent_tx.send(()).unwrap();
            drop(websocket);
            socket_closed_tx.send(()).unwrap();
        });
        let client = authenticated_live_test_client(format!("http://{addr}/responses"));
        let task_request = request.clone();
        let task_continuation = continuation.clone();
        let response_task = tokio::spawn(async move {
            let model = task_request.model.clone();
            live_stream_response(
                client,
                "message".to_string(),
                &model,
                live_test_context(session_id),
                task_request,
                task_continuation,
                LiveStreamCompaction {
                    compact_boundary: false,
                    attempt: Some(compaction_attempt),
                },
                config::CodexTransport::WebSocket,
                false,
            )
            .await
        });

        event_sent_rx.await.unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(1), socket_closed_rx)
            .await
            .expect("retry handoff did not close the abandoned attempt socket")
            .expect("retry handoff socket-close sender dropped");
        for _ in 0..16 {
            tokio::task::yield_now().await;
        }
        assert!(
            !response_task.is_finished(),
            "logical request must still be waiting in retry backoff"
        );
        response_task.abort();
        assert!(response_task.await.unwrap_err().is_cancelled());

        assert!(!continuation::is_current_turn_for_owner(&continuation));
        assert!(!store_compaction(
            session_id,
            compaction_attempt,
            Vec::new()
        ));
        server.await.unwrap();
        websocket::invalidate_codex_websocket_pool_owner(&owner);
    }

    #[tokio::test]
    async fn dropping_live_response_body_after_first_chunk_aborts_request_state() {
        let _registry_guard = continuation::lock_continuation_registry_for_async_tests().await;
        let _pool_guard = websocket::lock_codex_websocket_pool_for_tests().await;
        let session_id = "live-response-body-drop-cleanup";
        let owner = ConversationIdentity::Main(session_id.to_string());
        continuation::clear_continuation_for_owner(Some(&owner));
        websocket::invalidate_codex_websocket_pool_owner(&owner);
        let request = live_test_request("one");
        let continuation = continuation_candidate_for_owner(Some(&owner), &request, true);
        let compaction_attempt = begin_compaction(session_id, &request.model);

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (socket_closed_tx, socket_closed_rx) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(async move {
            let (socket, _) = listener.accept().await.unwrap();
            let mut websocket = tokio_tungstenite::accept_async(socket).await.unwrap();
            let _ = next_live_websocket_request(&mut websocket).await;
            emit_live_event(
                &mut websocket,
                &serde_json::json!({
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {"type": "message", "id": "msg-partial"}
                }),
            )
            .await;
            emit_live_event(
                &mut websocket,
                &serde_json::json!({
                    "type": "response.output_text.delta",
                    "output_index": 0,
                    "delta": "partial"
                }),
            )
            .await;
            while websocket.next().await.is_some() {}
            socket_closed_tx.send(()).unwrap();
        });
        let client = authenticated_live_test_client(format!("http://{addr}/responses"));

        let response = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            live_stream_response(
                client,
                "message".to_string(),
                &request.model,
                live_test_context(session_id),
                request.clone(),
                continuation.clone(),
                LiveStreamCompaction {
                    compact_boundary: false,
                    attempt: Some(compaction_attempt),
                },
                config::CodexTransport::WebSocket,
                false,
            ),
        )
        .await
        .expect("live response did not publish the first chunk");
        let mut body = response.into_body();
        tokio::time::timeout(std::time::Duration::from_secs(1), body.frame())
            .await
            .expect("first downstream chunk timed out")
            .expect("live response body ended before the first chunk")
            .expect("first downstream chunk failed");
        drop(body);

        tokio::time::timeout(std::time::Duration::from_secs(1), socket_closed_rx)
            .await
            .expect("dropping the downstream body did not close the upstream socket")
            .expect("socket-close acknowledgement sender dropped");
        assert!(!continuation::is_current_turn_for_owner(&continuation));
        assert!(!store_compaction(
            session_id,
            compaction_attempt,
            Vec::new()
        ));
        server.await.unwrap();
        websocket::invalidate_codex_websocket_pool_owner(&owner);
    }

    #[tokio::test]
    async fn stale_request_cleanup_preserves_newer_turn_and_compaction_attempt() {
        let _registry_guard = continuation::lock_continuation_registry_for_async_tests().await;
        let session_id = "stale-live-request-cleanup";
        let owner = ConversationIdentity::Main(session_id.to_string());
        continuation::clear_continuation_for_owner(Some(&owner));
        let request = live_test_request("one");
        let stale_continuation = continuation_candidate_for_owner(Some(&owner), &request, true);
        let stale_compaction = begin_compaction(session_id, &request.model);
        let stale_cleanup = LiveRequestStateCleanup::new(
            stale_continuation,
            Some(session_id.to_string()),
            Some(stale_compaction),
        );

        let newer_continuation = continuation_candidate_for_owner(Some(&owner), &request, true);
        let newer_compaction = begin_compaction(session_id, &request.model);
        drop(stale_cleanup);

        assert!(continuation::is_current_turn_for_owner(&newer_continuation));
        assert!(store_compaction(session_id, newer_compaction, Vec::new()));
        abort_request_state(
            Some(session_id),
            &newer_continuation,
            Some(newer_compaction),
        );
    }

    #[tokio::test]
    async fn retry_exhaustion_aborts_live_request_state_after_eleven_attempts() {
        let _registry_guard = continuation::lock_continuation_registry_for_async_tests().await;
        let _pool_guard = websocket::lock_codex_websocket_pool_for_tests().await;
        let status = run_live_failure_case(
            "live-retry-exhaustion-cleanup",
            serde_json::json!({
                "type": "response.failed",
                "response": {
                    "status": "failed",
                    "error": {
                        "status": 429,
                        "code": "rate_limit_exceeded",
                        "message": "rate limit reached",
                        "retry_after_seconds": 0
                    }
                }
            }),
            11,
        )
        .await
        .status();
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    }

    #[tokio::test]
    async fn excessive_retry_after_aborts_live_request_state() {
        let _registry_guard = continuation::lock_continuation_registry_for_async_tests().await;
        let _pool_guard = websocket::lock_codex_websocket_pool_for_tests().await;
        let status = run_live_failure_case(
            "live-excessive-retry-after-cleanup",
            serde_json::json!({
                "type": "response.failed",
                "response": {
                    "status": "failed",
                    "error": {
                        "status": 429,
                        "code": "rate_limit_exceeded",
                        "message": "rate limit reached",
                        "retry_after_seconds": 31
                    }
                }
            }),
            1,
        )
        .await
        .status();
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    }

    #[tokio::test]
    async fn nonretryable_live_error_aborts_request_state() {
        let _registry_guard = continuation::lock_continuation_registry_for_async_tests().await;
        let _pool_guard = websocket::lock_codex_websocket_pool_for_tests().await;
        let status = run_live_failure_case(
            "live-nonretryable-cleanup",
            serde_json::json!({
                "type": "response.failed",
                "response": {
                    "status": "failed",
                    "error": {
                        "status": 400,
                        "code": "invalid_prompt",
                        "message": "invalid request"
                    }
                }
            }),
            1,
        )
        .await
        .status();
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn cancellation_while_replacement_startup_is_blocked_aborts_request_state() {
        let _registry_guard = continuation::lock_continuation_registry_for_async_tests().await;
        let _pool_guard = websocket::lock_codex_websocket_pool_for_tests().await;
        let session_id = "live-blocked-replacement-cleanup";
        let owner = ConversationIdentity::Main(session_id.to_string());
        continuation::clear_continuation_for_owner(Some(&owner));
        websocket::invalidate_codex_websocket_pool_owner(&owner);
        let request = live_test_request("one");
        let continuation = continuation_candidate_for_owner(Some(&owner), &request, true);
        let compaction_attempt = begin_compaction(session_id, &request.model);

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (replacement_accepted_tx, replacement_accepted_rx) = tokio::sync::oneshot::channel();
        let (release_replacement_tx, release_replacement_rx) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(async move {
            let (first_socket, _) = listener.accept().await.unwrap();
            let mut first_websocket = tokio_tungstenite::accept_async(first_socket).await.unwrap();
            let _ = next_live_websocket_request(&mut first_websocket).await;
            emit_live_event(
                &mut first_websocket,
                &serde_json::json!({
                    "type": "response.failed",
                    "response": {
                        "status": "failed",
                        "error": {
                            "status": 429,
                            "message": "rate limit exceeded",
                            "retry_after_seconds": 0
                        }
                    }
                }),
            )
            .await;
            drop(first_websocket);

            let (_replacement_socket, _) = listener.accept().await.unwrap();
            replacement_accepted_tx.send(()).unwrap();
            let _ = release_replacement_rx.await;
        });
        let client = authenticated_live_test_client(format!("http://{addr}/responses"));
        let task_request = request.clone();
        let task_continuation = continuation.clone();
        let response_task = tokio::spawn(async move {
            let model = task_request.model.clone();
            live_stream_response(
                client,
                "message".to_string(),
                &model,
                live_test_context(session_id),
                task_request,
                task_continuation,
                LiveStreamCompaction {
                    compact_boundary: false,
                    attempt: Some(compaction_attempt),
                },
                config::CodexTransport::WebSocket,
                false,
            )
            .await
        });

        tokio::time::timeout(std::time::Duration::from_secs(2), replacement_accepted_rx)
            .await
            .expect("replacement startup did not reach the blocked handshake")
            .expect("replacement startup acknowledgement sender dropped");
        response_task.abort();
        assert!(response_task.await.unwrap_err().is_cancelled());
        let _ = release_replacement_tx.send(());
        server.await.unwrap();

        assert!(!continuation::is_current_turn_for_owner(&continuation));
        assert!(!store_compaction(
            session_id,
            compaction_attempt,
            Vec::new()
        ));
        websocket::invalidate_codex_websocket_pool_owner(&owner);
    }
}
