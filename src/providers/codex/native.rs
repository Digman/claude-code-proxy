use std::io;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use serde_json::{Map, Value, json};

use crate::anthropic::sse::parse_sse_events;
use crate::logging::create_logger;
pub use crate::provider::ResponseOutcome as NativeResponseOutcome;
use crate::provider::{RequestContext, ResponseOutcome};
use crate::retry::{compute_backoff_delay, sleep};
use crate::traffic::{
    MAX_SSE_CAPTURE_BYTES, MAX_STREAM_CAPTURE_EVENT_BYTES, MAX_STREAM_CAPTURE_EVENTS,
    MAX_STREAM_CAPTURE_FRAME_BYTES,
};

use super::client::{CodexError, CodexErrorOrigin, CodexHttpClient};
use super::translate::model_allowlist::{
    ALLOWED_MODELS, MODEL_ALIASES, assert_allowed_model, full_lane_web_search_model,
    uses_responses_lite,
};

const MAX_NATIVE_CAPACITY_ATTEMPTS: u32 = 20;
const NATIVE_SSE_HEAD_LIMIT_BYTES: usize = 1024 * 1024;
const NATIVE_SSE_FRAME_LIMIT_BYTES: usize = 8 * 1024 * 1024;

pub struct CodexNativeBackend {
    client: Arc<CodexHttpClient>,
}

impl Default for CodexNativeBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl CodexNativeBackend {
    pub fn new() -> Self {
        Self {
            client: Arc::new(CodexHttpClient::new()),
        }
    }

    #[cfg(test)]
    fn with_client(client: CodexHttpClient) -> Self {
        Self {
            client: Arc::new(client),
        }
    }

    pub async fn handle(&self, mut body: Value, ctx: RequestContext) -> Response {
        let resolved = match shape_native_request(&mut body) {
            Ok(resolved) => resolved,
            Err(response) => return response,
        };
        if let Some(monitor) = ctx.monitor.as_ref() {
            monitor.model_resolved(&ctx.req_id, &resolved.model);
            monitor.upstream_started(&ctx.req_id);
        }

        let stream_requested = resolved.stream;
        let mut retries = 0_u32;
        loop {
            let upstream = match self
                .client
                .post_native_responses(&body, &ctx, resolved.use_responses_lite, stream_requested)
                .await
            {
                Ok(response) => response,
                Err(error) => return local_codex_error(error),
            };
            log_native_cli_response_shape(&ctx, &upstream, stream_requested);

            let status = upstream.status().as_u16();
            if is_retryable_native_status(status) && retries + 1 < MAX_NATIVE_CAPACITY_ATTEMPTS {
                let retry_after = response_retry_after(&upstream);
                let delay = compute_backoff_delay(retries, retry_after.as_deref());
                if !delay.exceeds_budget {
                    log_native_capacity_retry(
                        &ctx,
                        status,
                        retries + 1,
                        delay.wait_ms,
                        "http_status",
                    );
                    retries += 1;
                    drop(upstream);
                    sleep(delay.wait_ms).await;
                    continue;
                }
            }

            let content_type = response_header_value(&upstream, http::header::CONTENT_TYPE);
            let is_sse = (200..300).contains(&status)
                && (stream_requested
                    || content_type.as_deref().is_some_and(|value| {
                        value.to_ascii_lowercase().contains("text/event-stream")
                    }));
            let upstream = NativeUpstreamResponse::from_response(upstream);

            if is_sse {
                match prepare_native_stream(
                    upstream,
                    &ctx,
                    self.client.body_idle_timeout_ms(),
                    retries + 1 < MAX_NATIVE_CAPACITY_ATTEMPTS,
                )
                .await
                {
                    Ok(NativeStreamPreparation::Retry { upstream, failure }) => {
                        let delay = compute_backoff_delay(retries, failure.retry_after.as_deref());
                        if delay.exceeds_budget {
                            return local_codex_error(CodexError {
                                status: failure.status,
                                message: failure.message.clone(),
                                detail: Some(failure.message),
                                retry_after: failure.retry_after,
                                usage_limit: None,
                                origin: CodexErrorOrigin::BufferedHttp,
                            });
                        }
                        log_native_capacity_retry(
                            &ctx,
                            failure.status,
                            retries + 1,
                            delay.wait_ms,
                            "sse_event",
                        );
                        retries += 1;
                        drop(upstream);
                        sleep(delay.wait_ms).await;
                        continue;
                    }
                    Ok(NativeStreamPreparation::Ready {
                        upstream,
                        prefix,
                        remainder,
                        suppress_capacity_errors,
                    }) => {
                        return passthrough_response(
                            upstream,
                            ctx,
                            self.client.body_idle_timeout_ms(),
                            is_sse,
                            prefix,
                            remainder,
                            suppress_capacity_errors,
                        );
                    }
                    Err(error) => return local_codex_error(error),
                }
            }

            return passthrough_response(
                upstream,
                ctx,
                self.client.body_idle_timeout_ms(),
                is_sse,
                Bytes::new(),
                Bytes::new(),
                false,
            );
        }
    }
}

struct NativeResolved {
    model: String,
    use_responses_lite: bool,
    stream: bool,
}

#[allow(clippy::result_large_err)]
pub fn validate_native_request_model(body: &Value) -> Result<String, Response> {
    let object = body.as_object().ok_or_else(|| {
        openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "Request body must be a JSON object",
            None,
            None,
        )
    })?;
    let requested = object
        .get("model")
        .and_then(Value::as_str)
        .filter(|model| !model.is_empty())
        .map(str::to_string)
        .ok_or_else(|| {
            openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "Missing or invalid 'model' in request body",
                Some("model"),
                None,
            )
        })?;
    let (resolved, _) = resolve_native_model(&requested);
    if let Err(error) = assert_allowed_model(&resolved) {
        return Err(openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!(
                "Model '{requested}' resolves to unsupported model '{}'. Supported: {}",
                error.model,
                ALLOWED_MODELS.join(", ")
            ),
            Some("model"),
            Some("model_not_supported"),
        ));
    }
    Ok(requested)
}

#[allow(clippy::result_large_err)]
fn shape_native_request(body: &mut Value) -> Result<NativeResolved, Response> {
    let requested = validate_native_request_model(body)?;
    let object = body
        .as_object_mut()
        .expect("validated native Responses body must be an object");

    let (mut model, priority) = resolve_native_model(&requested);

    let hosted_web_search = has_native_hosted_web_search(object);
    if hosted_web_search {
        model = full_lane_web_search_model(&model).to_string();
    }
    object.insert("model".to_string(), Value::String(model.clone()));
    if priority && !object.contains_key("service_tier") {
        object.insert("service_tier".to_string(), json!("priority"));
    }

    Ok(NativeResolved {
        use_responses_lite: uses_responses_lite(&model) && !hosted_web_search,
        model,
        stream: object
            .get("stream")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    })
}

fn resolve_native_model(requested: &str) -> (String, bool) {
    let (requested, priority) = match requested.strip_suffix("-fast") {
        Some(base) if ALLOWED_MODELS.contains(&base) => (base, true),
        _ => (requested, false),
    };
    let model = MODEL_ALIASES
        .iter()
        .find(|(alias, _)| *alias == requested)
        .map(|(_, target)| *target)
        .unwrap_or(requested);
    (model.to_string(), priority)
}

fn has_native_hosted_web_search(object: &Map<String, Value>) -> bool {
    object
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|tools| {
            tools.iter().any(|tool| {
                matches!(
                    tool.get("type").and_then(Value::as_str),
                    Some("web_search" | "web_search_preview")
                )
            })
        })
}

fn local_codex_error(error: CodexError) -> Response {
    let status = match error.status {
        401 => StatusCode::UNAUTHORIZED,
        403 => StatusCode::FORBIDDEN,
        429 => StatusCode::TOO_MANY_REQUESTS,
        400..=599 => StatusCode::from_u16(error.status).unwrap_or(StatusCode::BAD_GATEWAY),
        _ => StatusCode::BAD_GATEWAY,
    };
    let kind = match status {
        StatusCode::UNAUTHORIZED => "authentication_error",
        StatusCode::FORBIDDEN => "permission_error",
        StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
        _ => "api_error",
    };
    let message = error.detail.as_deref().unwrap_or(&error.message);
    let response = openai_error(status, kind, message, None, None);
    if let Some(retry_after) = error.retry_after
        && let Ok(value) = http::HeaderValue::from_str(&retry_after)
    {
        let (mut parts, body) = response.into_parts();
        parts.headers.insert(http::header::RETRY_AFTER, value);
        return Response::from_parts(parts, body);
    }
    response
}

pub fn openai_error(
    status: StatusCode,
    kind: &str,
    message: impl Into<String>,
    param: Option<&str>,
    code: Option<&str>,
) -> Response {
    (
        status,
        axum::Json(json!({
            "error": {
                "message": message.into(),
                "type": kind,
                "param": param,
                "code": code,
            }
        })),
    )
        .into_response()
}

fn response_header_value(response: &reqwest::Response, name: http::HeaderName) -> Option<String> {
    response
        .headers()
        .get(name)
        .and_then(|value| value.to_str().ok())
        .map(str::to_string)
}

fn response_retry_after(response: &reqwest::Response) -> Option<String> {
    response_header_value(response, http::header::RETRY_AFTER)
}

fn is_retryable_native_status(status: u16) -> bool {
    matches!(status, 429 | 529)
}

fn log_native_cli_response_shape(
    ctx: &RequestContext,
    response: &reqwest::Response,
    stream_requested: bool,
) {
    create_logger("codex").info(
        "native_cli_response_shape",
        Some(serde_json::Map::from_iter([
            (
                "streamRequested".to_string(),
                serde_json::json!(stream_requested),
            ),
            (
                "contentType".to_string(),
                serde_json::json!(response_header_value(response, http::header::CONTENT_TYPE)),
            ),
            (
                "contentEncoding".to_string(),
                serde_json::json!(response_header_value(
                    response,
                    http::header::CONTENT_ENCODING
                )),
            ),
            (
                "status".to_string(),
                serde_json::json!(response.status().as_u16()),
            ),
            ("reqId".to_string(), serde_json::json!(ctx.req_id)),
            ("sessionId".to_string(), serde_json::json!(ctx.session_id)),
        ])),
    );
}

fn log_native_capacity_retry(
    ctx: &RequestContext,
    status: u16,
    failed_attempt: u32,
    delay_ms: u64,
    source: &str,
) {
    create_logger("codex").info(
        "native_capacity_retry",
        Some(serde_json::Map::from_iter([
            ("reqId".to_string(), serde_json::json!(ctx.req_id)),
            ("sessionId".to_string(), serde_json::json!(ctx.session_id)),
            ("status".to_string(), serde_json::json!(status)),
            ("source".to_string(), serde_json::json!(source)),
            (
                "failedAttempt".to_string(),
                serde_json::json!(failed_attempt),
            ),
            (
                "nextAttempt".to_string(),
                serde_json::json!(failed_attempt + 1),
            ),
            (
                "maxAttempts".to_string(),
                serde_json::json!(MAX_NATIVE_CAPACITY_ATTEMPTS),
            ),
            ("delayMs".to_string(), serde_json::json!(delay_ms)),
        ])),
    );
}

struct NativeUpstreamResponse {
    status: StatusCode,
    headers: HeaderMap,
    stream: UpstreamByteStream,
}

impl NativeUpstreamResponse {
    fn from_response(response: reqwest::Response) -> Self {
        Self {
            status: response.status(),
            headers: response.headers().clone(),
            stream: Box::pin(response.bytes_stream()),
        }
    }
}

enum NativeStreamPreparation {
    Ready {
        upstream: NativeUpstreamResponse,
        prefix: Bytes,
        remainder: Bytes,
        suppress_capacity_errors: bool,
    },
    Retry {
        upstream: NativeUpstreamResponse,
        failure: super::events::CodexEventFailure,
    },
}

struct NativeSseRelay {
    pending: Vec<u8>,
    suppress_capacity_errors: bool,
}

struct NativeRelayOutput {
    bytes: Vec<u8>,
    capacity_error: Option<super::events::CodexEventFailure>,
}

impl NativeSseRelay {
    fn new(suppress_capacity_errors: bool) -> Self {
        Self {
            pending: Vec::new(),
            suppress_capacity_errors,
        }
    }

    fn push(&mut self, chunk: &[u8]) -> NativeRelayOutput {
        self.pending.extend_from_slice(chunk);
        let mut output = Vec::new();
        let mut cursor = 0;

        while let Some((relative_end, separator_len)) =
            find_sse_boundary_from(&self.pending, cursor)
        {
            let event_end = relative_end + separator_len;
            let frame = &self.pending[cursor..event_end];
            if self.suppress_capacity_errors
                && let Some(failure) = native_capacity_failure_in_frame(frame)
            {
                self.pending.clear();
                return NativeRelayOutput {
                    bytes: output,
                    capacity_error: Some(failure),
                };
            }
            output.extend_from_slice(frame);
            cursor = event_end;
        }

        if cursor > 0 {
            self.pending.drain(..cursor);
        }
        if self.pending.len() > NATIVE_SSE_FRAME_LIMIT_BYTES {
            output.append(&mut self.pending);
        }

        NativeRelayOutput {
            bytes: output,
            capacity_error: None,
        }
    }

    fn finish(self) -> Vec<u8> {
        self.pending
    }
}

async fn prepare_native_stream(
    upstream: NativeUpstreamResponse,
    _ctx: &RequestContext,
    body_idle_timeout_ms: u64,
    can_retry: bool,
) -> Result<NativeStreamPreparation, CodexError> {
    let NativeUpstreamResponse {
        status,
        headers,
        mut stream,
    } = upstream;
    let mut pending = Vec::new();
    let mut cursor = 0;

    loop {
        let next = tokio::time::timeout(Duration::from_millis(body_idle_timeout_ms), stream.next())
            .await
            .map_err(|_| {
                native_stream_read_error("timed out waiting for the next response body chunk")
            })?;
        let next = match next {
            Some(Ok(chunk)) => Some(chunk),
            Some(Err(error)) => {
                return Err(native_stream_read_error(&format!(
                    "native Responses body read failed: {error}"
                )));
            }
            None => None,
        };

        let Some(chunk) = next else {
            if can_retry && let Some(failure) = native_capacity_failure_in_bytes(&pending[cursor..])
            {
                return Ok(NativeStreamPreparation::Retry {
                    upstream: NativeUpstreamResponse {
                        status,
                        headers,
                        stream,
                    },
                    failure,
                });
            }
            return Ok(NativeStreamPreparation::Ready {
                upstream: NativeUpstreamResponse {
                    status,
                    headers,
                    stream,
                },
                prefix: Bytes::copy_from_slice(&pending[..]),
                remainder: Bytes::new(),
                suppress_capacity_errors: false,
            });
        };
        pending.extend_from_slice(&chunk);

        while let Some((relative_end, separator_len)) = find_sse_boundary_from(&pending, cursor) {
            let event_end = relative_end + separator_len;
            let frame = &pending[cursor..event_end];
            if let Some(failure) = native_capacity_failure_in_frame(frame) {
                if can_retry {
                    return Ok(NativeStreamPreparation::Retry {
                        upstream: NativeUpstreamResponse {
                            status,
                            headers,
                            stream,
                        },
                        failure,
                    });
                }
                return Ok(NativeStreamPreparation::Ready {
                    upstream: NativeUpstreamResponse {
                        status,
                        headers,
                        stream,
                    },
                    prefix: Bytes::copy_from_slice(&pending[..event_end]),
                    remainder: Bytes::copy_from_slice(&pending[event_end..]),
                    suppress_capacity_errors: false,
                });
            }

            let commit = native_frame_commits_head(frame);
            cursor = event_end;
            if commit {
                return Ok(NativeStreamPreparation::Ready {
                    upstream: NativeUpstreamResponse {
                        status,
                        headers,
                        stream,
                    },
                    prefix: Bytes::copy_from_slice(&pending[..event_end]),
                    remainder: Bytes::copy_from_slice(&pending[event_end..]),
                    suppress_capacity_errors: true,
                });
            }
        }

        if pending.len() > NATIVE_SSE_HEAD_LIMIT_BYTES {
            return Ok(NativeStreamPreparation::Ready {
                upstream: NativeUpstreamResponse {
                    status,
                    headers,
                    stream,
                },
                prefix: Bytes::copy_from_slice(&pending),
                remainder: Bytes::new(),
                suppress_capacity_errors: true,
            });
        }
    }
}

fn native_frame_commits_head(frame: &[u8]) -> bool {
    let events = parse_sse_events(frame);
    if events.is_empty() {
        return false;
    }
    events.into_iter().any(|event| {
        let Ok(payload) = serde_json::from_str::<Value>(&event.data) else {
            return true;
        };
        matches!(
            super::events::classify_stream_event(&payload),
            super::events::CodexStreamEventKind::Semantic
                | super::events::CodexStreamEventKind::TerminalSuccess
                | super::events::CodexStreamEventKind::TerminalFailure
        )
    })
}

fn native_capacity_failure_in_frame(frame: &[u8]) -> Option<super::events::CodexEventFailure> {
    if let Ok(payload) = serde_json::from_slice::<Value>(frame)
        && super::events::is_capacity_or_overload_failure(&payload)
    {
        return super::events::classify_event_failure(&payload)
            .or_else(|| synthetic_capacity_failure(String::from_utf8_lossy(frame).as_ref()));
    }

    for event in parse_sse_events(frame) {
        if event.data == "[DONE]" {
            continue;
        }
        let is_error_event = matches!(
            event.event.as_deref(),
            Some("error" | "response.error" | "response.failed")
        );
        if let Ok(payload) = serde_json::from_str::<Value>(&event.data) {
            if super::events::is_capacity_or_overload_failure(&payload) {
                return super::events::classify_event_failure(&payload)
                    .or_else(|| synthetic_capacity_failure(&event.data));
            }
            if is_error_event && is_capacity_marker(&event.data) {
                return synthetic_capacity_failure(&event.data);
            }
        } else if is_error_event && is_capacity_marker(&event.data) {
            return synthetic_capacity_failure(&event.data);
        }
    }
    None
}

fn native_capacity_failure_in_bytes(bytes: &[u8]) -> Option<super::events::CodexEventFailure> {
    native_capacity_failure_in_frame(bytes)
}

fn synthetic_capacity_failure(_text: &str) -> Option<super::events::CodexEventFailure> {
    Some(super::events::CodexEventFailure {
        kind: super::events::CodexFailureKind::Overloaded,
        explicit_status: Some(529),
        status: 529,
        message: "Selected model is at capacity. Please try a different model".to_string(),
        retry_after: None,
    })
}

fn is_capacity_marker(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower.contains("server_is_overloaded")
        || lower.contains("model_at_capacity")
        || lower.contains("service_unavailable")
        || lower.contains("usage_limit_reached")
        || lower.contains("at capacity")
        || lower.contains("servers are currently overloaded")
}

fn native_stream_read_error(message: &str) -> CodexError {
    CodexError {
        status: 0,
        message: message.to_string(),
        detail: Some("native_response_body".to_string()),
        retry_after: None,
        usage_limit: None,
        origin: CodexErrorOrigin::Http,
    }
}

fn passthrough_response(
    upstream: NativeUpstreamResponse,
    ctx: RequestContext,
    body_idle_timeout_ms: u64,
    is_sse: bool,
    prefix: Bytes,
    remainder: Bytes,
    suppress_capacity_errors: bool,
) -> Response {
    let status = upstream.status;
    let mut headers = passthrough_headers(&upstream.headers);
    if is_sse && status.is_success() {
        headers.insert(
            http::header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream"),
        );
    }
    let outcome = ResponseOutcome::default();
    let observer = NativeResponseObserver::new(ctx, is_sse, outcome.clone());
    let state = Some(NativeBodyState {
        stream: upstream.stream,
        observer,
        body_idle_timeout_ms,
        prefix: (!prefix.is_empty()).then_some(prefix),
        remainder: (!remainder.is_empty()).then_some(remainder),
        relay: is_sse.then(|| NativeSseRelay::new(suppress_capacity_errors)),
        capacity_error_pending: false,
    });
    let stream = futures_util::stream::unfold(state, |state| async move {
        let mut state = state?;
        loop {
            if state.capacity_error_pending {
                state.observer.finish("capacity_stream_interrupted");
                return Some((
                    Err(io::Error::new(
                        io::ErrorKind::ConnectionReset,
                        "native Responses stream interrupted by capacity error",
                    )),
                    None,
                ));
            }

            if let Some(prefix) = state.prefix.take()
                && !prefix.is_empty()
            {
                state.observer.observe(&prefix);
                return Some((Ok::<Bytes, io::Error>(prefix), Some(state)));
            }

            let chunk = if let Some(remainder) = state.remainder.take() {
                Some(Ok(remainder))
            } else {
                match tokio::time::timeout(
                    Duration::from_millis(state.body_idle_timeout_ms),
                    state.stream.next(),
                )
                .await
                {
                    Ok(chunk) => chunk,
                    Err(_) => {
                        state.observer.finish("idle_timeout");
                        return Some((
                            Err(io::Error::new(
                                io::ErrorKind::TimedOut,
                                format!(
                                    "Timed out waiting {}ms for the next Codex response body chunk",
                                    state.body_idle_timeout_ms
                                ),
                            )),
                            None,
                        ));
                    }
                }
            };

            match chunk {
                Some(Ok(chunk)) => {
                    let Some(relay) = state.relay.as_mut() else {
                        state.observer.observe(&chunk);
                        return Some((Ok::<Bytes, io::Error>(chunk), Some(state)));
                    };
                    let result = relay.push(&chunk);
                    if let Some(error) = result.capacity_error {
                        state.observer.outcome.fail(error.message.clone());
                        state.capacity_error_pending = true;
                        if !result.bytes.is_empty() {
                            let bytes = Bytes::from(result.bytes);
                            state.observer.observe(&bytes);
                            return Some((Ok(bytes), Some(state)));
                        }
                        continue;
                    }
                    if result.bytes.is_empty() {
                        continue;
                    }
                    let bytes = Bytes::from(result.bytes);
                    state.observer.observe(&bytes);
                    return Some((Ok(bytes), Some(state)));
                }
                Some(Err(error)) => {
                    let message = format!("Native Responses body read failed: {error}");
                    state.observer.finish("read_error");
                    return Some((Err(io::Error::other(message)), None));
                }
                None => {
                    if let Some(relay) = state.relay.take() {
                        let bytes = relay.finish();
                        if !bytes.is_empty() {
                            let bytes = Bytes::from(bytes);
                            state.observer.observe(&bytes);
                            return Some((Ok(bytes), Some(state)));
                        }
                    }
                    state.observer.finish("complete");
                    return None;
                }
            }
        }
    });

    let mut response = Response::new(Body::from_stream(stream));
    *response.status_mut() = status;
    *response.headers_mut() = headers;
    response.extensions_mut().insert(outcome);
    response
}

fn passthrough_headers(upstream: &HeaderMap) -> HeaderMap {
    let mut headers = HeaderMap::new();
    for (name, value) in upstream {
        if native_response_header_allowed(name) {
            headers.append(name.clone(), value.clone());
        }
    }
    headers
}

fn native_response_header_allowed(name: &HeaderName) -> bool {
    matches!(
        name.as_str(),
        "content-type"
            | "cache-control"
            | "retry-after"
            | "x-request-id"
            | "openai-processing-ms"
            | "openai-version"
    ) || name.as_str().starts_with("x-ratelimit-")
}

type UpstreamByteStream =
    Pin<Box<dyn Stream<Item = Result<Bytes, reqwest::Error>> + Send + 'static>>;

struct NativeBodyState {
    stream: UpstreamByteStream,
    observer: NativeResponseObserver,
    body_idle_timeout_ms: u64,
    prefix: Option<Bytes>,
    remainder: Option<Bytes>,
    relay: Option<NativeSseRelay>,
    capacity_error_pending: bool,
}

struct NativeResponseObserver {
    ctx: RequestContext,
    is_sse: bool,
    generation_started: bool,
    raw: Vec<u8>,
    raw_truncated: u64,
    pending: Vec<u8>,
    pending_scan: usize,
    discarding_oversized_frame: bool,
    pending_truncated: bool,
    captured_events: Vec<Value>,
    captured_event_bytes: usize,
    captured_events_truncated: u64,
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
    outcome: ResponseOutcome,
    finished: bool,
}

impl NativeResponseObserver {
    fn new(ctx: RequestContext, is_sse: bool, outcome: ResponseOutcome) -> Self {
        Self {
            ctx,
            is_sse,
            generation_started: false,
            raw: Vec::with_capacity(64 * 1024),
            raw_truncated: 0,
            pending: Vec::new(),
            pending_scan: 0,
            discarding_oversized_frame: false,
            pending_truncated: false,
            captured_events: Vec::new(),
            captured_event_bytes: 0,
            captured_events_truncated: 0,
            input_tokens: None,
            output_tokens: None,
            outcome,
            finished: false,
        }
    }

    fn observe(&mut self, chunk: &[u8]) {
        if !chunk.is_empty() && !self.generation_started {
            if let Some(monitor) = self.ctx.monitor.as_ref() {
                monitor.generation_started(&self.ctx.req_id);
            }
            self.generation_started = true;
        }
        self.capture_raw(chunk);

        let events = if self.is_sse {
            self.pending.extend_from_slice(chunk);
            self.drain_sse_events()
        } else {
            0
        };
        if let Some(monitor) = self.ctx.monitor.as_ref() {
            monitor.stream_progress(
                &self.ctx.req_id,
                chunk.len() as u64,
                events,
                self.input_tokens,
                self.output_tokens,
            );
        }
    }

    fn capture_raw(&mut self, chunk: &[u8]) {
        let remaining = MAX_SSE_CAPTURE_BYTES.saturating_sub(self.raw.len());
        let captured = remaining.min(chunk.len());
        self.raw.extend_from_slice(&chunk[..captured]);
        if captured < chunk.len() {
            self.raw_truncated = self
                .raw_truncated
                .saturating_add((chunk.len() - captured) as u64);
        }
    }

    fn drain_sse_events(&mut self) -> u64 {
        if self.discarding_oversized_frame {
            let Some((end, separator_len)) = find_sse_boundary(&self.pending) else {
                retain_boundary_prefix(&mut self.pending);
                return 0;
            };
            self.pending.drain(..end + separator_len);
            self.discarding_oversized_frame = false;
            self.pending_scan = 0;
        }

        let mut consumed = 0;
        let mut parsed = Vec::new();
        while let Some((relative_end, separator_len)) =
            find_sse_boundary_from(&self.pending, self.pending_scan)
        {
            let end = relative_end + separator_len;
            parsed.extend(parse_sse_events(&self.pending[consumed..end]));
            consumed = end;
            self.pending_scan = consumed;
        }
        if consumed > 0 {
            self.pending.drain(..consumed);
            self.pending_scan = 0;
        } else {
            self.pending_scan = self.pending.len().saturating_sub(3);
        }

        let mut count = 0_u64;
        for event in parsed {
            count += 1;
            if event.data == "[DONE]" {
                continue;
            }
            match serde_json::from_str::<Value>(&event.data) {
                Ok(value) => self.record_event(event.event.as_deref(), value),
                Err(_) => self.capture_event(json!({
                    "event": event.event,
                    "unparseable": true,
                    "bytes": event.data.len(),
                })),
            }
        }

        if self.pending.len() > MAX_STREAM_CAPTURE_FRAME_BYTES {
            self.pending_truncated = true;
            self.discarding_oversized_frame = true;
            retain_boundary_prefix(&mut self.pending);
            self.pending_scan = 0;
        }
        count
    }

    fn record_event(&mut self, event: Option<&str>, value: Value) {
        super::events::record_rate_limit_snapshot(self.ctx.monitor.as_ref(), &value);
        self.update_usage(&value);
        self.update_outcome(&value);
        let mut captured = value;
        if let Some(event) = event
            && let Some(object) = captured.as_object_mut()
        {
            object
                .entry("_sse_event")
                .or_insert_with(|| Value::String(event.to_string()));
        }
        self.capture_event(captured);
    }

    fn capture_event(&mut self, value: Value) {
        if self.ctx.traffic.is_none() {
            return;
        }
        let bytes = serde_json::to_vec(&value).map_or(0, |value| value.len());
        if self.captured_events.len() < MAX_STREAM_CAPTURE_EVENTS
            && self.captured_event_bytes.saturating_add(bytes) <= MAX_STREAM_CAPTURE_EVENT_BYTES
        {
            self.captured_event_bytes += bytes;
            self.captured_events.push(value);
        } else {
            self.captured_events_truncated = self.captured_events_truncated.saturating_add(1);
        }
    }

    fn update_outcome(&self, value: &Value) {
        let event_type = value.get("type").and_then(Value::as_str);
        let has_error = value.get("error").is_some_and(|error| !error.is_null());
        let failed_status = value.get("status").and_then(Value::as_str) == Some("failed");
        if matches!(
            event_type,
            Some("response.failed" | "response.error" | "error")
        ) || has_error
            || failed_status
        {
            let message = value
                .pointer("/response/error/message")
                .or_else(|| value.pointer("/error/message"))
                .or_else(|| value.get("message"))
                .and_then(Value::as_str)
                .unwrap_or("Native Responses stream failed");
            self.outcome.fail(message.to_string());
            return;
        }

        let response_status = value
            .pointer("/response/status")
            .or_else(|| value.get("status"))
            .and_then(Value::as_str);
        if super::events::event_is_success_terminal(value)
            || (event_type.is_none() && response_status == Some("completed"))
        {
            self.outcome.mark_terminal_success();
        }
    }

    fn update_usage(&mut self, value: &Value) {
        let usage = value
            .pointer("/response/usage")
            .or_else(|| value.get("usage"));
        if let Some(usage) = usage {
            self.input_tokens = usage
                .get("input_tokens")
                .and_then(Value::as_u64)
                .or(self.input_tokens);
            self.output_tokens = usage
                .get("output_tokens")
                .and_then(Value::as_u64)
                .or(self.output_tokens);
        }
    }

    fn finish(&mut self, outcome: &str) {
        if self.finished {
            return;
        }
        self.finished = true;
        if !self.is_sse
            && let Ok(value) = serde_json::from_slice::<Value>(&self.raw)
        {
            self.update_usage(&value);
            self.update_outcome(&value);
            self.capture_event(value);
            if let Some(monitor) = self.ctx.monitor.as_ref() {
                monitor.usage_updated(&self.ctx.req_id, self.input_tokens, self.output_tokens);
            }
        }
        self.write_capture(outcome);
    }

    fn write_capture(&self, outcome: &str) {
        let Some(traffic) = self.ctx.traffic.as_deref() else {
            return;
        };
        if !self.raw.is_empty() {
            traffic.write_bytes(
                if self.is_sse {
                    "032-upstream-response-body.sse"
                } else {
                    "032-upstream-response-body.json"
                },
                &self.raw,
            );
        }
        for event in &self.captured_events {
            traffic.write_json_event("040-upstream-event", event);
        }
        traffic.write_json(
            "033-native-response-capture",
            &json!({
                "outcome": outcome,
                "capturedBytes": self.raw.len(),
                "truncatedBytes": self.raw_truncated,
                "pendingFrameTruncated": self.pending_truncated,
                "capturedEvents": self.captured_events.len(),
                "capturedEventBytes": self.captured_event_bytes,
                "truncatedEvents": self.captured_events_truncated,
                "inputTokens": self.input_tokens,
                "outputTokens": self.output_tokens,
            }),
        );
    }
}

impl Drop for NativeResponseObserver {
    fn drop(&mut self) {
        if !self.finished {
            self.finish("downstream_cancelled");
        }
    }
}

fn find_sse_boundary(bytes: &[u8]) -> Option<(usize, usize)> {
    find_sse_boundary_from(bytes, 0)
}

fn find_sse_boundary_from(bytes: &[u8], start: usize) -> Option<(usize, usize)> {
    for index in start.min(bytes.len())..bytes.len() {
        if bytes[index..].starts_with(b"\r\n\r\n") {
            return Some((index, 4));
        }
        if bytes[index..].starts_with(b"\n\n") || bytes[index..].starts_with(b"\r\r") {
            return Some((index, 2));
        }
    }
    None
}

fn retain_boundary_prefix(bytes: &mut Vec<u8>) {
    let keep = bytes.len().min(3);
    if bytes.len() > keep {
        bytes.drain(..bytes.len() - keep);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    use http_body_util::BodyExt;
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::TcpListener,
    };

    use super::*;

    fn request(body: Value) -> Value {
        body
    }

    fn observer_context() -> RequestContext {
        RequestContext {
            req_id: "native-test".into(),
            session_id: None,
            session_seq: None,
            provider: "codex".into(),
            traffic: None,
            monitor: None,
        }
    }

    #[test]
    fn failed_sse_event_records_native_outcome() {
        let outcome = ResponseOutcome::default();
        let mut observer = NativeResponseObserver::new(observer_context(), true, outcome.clone());
        observer.observe(
            b"event: response.failed\ndata: {\"type\":\"response.failed\",\"response\":{\"error\":{\"message\":\"generation failed\"}}}\n\n",
        );

        assert_eq!(outcome.failure().as_deref(), Some("generation failed"));
    }

    #[test]
    fn completed_json_with_null_error_stays_successful() {
        let outcome = ResponseOutcome::default();
        let mut observer = NativeResponseObserver::new(observer_context(), false, outcome.clone());
        observer
            .observe(br#"{"id":"resp_ok","object":"response","status":"completed","error":null}"#);
        observer.finish("complete");

        assert_eq!(outcome.failure(), None);
        assert!(outcome.has_terminal_success());
    }

    #[test]
    fn completed_sse_event_marks_terminal_success() {
        let outcome = ResponseOutcome::default();
        let mut observer = NativeResponseObserver::new(observer_context(), true, outcome.clone());
        observer.observe(
            b"data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n",
        );

        assert_eq!(outcome.failure(), None);
        assert!(outcome.has_terminal_success());
    }

    #[test]
    fn failed_json_records_error_message() {
        let outcome = ResponseOutcome::default();
        let mut observer = NativeResponseObserver::new(observer_context(), false, outcome.clone());
        observer.observe(
            br#"{"id":"resp_failed","object":"response","status":"failed","error":{"message":"request failed"}}"#,
        );
        observer.finish("complete");

        assert_eq!(outcome.failure().as_deref(), Some("request failed"));
    }

    #[test]
    fn response_error_event_records_failure() {
        let outcome = ResponseOutcome::default();
        let mut observer = NativeResponseObserver::new(observer_context(), true, outcome.clone());
        observer.observe(
            b"event: response.error\ndata: {\"type\":\"response.error\",\"response\":{\"error\":{\"message\":\"stream error\"}}}\n\n",
        );

        assert_eq!(outcome.failure().as_deref(), Some("stream error"));
    }

    #[test]
    fn event_capture_obeys_count_limit() {
        let temp = tempfile::TempDir::new().unwrap();
        let outcome = ResponseOutcome::default();
        let mut context = observer_context();
        context.traffic = Some(Arc::new(crate::traffic::test_capture(
            temp.path().to_path_buf(),
        )));
        let mut observer = NativeResponseObserver::new(context, true, outcome);
        for index in 0..MAX_STREAM_CAPTURE_EVENTS + 10 {
            observer.capture_event(json!({"index": index}));
        }

        assert_eq!(observer.captured_events.len(), MAX_STREAM_CAPTURE_EVENTS);
        assert_eq!(observer.captured_events_truncated, 10);
        observer.finished = true;
    }

    #[test]
    fn native_request_requires_object_and_model() {
        assert!(shape_native_request(&mut json!([])).is_err());
        assert!(shape_native_request(&mut json!({})).is_err());
        assert!(shape_native_request(&mut json!({"model": 7})).is_err());
    }

    #[test]
    fn native_request_resolves_alias_and_fast_tier() {
        let mut body = request(json!({"model":"claude-opus-5","input":[]}));
        let resolved = shape_native_request(&mut body).unwrap();
        assert_eq!(resolved.model, "gpt-5.6-sol");
        assert_eq!(body["model"], "gpt-5.6-sol");
        assert!(resolved.use_responses_lite);

        let mut fast = request(json!({"model":"gpt-5.4-fast","input":[]}));
        let resolved = shape_native_request(&mut fast).unwrap();
        assert_eq!(resolved.model, "gpt-5.4");
        assert_eq!(fast["service_tier"], "priority");
    }

    #[test]
    fn native_request_preserves_parallel_tool_calls() {
        for parallel in [false, true] {
            let mut body = request(json!({
                "model":"gpt-5.4",
                "input":[],
                "parallel_tool_calls":parallel
            }));
            shape_native_request(&mut body).unwrap();
            assert_eq!(body["parallel_tool_calls"], parallel);
        }
    }

    #[test]
    fn explicit_service_tier_is_preserved() {
        let mut body = request(json!({
            "model":"gpt-5.4-fast",
            "service_tier":"flex",
            "input":[]
        }));
        shape_native_request(&mut body).unwrap();
        assert_eq!(body["service_tier"], "flex");
    }

    #[test]
    fn hosted_search_uses_full_lane_and_upgrades_luna() {
        for tool_type in ["web_search", "web_search_preview"] {
            let mut body = request(json!({
                "model":"gpt-5.6-luna",
                "tools":[{"type":tool_type}],
                "input":[]
            }));
            let resolved = shape_native_request(&mut body).unwrap();
            assert_eq!(resolved.model, "gpt-5.6-sol");
            assert!(!resolved.use_responses_lite);
        }
    }

    #[tokio::test]
    async fn openai_error_has_native_envelope() {
        let response = openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "bad model",
            Some("model"),
            Some("invalid"),
        );
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let value: Value = serde_json::from_slice(&bytes).unwrap();
        assert!(value.get("type").is_none());
        assert_eq!(value["error"]["type"], "invalid_request_error");
        assert_eq!(value["error"]["param"], "model");
        assert_eq!(value["error"]["code"], "invalid");
    }

    #[test]
    fn response_headers_use_allowlist() {
        let mut upstream = HeaderMap::new();
        upstream.insert(
            http::header::CONTENT_TYPE,
            "text/event-stream".parse().unwrap(),
        );
        upstream.insert(http::header::SET_COOKIE, "secret=1".parse().unwrap());
        upstream.insert(http::header::CONTENT_LENGTH, "12".parse().unwrap());
        upstream.insert("x-request-id", "req_1".parse().unwrap());
        upstream.insert("x-ratelimit-remaining-requests", "2".parse().unwrap());

        let headers = passthrough_headers(&upstream);
        assert_eq!(
            headers.get(http::header::CONTENT_TYPE).unwrap(),
            "text/event-stream"
        );
        assert_eq!(headers.get("x-request-id").unwrap(), "req_1");
        assert_eq!(headers.get("x-ratelimit-remaining-requests").unwrap(), "2");
        assert!(headers.get(http::header::SET_COOKIE).is_none());
        assert!(headers.get(http::header::CONTENT_LENGTH).is_none());
    }

    #[test]
    fn sse_boundary_handles_lf_and_crlf() {
        assert_eq!(find_sse_boundary(b"data: {}\n\nnext"), Some((8, 2)));
        assert_eq!(find_sse_boundary(b"data: {}\r\n\r\nnext"), Some((8, 4)));
        assert_eq!(find_sse_boundary(b"data: {}"), None);
    }

    #[test]
    fn capacity_events_are_detected_before_forwarding() {
        let frame = concat!(
            "event: response.failed\n",
            "data: {\"type\":\"response.failed\",\"response\":{\"error\":{",
            "\"code\":\"model_at_capacity\",\"message\":\"Selected model is at capacity\"",
            "}}}\n\n"
        );
        let failure = native_capacity_failure_in_frame(frame.as_bytes()).unwrap();
        assert_eq!(failure.status, 529);
        assert!(failure.message.contains("at capacity"));
    }

    #[test]
    fn native_sse_relay_preserves_split_frames_and_swallows_capacity_after_output() {
        let mut relay = NativeSseRelay::new(true);
        let first = relay.push(b"data: {\"type\":\"response.output_text.delta\",\"delta\":\"hel");
        assert!(first.bytes.is_empty());
        assert!(first.capacity_error.is_none());

        let second = relay.push(
            concat!(
                "lo\"}\n\n",
                "event: response.failed\n",
                "data: {\"type\":\"response.failed\",\"response\":{\"error\":{",
                "\"code\":\"model_at_capacity\",\"message\":\"at capacity\"}}}\n\n"
            )
            .as_bytes(),
        );
        assert_eq!(
            second.bytes,
            b"data: {\"type\":\"response.output_text.delta\",\"delta\":\"hello\"}\n\n"
        );
        assert!(second.capacity_error.is_some());
    }

    #[tokio::test]
    async fn stream_head_retries_capacity_without_forwarding_bytes() {
        let body = concat!(
            "data: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\"}}\n\n",
            "event: response.failed\n",
            "data: {\"type\":\"response.failed\",\"response\":{\"error\":{",
            "\"code\":\"model_at_capacity\",\"message\":\"Selected model is at capacity\"}}}\n\n"
        );
        let upstream = NativeUpstreamResponse {
            status: StatusCode::OK,
            headers: HeaderMap::new(),
            stream: Box::pin(futures_util::stream::iter(vec![
                Ok::<Bytes, reqwest::Error>(Bytes::from_static(body.as_bytes())),
            ])),
        };
        let prepared = prepare_native_stream(upstream, &observer_context(), 1_000, true)
            .await
            .unwrap();
        match prepared {
            NativeStreamPreparation::Retry { failure, .. } => {
                assert_eq!(failure.status, 529);
                assert!(failure.message.contains("at capacity"));
            }
            NativeStreamPreparation::Ready { prefix, .. } => {
                panic!("capacity response was forwarded: {prefix:?}")
            }
        }
    }

    #[tokio::test]
    async fn native_backend_retries_capacity_stream_and_relays_success() {
        let capacity_body = concat!(
            "data: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\"}}\n\n",
            "event: response.failed\n",
            "data: {\"type\":\"response.failed\",\"response\":{\"error\":{",
            "\"code\":\"model_at_capacity\",\"message\":\"Selected model is at capacity\"}}}\n\n"
        );
        let success_body = concat!(
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"hello\"}\n\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n"
        );
        let attempts = Arc::new(AtomicUsize::new(0));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server_attempts = attempts.clone();
        let server = tokio::spawn(async move {
            for body in [capacity_body.as_bytes(), success_body.as_bytes()] {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut request = [0_u8; 4096];
                let _ = socket.read(&mut request).await.unwrap();
                server_attempts.fetch_add(1, Ordering::SeqCst);
                let headers = format!(
                    "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                    body.len()
                );
                socket.write_all(headers.as_bytes()).await.unwrap();
                socket.write_all(body).await.unwrap();
                socket.shutdown().await.unwrap();
            }
        });

        let client = CodexHttpClient::new_for_test(
            reqwest::Client::builder().no_proxy().build().unwrap(),
            format!("http://{address}/v1/responses"),
            1_000,
            1_000,
            0,
        );
        client.auth_manager().set_test_auth(
            crate::providers::codex::auth::token_store::StoredAuth {
                access: "test".to_string(),
                refresh: String::new(),
                expires: u64::MAX,
                account_id: None,
            },
        );
        let backend = CodexNativeBackend::with_client(client);
        let response = backend
            .handle(
                json!({"model":"gpt-5.6-sol","stream":true,"input":[]}),
                observer_context(),
            )
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers()[http::header::CONTENT_TYPE],
            "text/event-stream"
        );
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(bytes.as_ref(), success_body.as_bytes());
        server.await.unwrap();
        assert_eq!(attempts.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn stream_head_commits_before_terminal_event_arrives() {
        let first = Bytes::from_static(
            b"data: {\"type\":\"response.output_text.delta\",\"delta\":\"hello\"}\n\n",
        );
        let second = Bytes::from_static(
            b"data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n",
        );
        let upstream = NativeUpstreamResponse {
            status: StatusCode::OK,
            headers: HeaderMap::new(),
            stream: Box::pin(futures_util::stream::iter(vec![
                Ok::<Bytes, reqwest::Error>(first.clone()),
                Ok::<Bytes, reqwest::Error>(second.clone()),
            ])),
        };
        let prepared = prepare_native_stream(upstream, &observer_context(), 1_000, true)
            .await
            .unwrap();
        let NativeStreamPreparation::Ready {
            upstream,
            prefix,
            remainder,
            ..
        } = prepared
        else {
            panic!("successful stream must be ready for relay")
        };
        assert_eq!(prefix, first);
        assert!(remainder.is_empty());
        let mut stream = upstream.stream;
        assert_eq!(stream.next().await.unwrap().unwrap(), second);
    }

    #[tokio::test]
    async fn stream_requested_without_content_type_keeps_sse_relay_shape() {
        let body = concat!(
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"hello\"}\n\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n"
        );
        let upstream = NativeUpstreamResponse {
            status: StatusCode::OK,
            headers: HeaderMap::new(),
            stream: Box::pin(futures_util::stream::iter(vec![
                Ok::<Bytes, reqwest::Error>(Bytes::from_static(body.as_bytes())),
            ])),
        };
        let response = passthrough_response(
            upstream,
            observer_context(),
            1_000,
            true,
            Bytes::new(),
            Bytes::new(),
            true,
        );
        assert_eq!(
            response.headers()[http::header::CONTENT_TYPE],
            "text/event-stream"
        );
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(bytes.as_ref(), body.as_bytes());
    }
}
