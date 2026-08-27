use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use sha2::{Digest, Sha256};

use crate::request_identity::ConversationIdentity;

use super::translate::request::{ResponsesInputItem, ResponsesRequest};

const TTL_MS: u64 = 30 * 60 * 1000;
const MAX_STATES: usize = 10_000;
const MAX_DIAGNOSTIC_ITEMS_PER_STATE: usize = 4_096;
const MAX_DIAGNOSTIC_STATES: usize = 64;

type Fingerprint = [u8; 32];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum InputItemKind {
    AdditionalTools,
    Message,
    FunctionCall,
    FunctionCallOutput,
    Reasoning,
    Compaction,
    CompactionTrigger,
}

impl InputItemKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::AdditionalTools => "additional_tools",
            Self::Message => "message",
            Self::FunctionCall => "function_call",
            Self::FunctionCallOutput => "function_call_output",
            Self::Reasoning => "reasoning",
            Self::Compaction => "compaction",
            Self::CompactionTrigger => "compaction_trigger",
        }
    }
}

#[derive(Clone)]
struct DiagnosticItem {
    fingerprint: Fingerprint,
    kind: InputItemKind,
}

#[derive(Clone)]
enum TranscriptDiagnostics {
    Full(Vec<DiagnosticItem>),
    ItemLimitExceeded,
    Evicted,
}

impl TranscriptDiagnostics {
    fn coverage(&self) -> &'static str {
        match self {
            Self::Full(_) => "full",
            Self::ItemLimitExceeded => "item_limit_exceeded",
            Self::Evicted => "evicted",
        }
    }

    fn is_full(&self) -> bool {
        matches!(self, Self::Full(_))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ContinuationMismatch {
    pub(crate) mismatch_kind: &'static str,
    pub(crate) expected_prefix_count: usize,
    pub(crate) actual_input_count: usize,
    pub(crate) first_mismatch_index: Option<usize>,
    pub(crate) expected_item_type: Option<&'static str>,
    pub(crate) actual_item_type: Option<&'static str>,
    pub(crate) diagnostic_coverage: &'static str,
}

#[derive(Clone)]
struct ContinuationState {
    response_id: String,
    socket_id: u64,
    request_fingerprint: Fingerprint,
    transcript_fingerprint: Fingerprint,
    transcript_item_count: usize,
    transcript_diagnostics: TranscriptDiagnostics,
    updated_at: u64,
}

struct OwnerState {
    current_turn: u64,
    continuation: Option<ContinuationState>,
    updated_at: u64,
}

#[derive(Default)]
struct ContinuationRegistry {
    owners: HashMap<ConversationIdentity, OwnerState>,
}

static REGISTRY: Mutex<Option<ContinuationRegistry>> = Mutex::new(None);
static NEXT_TURN_ID: AtomicU64 = AtomicU64::new(1);

#[cfg(test)]
static TEST_REGISTRY_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[cfg(test)]
pub(crate) fn lock_continuation_registry_for_tests() -> tokio::sync::MutexGuard<'static, ()> {
    TEST_REGISTRY_LOCK.blocking_lock()
}

#[cfg(test)]
pub(crate) async fn lock_continuation_registry_for_async_tests()
-> tokio::sync::MutexGuard<'static, ()> {
    TEST_REGISTRY_LOCK.lock().await
}

#[derive(Clone)]
pub struct ContinuationCandidate {
    pub turn_id: Option<u64>,
    pub previous_response_id: Option<String>,
    pub input_delta: Option<Vec<ResponsesInputItem>>,
    pub input_delta_count: usize,
    pub disabled_reason: Option<String>,
}

#[derive(Clone)]
pub(crate) struct ContinuationReservation {
    candidate: ContinuationCandidate,
    owner: Option<ConversationIdentity>,
    origin_socket_id: Option<u64>,
    mismatch: Option<ContinuationMismatch>,
}

impl ContinuationReservation {
    pub(crate) fn new(
        candidate: ContinuationCandidate,
        owner: Option<ConversationIdentity>,
        origin_socket_id: Option<u64>,
    ) -> Self {
        Self {
            candidate,
            owner,
            origin_socket_id,
            mismatch: None,
        }
    }

    pub(crate) fn from_public_candidate(candidate: &ContinuationCandidate) -> Self {
        Self::new(candidate.clone(), None, None)
    }

    pub(crate) fn for_owner_turn(
        owner: Option<&ConversationIdentity>,
        turn_id: Option<u64>,
    ) -> Self {
        Self::new(
            ContinuationCandidate {
                turn_id,
                previous_response_id: None,
                input_delta: None,
                input_delta_count: 0,
                disabled_reason: None,
            },
            owner.cloned(),
            None,
        )
    }

    pub(crate) fn candidate(&self) -> &ContinuationCandidate {
        &self.candidate
    }

    pub(crate) fn mismatch(&self) -> Option<&ContinuationMismatch> {
        self.mismatch.as_ref()
    }

    fn with_mismatch(mut self, mismatch: ContinuationMismatch) -> Self {
        self.mismatch = Some(mismatch);
        self
    }

    pub(crate) fn owner(&self) -> Option<&ConversationIdentity> {
        self.owner.as_ref()
    }

    pub(crate) fn turn_id(&self) -> Option<u64> {
        self.candidate.turn_id
    }

    pub(crate) fn origin_socket_id(&self) -> Option<u64> {
        self.origin_socket_id
    }

    pub(crate) fn into_candidate(self) -> ContinuationCandidate {
        self.candidate
    }

    pub(crate) fn full_context_retry(&self) -> Self {
        let mut candidate = self.candidate.clone();
        candidate.previous_response_id = None;
        candidate.input_delta = None;
        candidate.disabled_reason = Some("full_context_retry".to_string());
        Self::new(candidate, self.owner.clone(), None)
    }
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

#[deprecated(note = "use the owner-aware provider flow for typed conversation ownership")]
pub fn continuation_candidate(
    session_id: Option<&str>,
    body: &ResponsesRequest,
    enabled: bool,
) -> ContinuationCandidate {
    let owner = session_id.map(|session_id| ConversationIdentity::Main(session_id.to_owned()));
    continuation_candidate_inner(owner.as_ref(), body, enabled, "missing_session").into_candidate()
}

pub(crate) fn continuation_candidate_for_owner(
    owner: Option<&ConversationIdentity>,
    body: &ResponsesRequest,
    enabled: bool,
) -> ContinuationReservation {
    continuation_candidate_inner(owner, body, enabled, "missing_identity")
}

fn continuation_candidate_inner(
    owner: Option<&ConversationIdentity>,
    body: &ResponsesRequest,
    enabled: bool,
    missing_owner_reason: &str,
) -> ContinuationReservation {
    if !enabled {
        return ContinuationReservation::new(
            ContinuationCandidate {
                turn_id: None,
                previous_response_id: None,
                input_delta: None,
                input_delta_count: body.input.len(),
                disabled_reason: Some("disabled".to_string()),
            },
            owner.cloned(),
            None,
        );
    }

    let Some(owner) = owner else {
        return ContinuationReservation::new(
            ContinuationCandidate {
                turn_id: None,
                previous_response_id: None,
                input_delta: None,
                input_delta_count: body.input.len(),
                disabled_reason: Some(missing_owner_reason.to_string()),
            },
            None,
            None,
        );
    };

    let turn_id = NEXT_TURN_ID.fetch_add(1, Ordering::Relaxed);
    let now = now_ms();
    let (state, superseded_turn) = {
        let mut guard = REGISTRY.lock().unwrap();
        let registry = guard.get_or_insert_with(ContinuationRegistry::default);
        let existing = registry.owners.remove(owner);
        let superseded_turn = existing.is_some();
        let state = existing.and_then(|owner| owner.continuation);
        registry.owners.insert(
            owner.clone(),
            OwnerState {
                current_turn: turn_id,
                continuation: None,
                updated_at: now,
            },
        );
        evict_oldest(registry);
        (state, superseded_turn)
    };

    continuation_candidate_from_state(owner, turn_id, body, state, superseded_turn, now)
}

fn continuation_candidate_from_state(
    owner: &ConversationIdentity,
    turn_id: u64,
    body: &ResponsesRequest,
    state: Option<ContinuationState>,
    superseded_turn: bool,
    now: u64,
) -> ContinuationReservation {
    let state = match state {
        Some(state) if now.saturating_sub(state.updated_at) <= TTL_MS => state,
        Some(_) | None => {
            return ContinuationReservation::new(
                ContinuationCandidate {
                    turn_id: Some(turn_id),
                    previous_response_id: None,
                    input_delta: None,
                    input_delta_count: body.input.len(),
                    disabled_reason: Some(if superseded_turn {
                        "superseded_turn".to_string()
                    } else {
                        "missing_state".to_string()
                    }),
                },
                Some(owner.clone()),
                None,
            );
        }
    };

    let Some(request_fingerprint) = request_properties_fingerprint(body) else {
        return ContinuationReservation::new(
            ContinuationCandidate {
                turn_id: Some(turn_id),
                previous_response_id: None,
                input_delta: None,
                input_delta_count: body.input.len(),
                disabled_reason: Some("fingerprint_failed".to_string()),
            },
            Some(owner.clone()),
            None,
        );
    };
    if request_fingerprint != state.request_fingerprint {
        return ContinuationReservation::new(
            ContinuationCandidate {
                turn_id: Some(turn_id),
                previous_response_id: None,
                input_delta: None,
                input_delta_count: body.input.len(),
                disabled_reason: Some("prompt_changed".to_string()),
            },
            Some(owner.clone()),
            None,
        );
    }

    let suffix = match input_suffix_after_fingerprint(
        &body.input,
        state.transcript_item_count,
        state.transcript_fingerprint,
        &state.transcript_diagnostics,
    ) {
        Ok(suffix) => suffix,
        Err(mismatch) => {
            return ContinuationReservation::new(
                ContinuationCandidate {
                    turn_id: Some(turn_id),
                    previous_response_id: None,
                    input_delta: None,
                    input_delta_count: body.input.len(),
                    disabled_reason: Some("not_append_only".to_string()),
                },
                Some(owner.clone()),
                None,
            )
            .with_mismatch(mismatch);
        }
    };

    ContinuationReservation::new(
        ContinuationCandidate {
            turn_id: Some(turn_id),
            previous_response_id: Some(state.response_id),
            input_delta_count: suffix.len(),
            input_delta: Some(suffix),
            disabled_reason: None,
        },
        Some(owner.clone()),
        Some(state.socket_id),
    )
}

#[deprecated(note = "recording without typed socket provenance is not reusable")]
pub fn record_continuation(
    session_id: Option<&str>,
    turn_id: Option<u64>,
    request_body: &ResponsesRequest,
    response_id: Option<&str>,
    output_items: &[ResponsesInputItem],
) {
    let owner = session_id.map(|session_id| ConversationIdentity::Main(session_id.to_owned()));
    let reservation = ContinuationReservation::new(
        ContinuationCandidate {
            turn_id,
            previous_response_id: None,
            input_delta: None,
            input_delta_count: request_body.input.len(),
            disabled_reason: Some("legacy_recording_without_socket".to_string()),
        },
        owner,
        None,
    );
    record_continuation_for_owner(&reservation, request_body, response_id, None, output_items);
}

pub(crate) fn record_continuation_for_owner(
    reservation: &ContinuationReservation,
    request_body: &ResponsesRequest,
    response_id: Option<&str>,
    socket_id: Option<u64>,
    output_items: &[ResponsesInputItem],
) {
    let (owner, turn_id) = match (reservation.owner(), reservation.turn_id()) {
        (Some(owner), Some(turn_id)) => (owner, turn_id),
        _ => return,
    };

    let (response_id, socket_id) = match (response_id, socket_id) {
        (Some(response_id), Some(socket_id)) if socket_id != 0 => {
            (response_id.to_string(), socket_id)
        }
        _ => {
            abort_continuation_inner(Some(owner), Some(turn_id));
            return;
        }
    };
    let Some((transcript_fingerprint, transcript_item_count, transcript_diagnostics)) =
        input_items_fingerprint_with_diagnostics(request_body.input.iter().chain(output_items))
    else {
        abort_continuation_inner(Some(owner), Some(turn_id));
        return;
    };
    let Some(request_fingerprint) = request_properties_fingerprint(request_body) else {
        abort_continuation_inner(Some(owner), Some(turn_id));
        return;
    };

    let state = ContinuationState {
        response_id,
        socket_id,
        request_fingerprint,
        transcript_fingerprint,
        transcript_item_count,
        transcript_diagnostics,
        updated_at: now_ms(),
    };

    let mut guard = REGISTRY.lock().unwrap();
    let Some(registry) = guard.as_mut() else {
        return;
    };
    let Some(owner_state) = registry.owners.get_mut(owner) else {
        return;
    };
    if owner_state.current_turn != turn_id {
        return;
    }
    owner_state.continuation = Some(state);
    evict_oldest(registry);
    trim_diagnostic_states(registry, owner);
}

#[deprecated(note = "use the owner-aware provider flow for typed conversation ownership")]
pub fn abort_continuation(session_id: Option<&str>, turn_id: Option<u64>) {
    let owner = session_id.map(|session_id| ConversationIdentity::Main(session_id.to_owned()));
    abort_continuation_inner(owner.as_ref(), turn_id);
}

pub(crate) fn abort_continuation_for_owner(reservation: &ContinuationReservation) {
    abort_continuation_inner(reservation.owner(), reservation.turn_id());
}

fn abort_continuation_inner(owner: Option<&ConversationIdentity>, turn_id: Option<u64>) {
    let (Some(owner), Some(turn_id)) = (owner, turn_id) else {
        return;
    };
    let mut guard = REGISTRY.lock().unwrap();
    let Some(registry) = guard.as_mut() else {
        return;
    };
    if registry
        .owners
        .get(owner)
        .is_some_and(|state| state.current_turn == turn_id)
    {
        registry.owners.remove(owner);
    }
}

#[deprecated(note = "use the owner-aware provider flow for typed conversation ownership")]
pub fn if_current_turn<T>(
    session_id: Option<&str>,
    turn_id: Option<u64>,
    action: impl FnOnce() -> T,
) -> Option<T> {
    let owner = session_id.map(|session_id| ConversationIdentity::Main(session_id.to_owned()));
    if_current_turn_inner(owner.as_ref(), turn_id, action)
}

pub(crate) fn if_current_turn_for_owner<T>(
    reservation: &ContinuationReservation,
    action: impl FnOnce() -> T,
) -> Option<T> {
    if_current_turn_inner(reservation.owner(), reservation.turn_id(), action)
}

fn if_current_turn_inner<T>(
    owner: Option<&ConversationIdentity>,
    turn_id: Option<u64>,
    action: impl FnOnce() -> T,
) -> Option<T> {
    let (Some(owner), Some(turn_id)) = (owner, turn_id) else {
        return None;
    };
    let guard = REGISTRY.lock().unwrap();
    let current = guard
        .as_ref()
        .and_then(|registry| registry.owners.get(owner))
        .is_some_and(|state| state.current_turn == turn_id);
    current.then(action)
}

#[deprecated(note = "use the owner-aware provider flow for typed conversation ownership")]
pub fn with_current_turn(
    session_id: Option<&str>,
    turn_id: Option<u64>,
    action: impl FnOnce(),
) -> bool {
    let owner = session_id.map(|session_id| ConversationIdentity::Main(session_id.to_owned()));
    if_current_turn_inner(owner.as_ref(), turn_id, action).is_some()
}

pub(crate) fn with_current_turn_for_owner(
    reservation: &ContinuationReservation,
    action: impl FnOnce(),
) -> bool {
    if_current_turn_for_owner(reservation, action).is_some()
}

#[deprecated(note = "use the owner-aware provider flow for typed conversation ownership")]
pub fn is_current_turn(session_id: Option<&str>, turn_id: Option<u64>) -> bool {
    let owner = session_id.map(|session_id| ConversationIdentity::Main(session_id.to_owned()));
    is_current_turn_inner(owner.as_ref(), turn_id)
}

#[allow(dead_code)]
pub(crate) fn is_current_turn_for_owner(reservation: &ContinuationReservation) -> bool {
    is_current_turn_inner(reservation.owner(), reservation.turn_id())
}

fn is_current_turn_inner(owner: Option<&ConversationIdentity>, turn_id: Option<u64>) -> bool {
    let (Some(owner), Some(turn_id)) = (owner, turn_id) else {
        return false;
    };
    let guard = REGISTRY.lock().unwrap();
    guard
        .as_ref()
        .and_then(|registry| registry.owners.get(owner))
        .is_some_and(|state| state.current_turn == turn_id)
}

#[deprecated(note = "use the owner-aware provider flow for typed conversation ownership")]
pub fn clear_continuation(session_id: Option<&str>) {
    let owner = session_id.map(|session_id| ConversationIdentity::Main(session_id.to_owned()));
    clear_continuation_for_owner(owner.as_ref());
}

pub(crate) fn clear_continuation_for_owner(owner: Option<&ConversationIdentity>) {
    let Some(owner) = owner else {
        return;
    };
    let mut guard = REGISTRY.lock().unwrap();
    let Some(registry) = guard.as_mut() else {
        return;
    };
    registry.owners.remove(owner);
}

pub(crate) fn continuation_origin_matches(owner: &ConversationIdentity, socket_id: u64) -> bool {
    let now = now_ms();
    let guard = REGISTRY.lock().unwrap();
    guard
        .as_ref()
        .and_then(|registry| registry.owners.get(owner))
        .and_then(|state| state.continuation.as_ref())
        .is_some_and(|continuation| {
            continuation.socket_id == socket_id
                && now.saturating_sub(continuation.updated_at) <= TTL_MS
        })
}

#[deprecated(note = "use the owner-aware test helper for typed conversation ownership")]
pub fn has_continuation_for_tests(session_id: &str) -> bool {
    let owner = ConversationIdentity::Main(session_id.to_owned());
    has_continuation_for_owner_for_tests(&owner)
}

pub(crate) fn has_continuation_for_owner_for_tests(owner: &ConversationIdentity) -> bool {
    let guard = REGISTRY.lock().unwrap();
    guard
        .as_ref()
        .and_then(|registry| registry.owners.get(owner))
        .is_some_and(|state| state.continuation.is_some())
}

pub fn clear_all_continuations_for_tests() {
    let mut guard = REGISTRY.lock().unwrap();
    *guard = None;
}

fn input_suffix_after_fingerprint(
    input: &[ResponsesInputItem],
    prefix_item_count: usize,
    prefix_fingerprint: Fingerprint,
    diagnostics: &TranscriptDiagnostics,
) -> Result<Vec<ResponsesInputItem>, ContinuationMismatch> {
    if prefix_item_count > input.len() {
        let first_mismatch_index = input.len();
        let expected_item_type = match diagnostics {
            TranscriptDiagnostics::Full(items) => items
                .get(first_mismatch_index)
                .map(|item| item.kind.as_str()),
            TranscriptDiagnostics::ItemLimitExceeded | TranscriptDiagnostics::Evicted => None,
        };
        return Err(ContinuationMismatch {
            mismatch_kind: "input_shorter_than_transcript",
            expected_prefix_count: prefix_item_count,
            actual_input_count: input.len(),
            first_mismatch_index: Some(first_mismatch_index),
            expected_item_type,
            actual_item_type: None,
            diagnostic_coverage: diagnostics.coverage(),
        });
    }

    let mut first_item_mismatch = None;
    let current_fingerprint = match diagnostics {
        TranscriptDiagnostics::Full(expected_items)
            if expected_items.len() == prefix_item_count =>
        {
            let mut hasher = Sha256::new();
            for (index, (actual, expected)) in input[..prefix_item_count]
                .iter()
                .zip(expected_items)
                .enumerate()
            {
                let Some(actual_fingerprint) = input_item_fingerprint(actual) else {
                    return Err(ContinuationMismatch {
                        mismatch_kind: "item_fingerprint_failed",
                        expected_prefix_count: prefix_item_count,
                        actual_input_count: input.len(),
                        first_mismatch_index: Some(index),
                        expected_item_type: Some(expected.kind.as_str()),
                        actual_item_type: Some(input_item_kind(actual).as_str()),
                        diagnostic_coverage: diagnostics.coverage(),
                    });
                };
                hasher.update(actual_fingerprint);
                if first_item_mismatch.is_none() && actual_fingerprint != expected.fingerprint {
                    first_item_mismatch = Some((
                        index,
                        expected.kind.as_str(),
                        input_item_kind(actual).as_str(),
                    ));
                }
            }
            let Ok(item_count) = u64::try_from(prefix_item_count) else {
                return Err(ContinuationMismatch {
                    mismatch_kind: "input_fingerprint_failed",
                    expected_prefix_count: prefix_item_count,
                    actual_input_count: input.len(),
                    first_mismatch_index: None,
                    expected_item_type: None,
                    actual_item_type: None,
                    diagnostic_coverage: diagnostics.coverage(),
                });
            };
            hasher.update(item_count.to_be_bytes());
            Some(hasher.finalize().into())
        }
        TranscriptDiagnostics::Full(_)
        | TranscriptDiagnostics::ItemLimitExceeded
        | TranscriptDiagnostics::Evicted => {
            input_items_fingerprint(input[..prefix_item_count].iter())
        }
    };
    if current_fingerprint == Some(prefix_fingerprint) {
        return Ok(input[prefix_item_count..].to_vec());
    }

    if let Some((index, expected_item_type, actual_item_type)) = first_item_mismatch {
        return Err(ContinuationMismatch {
            mismatch_kind: "item_fingerprint_mismatch",
            expected_prefix_count: prefix_item_count,
            actual_input_count: input.len(),
            first_mismatch_index: Some(index),
            expected_item_type: Some(expected_item_type),
            actual_item_type: Some(actual_item_type),
            diagnostic_coverage: diagnostics.coverage(),
        });
    }

    Err(ContinuationMismatch {
        mismatch_kind: if current_fingerprint.is_some() {
            "aggregate_fingerprint_mismatch"
        } else {
            "input_fingerprint_failed"
        },
        expected_prefix_count: prefix_item_count,
        actual_input_count: input.len(),
        first_mismatch_index: None,
        expected_item_type: None,
        actual_item_type: None,
        diagnostic_coverage: diagnostics.coverage(),
    })
}

fn input_items_fingerprint<'a>(
    items: impl IntoIterator<Item = &'a ResponsesInputItem>,
) -> Option<Fingerprint> {
    let mut hasher = Sha256::new();
    let mut item_count = 0_u64;
    for item in items {
        item_count = item_count.checked_add(1)?;
        hasher.update(input_item_fingerprint(item)?);
    }
    hasher.update(item_count.to_be_bytes());
    Some(hasher.finalize().into())
}

fn input_items_fingerprint_with_diagnostics<'a>(
    items: impl IntoIterator<Item = &'a ResponsesInputItem>,
) -> Option<(Fingerprint, usize, TranscriptDiagnostics)> {
    let mut hasher = Sha256::new();
    let mut item_count = 0_usize;
    let mut diagnostics = Some(Vec::new());
    for item in items {
        item_count = item_count.checked_add(1)?;
        let fingerprint = input_item_fingerprint(item)?;
        hasher.update(fingerprint);
        if let Some(items) = diagnostics.as_mut() {
            if items.len() < MAX_DIAGNOSTIC_ITEMS_PER_STATE {
                items.push(DiagnosticItem {
                    fingerprint,
                    kind: input_item_kind(item),
                });
            } else {
                diagnostics = None;
            }
        }
    }
    hasher.update(u64::try_from(item_count).ok()?.to_be_bytes());
    let diagnostics = diagnostics.map_or(
        TranscriptDiagnostics::ItemLimitExceeded,
        TranscriptDiagnostics::Full,
    );
    Some((hasher.finalize().into(), item_count, diagnostics))
}

fn input_item_kind(item: &ResponsesInputItem) -> InputItemKind {
    match item {
        ResponsesInputItem::AdditionalTools { .. } => InputItemKind::AdditionalTools,
        ResponsesInputItem::Message { .. } => InputItemKind::Message,
        ResponsesInputItem::FunctionCall { .. } => InputItemKind::FunctionCall,
        ResponsesInputItem::FunctionCallOutput { .. } => InputItemKind::FunctionCallOutput,
        ResponsesInputItem::Reasoning { .. } => InputItemKind::Reasoning,
        ResponsesInputItem::Compaction { .. } => InputItemKind::Compaction,
        ResponsesInputItem::CompactionTrigger => InputItemKind::CompactionTrigger,
    }
}

/// Hashes transcript items according to continuation prefix semantics.
///
/// `function_call.arguments` is a JSON string that is asymmetric across the two
/// sides: the recorded transcript keeps the raw text the model streamed, while
/// the next request re-serializes the client's parsed tool input. Canonicalize
/// valid JSON so key ordering and whitespace do not break an append-only prefix;
/// malformed arguments retain exact-text semantics.
fn input_item_fingerprint(item: &ResponsesInputItem) -> Option<Fingerprint> {
    let mut hasher = Sha256::new();
    match item {
        ResponsesInputItem::FunctionCall {
            call_id,
            name,
            arguments,
        } => {
            hash_bytes(&mut hasher, b"function_call");
            hash_bytes(&mut hasher, call_id.as_bytes());
            hash_bytes(&mut hasher, name.as_bytes());
            match serde_json::from_str::<serde_json::Value>(arguments) {
                Ok(value) => {
                    hash_bytes(&mut hasher, b"arguments_json");
                    hash_stable_json(&mut hasher, &value);
                }
                Err(_) => {
                    hash_bytes(&mut hasher, b"arguments_raw");
                    hash_bytes(&mut hasher, arguments.as_bytes());
                }
            }
        }
        _ => {
            hash_bytes(&mut hasher, b"serialized_item");
            let value = serde_json::to_value(item).ok()?;
            hash_stable_json(&mut hasher, &value);
        }
    }
    Some(hasher.finalize().into())
}

fn request_properties_fingerprint(body: &ResponsesRequest) -> Option<Fingerprint> {
    let ResponsesRequest {
        model,
        instructions,
        input: _,
        tools,
        tool_choice,
        store,
        stream,
        parallel_tool_calls,
        include,
        client_metadata,
        service_tier,
        prompt_cache_key,
        text,
        reasoning,
    } = body;
    let properties = (
        model,
        instructions,
        tools,
        tool_choice,
        store,
        stream,
        parallel_tool_calls,
        include,
        client_metadata,
        service_tier,
        prompt_cache_key,
        text,
        reasoning,
    );
    let value = serde_json::to_value(properties).ok()?;
    let mut hasher = Sha256::new();
    hash_stable_json(&mut hasher, &value);
    Some(hasher.finalize().into())
}

fn hash_stable_json(hasher: &mut Sha256, value: &serde_json::Value) {
    match value {
        serde_json::Value::Null => hasher.update([0]),
        serde_json::Value::Bool(false) => hasher.update([1]),
        serde_json::Value::Bool(true) => hasher.update([2]),
        serde_json::Value::Number(number) => {
            hasher.update([3]);
            hash_bytes(hasher, number.to_string().as_bytes());
        }
        serde_json::Value::String(string) => {
            hasher.update([4]);
            hash_bytes(hasher, string.as_bytes());
        }
        serde_json::Value::Array(items) => {
            hasher.update([5]);
            hasher.update((items.len() as u64).to_be_bytes());
            for item in items {
                hash_stable_json(hasher, item);
            }
        }
        serde_json::Value::Object(object) => {
            hasher.update([6]);
            hasher.update((object.len() as u64).to_be_bytes());
            let mut entries: Vec<_> = object.iter().collect();
            entries.sort_by_key(|(key, _)| *key);
            for (key, value) in entries {
                hash_bytes(hasher, key.as_bytes());
                hash_stable_json(hasher, value);
            }
        }
    }
}

fn hash_bytes(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_be_bytes());
    hasher.update(bytes);
}

fn trim_diagnostic_states(
    registry: &mut ContinuationRegistry,
    protected_owner: &ConversationIdentity,
) {
    let full_count = registry
        .owners
        .values()
        .filter(|state| {
            state
                .continuation
                .as_ref()
                .is_some_and(|continuation| continuation.transcript_diagnostics.is_full())
        })
        .count();
    let excess = full_count.saturating_sub(MAX_DIAGNOSTIC_STATES);
    if excess == 0 {
        return;
    }

    let mut candidates = registry
        .owners
        .iter()
        .filter(|(owner, state)| {
            *owner != protected_owner
                && state
                    .continuation
                    .as_ref()
                    .is_some_and(|continuation| continuation.transcript_diagnostics.is_full())
        })
        .map(|(owner, state)| (owner.clone(), state.updated_at))
        .collect::<Vec<_>>();
    candidates.sort_unstable_by_key(|(_, updated_at)| *updated_at);
    for (owner, _) in candidates.into_iter().take(excess) {
        if let Some(continuation) = registry
            .owners
            .get_mut(&owner)
            .and_then(|state| state.continuation.as_mut())
        {
            continuation.transcript_diagnostics = TranscriptDiagnostics::Evicted;
        }
    }
}

fn evict_oldest(registry: &mut ContinuationRegistry) {
    while registry.owners.len() > MAX_STATES {
        let owner = registry
            .owners
            .iter()
            .min_by_key(|(_, state)| state.updated_at)
            .map(|(owner, _)| owner.clone());
        let Some(owner) = owner else {
            break;
        };
        registry.owners.remove(&owner);
    }
}

#[cfg(test)]
mod tests {
    use super::super::translate::request::ResponsesFunctionCallOutput;
    use super::*;
    use serde_json::json;

    fn lock_registry() -> tokio::sync::MutexGuard<'static, ()> {
        let guard = lock_continuation_registry_for_tests();
        clear_all_continuations_for_tests();
        guard
    }

    fn main_owner(session_id: &str) -> ConversationIdentity {
        ConversationIdentity::Main(session_id.to_string())
    }

    fn agent_owner(session_id: &str, agent_id: &str) -> ConversationIdentity {
        ConversationIdentity::Agent(session_id.to_string(), agent_id.to_string())
    }

    fn input(text: &str) -> ResponsesInputItem {
        ResponsesInputItem::Message {
            role: "user".to_string(),
            content: vec![
                super::super::translate::request::ResponsesContentPart::InputText {
                    text: text.to_string(),
                },
            ],
        }
    }

    fn request_with_input(
        input: Vec<ResponsesInputItem>,
        extra: Option<serde_json::Value>,
    ) -> ResponsesRequest {
        let mut fields = serde_json::Map::new();
        fields.insert("model".into(), json!("gpt-5.5"));
        fields.insert("input".into(), json!(input));
        fields.insert("store".into(), json!(false));
        fields.insert("stream".into(), json!(true));
        fields.insert("text".into(), json!({"verbosity": "low"}));
        fields.insert("parallel_tool_calls".into(), json!(true));
        if let Some(extras) = extra
            && let Some(obj) = extras.as_object()
        {
            for (key, value) in obj {
                fields.insert(key.clone(), value.clone());
            }
        }
        serde_json::from_value(serde_json::Value::Object(fields)).unwrap()
    }

    fn start_and_record(
        owner: &ConversationIdentity,
        request: &ResponsesRequest,
        response_id: &str,
    ) {
        let reservation = continuation_candidate_for_owner(Some(owner), request, true);
        record_continuation_for_owner(&reservation, request, Some(response_id), Some(1), &[]);
    }

    #[test]
    #[allow(deprecated)]
    fn disabled_and_missing_identity_requests_are_stateless() {
        let _registry_guard = lock_registry();
        let request = request_with_input(vec![input("one")], None);
        let owner = main_owner("session-a");

        let disabled = continuation_candidate_for_owner(Some(&owner), &request, false);
        assert_eq!(disabled.owner(), Some(&owner));
        assert_eq!(disabled.turn_id(), None);
        assert_eq!(disabled.candidate().input_delta_count, request.input.len());
        assert_eq!(
            disabled.candidate().disabled_reason.as_deref(),
            Some("disabled")
        );

        let missing = continuation_candidate_for_owner(None, &request, true);
        assert_eq!(missing.owner(), None);
        assert_eq!(missing.turn_id(), None);
        assert_eq!(missing.candidate().input_delta_count, request.input.len());
        assert_eq!(
            missing.candidate().disabled_reason.as_deref(),
            Some("missing_identity")
        );

        let legacy_missing = continuation_candidate(None, &request, true);
        assert_eq!(
            legacy_missing.disabled_reason.as_deref(),
            Some("missing_session")
        );
    }

    #[test]
    fn sibling_agents_reserve_and_publish_independently() {
        let _registry_guard = lock_registry();
        let sibling_one = agent_owner("session-a", "agent-one");
        let sibling_two = agent_owner("session-a", "agent-two");
        let first_request = request_with_input(vec![input("one")], None);

        let first = continuation_candidate_for_owner(Some(&sibling_one), &first_request, true);
        let second = continuation_candidate_for_owner(Some(&sibling_two), &first_request, true);
        assert_ne!(first.turn_id(), second.turn_id());
        record_continuation_for_owner(&first, &first_request, Some("resp_one"), Some(11), &[]);
        record_continuation_for_owner(&second, &first_request, Some("resp_two"), Some(22), &[]);
        assert!(has_continuation_for_owner_for_tests(&sibling_one));
        assert!(has_continuation_for_owner_for_tests(&sibling_two));

        let next_request = request_with_input(vec![input("one"), input("two")], None);
        let first_next = continuation_candidate_for_owner(Some(&sibling_one), &next_request, true);
        let second_next = continuation_candidate_for_owner(Some(&sibling_two), &next_request, true);
        assert_eq!(
            first_next.candidate().previous_response_id.as_deref(),
            Some("resp_one")
        );
        assert_eq!(first_next.origin_socket_id(), Some(11));
        assert_eq!(
            second_next.candidate().previous_response_id.as_deref(),
            Some("resp_two")
        );
        assert_eq!(second_next.origin_socket_id(), Some(22));
    }

    #[test]
    fn different_owner_completion_order_cannot_interfere() {
        let _registry_guard = lock_registry();
        let main = main_owner("session-a");
        let agent = agent_owner("session-a", "agent-a");
        let request = request_with_input(vec![input("one")], None);
        let main_reservation = continuation_candidate_for_owner(Some(&main), &request, true);
        let agent_reservation = continuation_candidate_for_owner(Some(&agent), &request, true);

        record_continuation_for_owner(
            &agent_reservation,
            &request,
            Some("resp_agent"),
            Some(1),
            &[],
        );
        record_continuation_for_owner(&main_reservation, &request, Some("resp_main"), Some(1), &[]);
        abort_continuation_for_owner(&ContinuationReservation::new(
            ContinuationCandidate {
                turn_id: agent_reservation.turn_id(),
                previous_response_id: None,
                input_delta: None,
                input_delta_count: 0,
                disabled_reason: None,
            },
            Some(main.clone()),
            None,
        ));

        assert!(has_continuation_for_owner_for_tests(&main));
        assert!(has_continuation_for_owner_for_tests(&agent));
        let next = request_with_input(vec![input("one"), input("two")], None);
        assert_eq!(
            continuation_candidate_for_owner(Some(&agent), &next, true)
                .candidate()
                .previous_response_id
                .as_deref(),
            Some("resp_agent")
        );
    }

    #[test]
    fn missing_response_id_aborts_only_the_current_owner() {
        let _registry_guard = lock_registry();
        let owner = main_owner("session-a");
        let sibling = agent_owner("session-a", "agent-a");
        let request = request_with_input(vec![input("one")], None);
        start_and_record(&owner, &request, "resp_main");
        start_and_record(&sibling, &request, "resp_agent");

        let reservation = continuation_candidate_for_owner(Some(&owner), &request, true);
        record_continuation_for_owner(&reservation, &request, None, Some(1), &[]);

        assert!(!has_continuation_for_owner_for_tests(&owner));
        assert!(has_continuation_for_owner_for_tests(&sibling));
    }

    #[test]
    fn missing_socket_id_does_not_publish_reusable_state() {
        let _registry_guard = lock_registry();
        let owner = main_owner("session-no-socket");
        let request = request_with_input(vec![input("one")], None);
        let reservation = continuation_candidate_for_owner(Some(&owner), &request, true);

        record_continuation_for_owner(
            &reservation,
            &request,
            Some("resp_without_socket"),
            None,
            &[],
        );

        assert!(!has_continuation_for_owner_for_tests(&owner));
        let next = continuation_candidate_for_owner(Some(&owner), &request, true);
        assert_eq!(next.candidate().previous_response_id, None);
        assert_eq!(next.origin_socket_id(), None);
    }

    #[test]
    #[allow(deprecated)]
    fn legacy_recording_without_provenance_publishes_no_reusable_state() {
        let _registry_guard = lock_registry();
        let session_id = "legacy-no-provenance";
        let request = request_with_input(vec![input("one")], None);
        let candidate = continuation_candidate(Some(session_id), &request, true);

        record_continuation(
            Some(session_id),
            candidate.turn_id,
            &request,
            Some("resp_legacy"),
            &[],
        );

        assert!(!has_continuation_for_tests(session_id));
        let next = continuation_candidate(Some(session_id), &request, true);
        assert_eq!(next.previous_response_id, None);
    }

    #[test]
    fn same_owner_stale_turn_cannot_publish_clear_or_run_actions() {
        let _registry_guard = lock_registry();
        let owner = main_owner("session-a");
        let request = request_with_input(vec![input("one")], None);
        start_and_record(&owner, &request, "resp_1");

        let stale = continuation_candidate_for_owner(Some(&owner), &request, true);
        let current = continuation_candidate_for_owner(Some(&owner), &request, true);
        assert_eq!(
            current.candidate().disabled_reason.as_deref(),
            Some("superseded_turn")
        );
        record_continuation_for_owner(&stale, &request, Some("resp_stale"), Some(1), &[]);
        assert!(!has_continuation_for_owner_for_tests(&owner));
        record_continuation_for_owner(&current, &request, Some("resp_current"), Some(1), &[]);
        assert!(has_continuation_for_owner_for_tests(&owner));
        abort_continuation_for_owner(&stale);
        assert!(has_continuation_for_owner_for_tests(&owner));

        let mut ran = false;
        assert_eq!(if_current_turn_for_owner(&stale, || ran = true), None);
        assert!(!ran);
    }

    #[test]
    #[allow(deprecated)]
    fn missing_owner_or_turn_mutations_are_hard_noops() {
        let _registry_guard = lock_registry();
        let owner = main_owner("session-a");
        let request = request_with_input(vec![input("one")], None);
        start_and_record(&owner, &request, "resp_1");

        let missing_owner = ContinuationReservation::new(
            ContinuationCandidate {
                turn_id: Some(1),
                previous_response_id: None,
                input_delta: None,
                input_delta_count: 1,
                disabled_reason: None,
            },
            None,
            None,
        );
        let missing_turn = ContinuationReservation::new(
            ContinuationCandidate {
                turn_id: None,
                previous_response_id: None,
                input_delta: None,
                input_delta_count: 1,
                disabled_reason: None,
            },
            Some(owner.clone()),
            None,
        );
        record_continuation_for_owner(&missing_owner, &request, Some("ignored"), Some(1), &[]);
        record_continuation_for_owner(&missing_turn, &request, Some("ignored"), Some(1), &[]);
        abort_continuation_for_owner(&missing_owner);
        abort_continuation_for_owner(&missing_turn);
        clear_continuation_for_owner(None);
        assert!(has_continuation_for_owner_for_tests(&owner));

        let mut runs = 0;
        assert_eq!(
            if_current_turn_for_owner(&missing_owner, || runs += 1),
            None
        );
        assert_eq!(if_current_turn_for_owner(&missing_turn, || runs += 1), None);
        assert!(!with_current_turn_for_owner(&missing_owner, || runs += 1));
        assert!(!with_current_turn_for_owner(&missing_turn, || runs += 1));
        assert_eq!(if_current_turn(None, Some(1), || runs += 1), None);
        assert!(!with_current_turn(None, Some(1), || runs += 1));
        assert_eq!(runs, 0);
    }

    #[test]
    fn append_only_and_prompt_guards_stay_owner_scoped() {
        let _registry_guard = lock_registry();
        let owner = main_owner("session-a");
        let request = request_with_input(vec![input("one")], None);
        start_and_record(&owner, &request, "resp_1");

        let appended = request_with_input(vec![input("one"), input("two")], None);
        let reservation = continuation_candidate_for_owner(Some(&owner), &appended, true);
        assert_eq!(
            reservation.candidate().previous_response_id.as_deref(),
            Some("resp_1")
        );
        assert_eq!(reservation.candidate().input_delta_count, 1);

        let full_context = reservation.full_context_retry();
        assert_eq!(full_context.owner(), Some(&owner));
        assert_eq!(full_context.turn_id(), reservation.turn_id());
        assert_eq!(full_context.candidate().previous_response_id, None);
        assert!(full_context.candidate().input_delta.is_none());
        assert_eq!(full_context.origin_socket_id(), None);

        record_continuation_for_owner(&reservation, &appended, Some("resp_2"), Some(1), &[]);
        let changed = request_with_input(
            vec![input("one"), input("two"), input("three")],
            Some(json!({"service_tier": "flex"})),
        );
        let reservation = continuation_candidate_for_owner(Some(&owner), &changed, true);
        assert_eq!(
            reservation.candidate().disabled_reason.as_deref(),
            Some("prompt_changed")
        );
        assert!(!has_continuation_for_owner_for_tests(&owner));
    }

    fn function_call(call_id: &str, name: &str, arguments: &str) -> ResponsesInputItem {
        ResponsesInputItem::FunctionCall {
            call_id: call_id.to_string(),
            name: name.to_string(),
            arguments: arguments.to_string(),
        }
    }

    fn function_call_output(call_id: &str, output: &str) -> ResponsesInputItem {
        ResponsesInputItem::FunctionCallOutput {
            call_id: call_id.to_string(),
            output: ResponsesFunctionCallOutput::Text(output.to_string()),
        }
    }

    fn record_with_output_items(
        owner: &ConversationIdentity,
        request: &ResponsesRequest,
        response_id: &str,
        output_items: &[ResponsesInputItem],
    ) {
        let reservation = continuation_candidate_for_owner(Some(owner), request, true);
        record_continuation_for_owner(
            &reservation,
            request,
            Some(response_id),
            Some(1),
            output_items,
        );
    }

    #[test]
    fn function_call_arguments_with_reordered_keys_keep_continuation() {
        let _registry_guard = lock_registry();
        let owner = main_owner("session-a");
        let request = request_with_input(vec![input("one")], None);
        let recorded = function_call(
            "call_1",
            "Edit",
            "{\"file_path\":\"/tmp/x\",\"old_string\":\"a\",\"new_string\":\"b\"}",
        );
        record_with_output_items(&owner, &request, "resp_1", &[recorded]);

        let next = request_with_input(
            vec![
                input("one"),
                function_call(
                    "call_1",
                    "Edit",
                    "{\"file_path\":\"/tmp/x\",\"new_string\":\"b\",\"old_string\":\"a\"}",
                ),
                function_call_output("call_1", "done"),
            ],
            None,
        );
        let reservation = continuation_candidate_for_owner(Some(&owner), &next, true);
        assert_eq!(reservation.candidate().disabled_reason, None);
        assert_eq!(
            reservation.candidate().previous_response_id.as_deref(),
            Some("resp_1")
        );
        assert_eq!(reservation.candidate().input_delta_count, 1);
        let delta = reservation.candidate().input_delta.clone().unwrap();
        assert_eq!(delta.len(), 1);
        assert!(matches!(
            delta[0],
            ResponsesInputItem::FunctionCallOutput { .. }
        ));
    }

    #[test]
    fn function_call_arguments_with_different_values_are_not_append_only() {
        let _registry_guard = lock_registry();
        let owner = main_owner("session-a");
        let request = request_with_input(vec![input("one")], None);
        let recorded = function_call(
            "call_1",
            "Edit",
            "{\"file_path\":\"/tmp/x\",\"old_string\":\"a\",\"new_string\":\"b\"}",
        );
        record_with_output_items(&owner, &request, "resp_1", &[recorded]);

        let next = request_with_input(
            vec![
                input("one"),
                function_call(
                    "call_1",
                    "Edit",
                    "{\"file_path\":\"/tmp/x\",\"new_string\":\"c\",\"old_string\":\"a\"}",
                ),
                function_call_output("call_1", "done"),
            ],
            None,
        );
        let reservation = continuation_candidate_for_owner(Some(&owner), &next, true);
        assert_eq!(
            reservation.candidate().disabled_reason.as_deref(),
            Some("not_append_only")
        );
        assert_eq!(reservation.candidate().previous_response_id, None);
        assert_eq!(
            reservation.mismatch(),
            Some(&ContinuationMismatch {
                mismatch_kind: "item_fingerprint_mismatch",
                expected_prefix_count: 2,
                actual_input_count: 3,
                first_mismatch_index: Some(1),
                expected_item_type: Some("function_call"),
                actual_item_type: Some("function_call"),
                diagnostic_coverage: "full",
            })
        );
    }

    #[test]
    fn unparseable_function_call_arguments_require_exact_text() {
        let _registry_guard = lock_registry();
        let owner = main_owner("session-a");
        let request = request_with_input(vec![input("one")], None);
        record_with_output_items(
            &owner,
            &request,
            "resp_1",
            &[function_call("call_1", "Edit", "{not json")],
        );

        let identical = request_with_input(
            vec![
                input("one"),
                function_call("call_1", "Edit", "{not json"),
                function_call_output("call_1", "done"),
            ],
            None,
        );
        let reservation = continuation_candidate_for_owner(Some(&owner), &identical, true);
        assert_eq!(reservation.candidate().disabled_reason, None);
        assert_eq!(
            reservation.candidate().previous_response_id.as_deref(),
            Some("resp_1")
        );
        assert_eq!(reservation.candidate().input_delta_count, 1);

        record_with_output_items(
            &owner,
            &request,
            "resp_2",
            &[function_call("call_1", "Edit", "{not json")],
        );
        let spaced = request_with_input(
            vec![
                input("one"),
                function_call("call_1", "Edit", "{not json "),
                function_call_output("call_1", "done"),
            ],
            None,
        );
        let reservation = continuation_candidate_for_owner(Some(&owner), &spaced, true);
        assert_eq!(
            reservation.candidate().disabled_reason.as_deref(),
            Some("not_append_only")
        );
        assert_eq!(reservation.candidate().previous_response_id, None);
    }

    #[test]
    fn shorter_input_reports_first_missing_item_without_content() {
        let _registry_guard = lock_registry();
        let owner = main_owner("session-shorter");
        let request = request_with_input(vec![input("one")], None);
        record_with_output_items(
            &owner,
            &request,
            "resp_1",
            &[function_call("call_1", "Read", "{}")],
        );

        let reservation = continuation_candidate_for_owner(Some(&owner), &request, true);
        assert_eq!(
            reservation.candidate().disabled_reason.as_deref(),
            Some("not_append_only")
        );
        assert_eq!(
            reservation.mismatch(),
            Some(&ContinuationMismatch {
                mismatch_kind: "input_shorter_than_transcript",
                expected_prefix_count: 2,
                actual_input_count: 1,
                first_mismatch_index: Some(1),
                expected_item_type: Some("function_call"),
                actual_item_type: None,
                diagnostic_coverage: "full",
            })
        );
    }

    #[test]
    fn oversized_diagnostic_transcript_keeps_aggregate_continuation_guard() {
        let _registry_guard = lock_registry();
        let owner = main_owner("session-diagnostic-limit");
        let items = (0..=MAX_DIAGNOSTIC_ITEMS_PER_STATE)
            .map(|index| input(&format!("item-{index}")))
            .collect::<Vec<_>>();
        let request = request_with_input(items, None);
        start_and_record(&owner, &request, "resp_1");

        let mut changed = request.clone();
        changed.input[0] = input("changed");
        let reservation = continuation_candidate_for_owner(Some(&owner), &changed, true);
        assert_eq!(
            reservation.candidate().disabled_reason.as_deref(),
            Some("not_append_only")
        );
        assert_eq!(
            reservation.mismatch(),
            Some(&ContinuationMismatch {
                mismatch_kind: "aggregate_fingerprint_mismatch",
                expected_prefix_count: MAX_DIAGNOSTIC_ITEMS_PER_STATE + 1,
                actual_input_count: MAX_DIAGNOSTIC_ITEMS_PER_STATE + 1,
                first_mismatch_index: None,
                expected_item_type: None,
                actual_item_type: None,
                diagnostic_coverage: "item_limit_exceeded",
            })
        );
    }

    #[test]
    fn diagnostic_state_budget_never_evicts_continuation_state() {
        let _registry_guard = lock_registry();
        let request = request_with_input(vec![input("one")], None);
        for index in 0..=MAX_DIAGNOSTIC_STATES {
            start_and_record(
                &main_owner(&format!("session-{index}")),
                &request,
                &format!("resp-{index}"),
            );
        }

        let guard = REGISTRY.lock().unwrap();
        let registry = guard.as_ref().unwrap();
        assert_eq!(registry.owners.len(), MAX_DIAGNOSTIC_STATES + 1);
        assert!(
            registry
                .owners
                .values()
                .all(|state| state.continuation.is_some())
        );
        let full_count = registry
            .owners
            .values()
            .filter(|state| {
                state
                    .continuation
                    .as_ref()
                    .is_some_and(|continuation| continuation.transcript_diagnostics.is_full())
            })
            .count();
        let evicted_count = registry
            .owners
            .values()
            .filter(|state| {
                state.continuation.as_ref().is_some_and(|continuation| {
                    matches!(
                        continuation.transcript_diagnostics,
                        TranscriptDiagnostics::Evicted
                    )
                })
            })
            .count();
        let evicted_owner = registry
            .owners
            .iter()
            .find(|(_, state)| {
                state.continuation.as_ref().is_some_and(|continuation| {
                    matches!(
                        continuation.transcript_diagnostics,
                        TranscriptDiagnostics::Evicted
                    )
                })
            })
            .map(|(owner, _)| owner.clone())
            .unwrap();
        assert_eq!(full_count, MAX_DIAGNOSTIC_STATES);
        assert_eq!(evicted_count, 1);
        drop(guard);

        let changed = request_with_input(vec![input("changed")], None);
        let reservation = continuation_candidate_for_owner(Some(&evicted_owner), &changed, true);
        assert_eq!(
            reservation.mismatch(),
            Some(&ContinuationMismatch {
                mismatch_kind: "aggregate_fingerprint_mismatch",
                expected_prefix_count: 1,
                actual_input_count: 1,
                first_mismatch_index: None,
                expected_item_type: None,
                actual_item_type: None,
                diagnostic_coverage: "evicted",
            })
        );
    }

    #[test]
    fn input_item_fingerprints_compare_arguments_as_json() {
        assert_eq!(
            input_item_fingerprint(&function_call("call_1", "Edit", "{\"a\": 1}")),
            input_item_fingerprint(&function_call("call_1", "Edit", "{\"a\":1}")),
        );
        assert_ne!(
            input_item_fingerprint(&function_call("call_1", "Edit", "{\"a\":1}")),
            input_item_fingerprint(&function_call("call_1", "Edit", "{not json")),
        );
        assert_ne!(
            input_item_fingerprint(&function_call("call_1", "Edit", "{\"a\":1}")),
            input_item_fingerprint(&function_call("call_2", "Edit", "{\"a\":1}")),
        );
        assert_ne!(
            input_item_fingerprint(&function_call("call_1", "Edit", "{\"a\":1}")),
            input_item_fingerprint(&function_call("call_1", "Write", "{\"a\":1}")),
        );
        assert_eq!(
            input_item_fingerprint(&input("one")),
            input_item_fingerprint(&input("one")),
        );
        assert_ne!(
            input_item_fingerprint(&input("one")),
            input_item_fingerprint(&input("two")),
        );
        assert_ne!(
            input_item_fingerprint(&input("one")),
            input_item_fingerprint(&function_call("call_1", "Edit", "{\"a\":1}")),
        );
    }

    #[test]
    fn unchanged_input_uses_empty_continuation_delta() {
        let _registry_guard = lock_registry();
        let owner = main_owner("session-empty-delta");
        let request = request_with_input(vec![input("one")], None);
        start_and_record(&owner, &request, "resp_1");

        let reservation = continuation_candidate_for_owner(Some(&owner), &request, true);
        assert_eq!(reservation.candidate().disabled_reason, None);
        assert_eq!(
            reservation.candidate().previous_response_id.as_deref(),
            Some("resp_1")
        );
        assert_eq!(reservation.candidate().input_delta_count, 0);
        assert!(
            reservation
                .candidate()
                .input_delta
                .as_ref()
                .is_some_and(Vec::is_empty)
        );
    }

    #[test]
    fn multi_megabyte_transcript_keeps_continuation_state() {
        let _registry_guard = lock_registry();
        let owner = main_owner("session-large-transcript");
        let request = request_with_input(vec![input(&"x".repeat(3_000_000))], None);
        start_and_record(&owner, &request, "resp_large");
        assert!(has_continuation_for_owner_for_tests(&owner));

        let mut next_input = request.input.clone();
        next_input.push(input("delta"));
        let next = request_with_input(next_input, None);
        let reservation = continuation_candidate_for_owner(Some(&owner), &next, true);

        assert_eq!(reservation.candidate().disabled_reason, None);
        assert_eq!(
            reservation.candidate().previous_response_id.as_deref(),
            Some("resp_large")
        );
        assert_eq!(reservation.candidate().input_delta_count, 1);
        let delta = reservation.candidate().input_delta.as_ref().unwrap();
        assert_eq!(delta.len(), 1);
        assert!(matches!(
            &delta[0],
            ResponsesInputItem::Message { role, content }
                if role == "user"
                    && matches!(
                        content.as_slice(),
                        [super::super::translate::request::ResponsesContentPart::InputText { text }]
                            if text == "delta"
                    )
        ));
    }
}
