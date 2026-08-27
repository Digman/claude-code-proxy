use std::time::{Duration, SystemTime};

use futures_util::StreamExt;
use reqwest::{StatusCode, redirect::Policy};
use serde::Deserialize;
use time::{OffsetDateTime, format_description::well_known::Rfc3339};
use url::Url;

use crate::{
    config,
    monitor::{MonitorHandle, ProviderResetCredits},
};

use super::{
    auth::{
        constants::{CODEX_API_ENDPOINT, ORIGINATOR},
        manager::CodexAuthManager,
        token_store::{DefaultCodexAuthStore, StoredAuth, file_store},
    },
    client::ProxyEnvironment,
};

const CODEX_PROVIDER: &str = "codex";
const REFRESH_INTERVAL: Duration = Duration::from_secs(10 * 60);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_RESPONSE_BYTES: usize = 64 * 1024;
const DEFAULT_USER_AGENT: &str = concat!("claude-code-proxy/", env!("CARGO_PKG_VERSION"));

/// Refreshes account reset-credit metadata outside the model request path.
///
/// The caller must run this future as an independent task. Authentication and upstream failures
/// leave the latest successful monitor value unchanged and never propagate to the proxy server.
pub async fn refresh_codex_reset_credits(monitor: MonitorHandle) {
    let Some(client) = ResetCreditsClient::from_environment() else {
        return;
    };

    loop {
        if let Some(summary) = client.fetch().await {
            monitor.provider_reset_credits_updated(CODEX_PROVIDER, summary);
        }
        tokio::time::sleep(REFRESH_INTERVAL).await;
    }
}

struct ResetCreditsClient {
    client: reqwest::Client,
    auth_manager: CodexAuthManager<DefaultCodexAuthStore>,
    url: Url,
}

impl ResetCreditsClient {
    fn from_environment() -> Option<Self> {
        let url = reset_credits_url(&config::codex_base_url(CODEX_API_ENDPOINT))?;
        let client = ProxyEnvironment::try_from_env()
            .ok()?
            .apply(
                reqwest::Client::builder()
                    .connect_timeout(REQUEST_TIMEOUT)
                    .timeout(REQUEST_TIMEOUT)
                    .redirect(Policy::none()),
            )
            .build()
            .ok()?;
        Some(Self {
            client,
            auth_manager: CodexAuthManager::new(file_store()),
            url,
        })
    }

    async fn fetch(&self) -> Option<ProviderResetCredits> {
        let mut auth = self.auth_manager.get_auth().await.ok()?;
        let mut refresh_attempted = false;

        loop {
            let response = self.send(&auth).await?;
            if response.status() == StatusCode::UNAUTHORIZED && !refresh_attempted {
                refresh_attempted = true;
                drop(response);
                auth = self.auth_manager.force_refresh(&auth.access).await.ok()?;
                continue;
            }
            if !response.status().is_success() {
                return None;
            }
            return parse_reset_credits(&read_bounded_body(response).await?);
        }
    }

    async fn send(&self, auth: &StoredAuth) -> Option<reqwest::Response> {
        let mut request = self
            .client
            .get(self.url.clone())
            .header(reqwest::header::ACCEPT, "application/json")
            .header("originator", config::codex_originator(ORIGINATOR))
            .bearer_auth(&auth.access);
        if let Some(account_id) = auth.account_id.as_deref() {
            request = request.header("ChatGPT-Account-Id", account_id);
        }
        let user_agent = config::codex_user_agent(DEFAULT_USER_AGENT);
        if !user_agent.is_empty() {
            request = request.header(reqwest::header::USER_AGENT, user_agent);
        }
        request.send().await.ok()
    }

    #[cfg(test)]
    fn for_test(base_url: &str) -> Self {
        let auth_manager = CodexAuthManager::new(file_store());
        auth_manager.set_test_auth(StoredAuth {
            access: "test-access".to_string(),
            refresh: "test-refresh".to_string(),
            expires: u64::MAX,
            account_id: Some("acct-test".to_string()),
        });
        Self {
            client: reqwest::Client::builder()
                .no_proxy()
                .timeout(REQUEST_TIMEOUT)
                .redirect(Policy::none())
                .build()
                .unwrap(),
            auth_manager,
            url: reset_credits_url(base_url).unwrap(),
        }
    }
}

fn reset_credits_url(base_url: &str) -> Option<Url> {
    let mut url = Url::parse(base_url).ok()?;
    if !matches!(url.scheme(), "http" | "https")
        || url.host_str().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return None;
    }

    let path = url.path().trim_end_matches('/');
    let prefix = path.strip_suffix("/codex/responses")?;
    url.set_path(&format!("{prefix}/wham/rate-limit-reset-credits"));
    url.set_query(None);
    url.set_fragment(None);
    Some(url)
}

async fn read_bounded_body(response: reqwest::Response) -> Option<Vec<u8>> {
    if response
        .content_length()
        .is_some_and(|length| length > MAX_RESPONSE_BYTES as u64)
    {
        return None;
    }

    let mut body = Vec::new();
    let mut stream = response.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.ok()?;
        if body.len().saturating_add(chunk.len()) > MAX_RESPONSE_BYTES {
            return None;
        }
        body.extend_from_slice(&chunk);
    }
    Some(body)
}

#[derive(Deserialize)]
struct ResetCreditsResponse {
    available_count: i64,
    credits: Option<Vec<ResetCredit>>,
}

#[derive(Deserialize)]
struct ResetCredit {
    status: String,
    expires_at: Option<String>,
}

fn parse_reset_credits(body: &[u8]) -> Option<ProviderResetCredits> {
    let payload = serde_json::from_slice::<ResetCreditsResponse>(body).ok()?;
    let available_count = payload.available_count.max(0) as u64;
    let earliest_expires_at = (available_count > 0)
        .then(|| {
            payload
                .credits
                .unwrap_or_default()
                .into_iter()
                .filter(|credit| credit.status == "available")
                .filter_map(|credit| credit.expires_at)
                .filter_map(|expires_at| parse_expiry(&expires_at))
                .min()
        })
        .flatten();
    Some(ProviderResetCredits {
        available_count,
        earliest_expires_at,
    })
}

fn parse_expiry(value: &str) -> Option<SystemTime> {
    let timestamp = OffsetDateTime::parse(value, &Rfc3339).ok()?;
    let seconds = timestamp.unix_timestamp();
    if seconds >= 0 {
        SystemTime::UNIX_EPOCH.checked_add(Duration::from_secs(seconds as u64))
    } else {
        SystemTime::UNIX_EPOCH.checked_sub(Duration::from_secs(seconds.unsigned_abs()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::codex::auth::test_http::{json_response, spawn_mock_server};

    #[test]
    fn reset_credit_url_uses_the_configured_codex_origin_and_backend_prefix() {
        assert_eq!(
            reset_credits_url(
                "https://proxy.example:8443/backend-api/codex/responses?mode=live#fragment"
            )
            .unwrap()
            .as_str(),
            "https://proxy.example:8443/backend-api/wham/rate-limit-reset-credits"
        );
        assert!(reset_credits_url("https://proxy.example/v1/responses").is_none());
        assert!(
            reset_credits_url("https://user:secret@proxy.example/backend-api/codex/responses")
                .is_none()
        );
    }

    #[test]
    fn reset_credit_parser_uses_available_count_and_earliest_available_expiry() {
        let summary = parse_reset_credits(
            br#"{
                "available_count": 3,
                "total_earned_count": 7,
                "credits": [
                    {"status": "redeemed", "expires_at": "2026-09-01T00:00:00Z"},
                    {"status": "available", "expires_at": "2026-09-21T00:00:00Z"},
                    {"status": "available", "expires_at": "2026-09-14T00:00:00Z"},
                    {"status": "available", "expires_at": null}
                ]
            }"#,
        )
        .unwrap();

        assert_eq!(summary.available_count, 3);
        assert_eq!(
            summary.earliest_expires_at,
            parse_expiry("2026-09-14T00:00:00Z")
        );
    }

    #[test]
    fn reset_credit_parser_preserves_count_when_expiry_is_unavailable() {
        for body in [
            br#"{"available_count":2,"credits":null}"#.as_slice(),
            br#"{"available_count":2,"credits":[{"status":"available","expires_at":"invalid"}]}"#
                .as_slice(),
        ] {
            let summary = parse_reset_credits(body).unwrap();
            assert_eq!(summary.available_count, 2);
            assert_eq!(summary.earliest_expires_at, None);
        }

        let summary = parse_reset_credits(br#"{"available_count":-3,"credits":[]}"#).unwrap();
        assert_eq!(summary.available_count, 0);
        assert_eq!(summary.earliest_expires_at, None);
    }

    #[tokio::test]
    async fn reset_credit_client_uses_one_authenticated_detail_request() {
        let server = spawn_mock_server("reset-credit server did not start", |request| {
            let request = request.to_ascii_lowercase();
            assert!(request.starts_with("get /backend-api/wham/rate-limit-reset-credits http/1.1"));
            assert!(request.contains("authorization: bearer test-access"));
            assert!(request.contains("chatgpt-account-id: acct-test"));
            assert!(request.contains("originator: claude-code-proxy"));
            json_response(
                200,
                r#"{"available_count":1,"credits":[{"status":"available","expires_at":"2026-09-21T00:00:00Z"}]}"#,
            )
        });
        let base_url = format!("{}/backend-api/codex/responses", server.url);
        let summary = ResetCreditsClient::for_test(&base_url)
            .fetch()
            .await
            .unwrap();

        assert_eq!(summary.available_count, 1);
        assert_eq!(
            summary.earliest_expires_at,
            parse_expiry("2026-09-21T00:00:00Z")
        );
    }

    #[tokio::test]
    async fn reset_credit_client_rejects_oversized_responses() {
        let body = "x".repeat(MAX_RESPONSE_BYTES + 1);
        let server = spawn_mock_server("oversized reset-credit server did not start", move |_| {
            json_response(200, &body)
        });
        let base_url = format!("{}/backend-api/codex/responses", server.url);

        assert!(
            ResetCreditsClient::for_test(&base_url)
                .fetch()
                .await
                .is_none()
        );
    }
}
