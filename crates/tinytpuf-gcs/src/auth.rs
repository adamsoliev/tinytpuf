//! OAuth2 bearer token acquisition for GCS (env override, GCE metadata server, or local gcloud).

use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::Deserialize;
use tinytpuf_core::ObjectError;
use tokio::sync::Mutex;

const METADATA_TOKEN_URL: &str =
    "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token";

#[derive(Debug, Clone)]
struct CachedToken {
    bearer: String,
    expires_at: Instant,
}

/// Thread-safe OAuth2 token provider with automatic refresh before expiration.
#[derive(Debug, Clone)]
pub struct TokenProvider {
    http: reqwest::Client,
    cache: Arc<Mutex<Option<CachedToken>>>,
}

#[derive(Deserialize)]
struct MetadataTokenResponse {
    access_token: String,
    expires_in: u64,
}

impl TokenProvider {
    /// Construct a token provider backed by an HTTP/1.1-only client for metadata requests.
    pub fn new() -> Result<Self, ObjectError> {
        let http = reqwest::Client::builder()
            .http1_only()
            .connect_timeout(Duration::from_secs(2))
            .timeout(Duration::from_secs(5))
            .build()
            .map_err(|err| ObjectError::Auth(format!("failed to build auth client: {err}")))?;
        Ok(Self {
            http,
            cache: Arc::new(Mutex::new(None)),
        })
    }

    /// Fetch a valid OAuth2 bearer token, refreshing if absent or within 60 s of expiry.
    #[allow(clippy::disallowed_methods)] // Production I/O boundary: tracks token TTL against wall clock.
    pub async fn bearer_token(&self, force_refresh: bool) -> Result<String, ObjectError> {
        if let Ok(token) = std::env::var("TINYTPUF_GCS_TOKEN")
            && !token.trim().is_empty()
        {
            return Ok(token.trim().to_owned());
        }

        let mut guard = self.cache.lock().await;
        let now = Instant::now();
        if !force_refresh
            && let Some(cached) = guard.as_ref()
            && cached.expires_at > now + Duration::from_secs(60)
        {
            return Ok(cached.bearer.clone());
        }

        let fresh = match self.fetch_from_gce_metadata().await {
            Ok(token) => token,
            Err(metadata_err) => self.fetch_from_gcloud_cli().await.map_err(|cli_err| {
                ObjectError::Auth(format!(
                    "failed to acquire GCS token (metadata: {metadata_err}; gcloud: {cli_err})"
                ))
            })?,
        };

        let bearer = fresh.bearer.clone();
        *guard = Some(fresh);
        Ok(bearer)
    }

    #[allow(clippy::disallowed_methods)] // Production I/O boundary: computes token expiry instant.
    async fn fetch_from_gce_metadata(&self) -> Result<CachedToken, String> {
        let resp = self
            .http
            .get(METADATA_TOKEN_URL)
            .header("Metadata-Flavor", "Google")
            .send()
            .await
            .map_err(|err| err.to_string())?;
        if !resp.status().is_success() {
            return Err(format!("metadata status {}", resp.status()));
        }
        let body = resp.bytes().await.map_err(|err| err.to_string())?;
        let payload: MetadataTokenResponse =
            serde_json::from_slice(&body).map_err(|err| err.to_string())?;
        Ok(CachedToken {
            bearer: payload.access_token,
            expires_at: Instant::now() + Duration::from_secs(payload.expires_in),
        })
    }

    #[allow(clippy::disallowed_methods)] // Production I/O boundary: computes token expiry instant.
    async fn fetch_from_gcloud_cli(&self) -> Result<CachedToken, String> {
        let output = tokio::process::Command::new("gcloud")
            .args(["auth", "print-access-token"])
            .stdin(std::process::Stdio::null())
            .output()
            .await
            .map_err(|err| err.to_string())?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!(
                "gcloud exited {}: {}",
                output.status,
                stderr.trim()
            ));
        }
        let bearer = String::from_utf8(output.stdout)
            .map_err(|err| err.to_string())?
            .trim()
            .to_owned();
        if bearer.is_empty() {
            return Err("gcloud returned empty access token".to_owned());
        }
        // Conservative 45-minute TTL for gcloud-issued tokens (typically valid 60 minutes).
        Ok(CachedToken {
            bearer,
            expires_at: Instant::now() + Duration::from_secs(45 * 60),
        })
    }
}
