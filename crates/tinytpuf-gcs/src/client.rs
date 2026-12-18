//! HTTP/1.1-only GCS client implementing `tinytpuf_core::ObjectStore`.
//!
//! Speaks HTTP/1.1 exclusively over pooled keep-alive TCP/TLS connections to
//! avoid `h2` multi-core lock contention under high-concurrency ranged GETs.

use std::time::Duration;

use bytes::Bytes;
use reqwest::StatusCode;
use reqwest::header::{AUTHORIZATION, CONTENT_LENGTH, CONTENT_RANGE, HeaderMap, RANGE};
use tinytpuf_core::{ByteRange, Generation, ObjectError, ObjectKey, ObjectMeta, ObjectStore};

use crate::auth::TokenProvider;

const HEADER_GOOG_GENERATION: &str = "x-goog-generation";
const HEADER_GOOG_IF_GENERATION_MATCH: &str = "x-goog-if-generation-match";

/// Configuration for `GcsObjectStore`.
#[derive(Debug, Clone)]
pub struct GcsConfig {
    /// Target GCS bucket name (e.g., `mintpuf-e2e-test`).
    pub bucket: String,
    /// Base XML API endpoint (defaults to `https://storage.googleapis.com`).
    pub endpoint: String,
    /// Maximum idle HTTP/1.1 keep-alive connections pooled per host.
    pub pool_max_idle_per_host: usize,
    /// Idle connection timeout.
    pub pool_idle_timeout: Duration,
    /// TCP connect timeout.
    pub connect_timeout: Duration,
    /// Whole-request timeout.
    pub request_timeout: Duration,
}

impl GcsConfig {
    /// Construct production defaults for `bucket`.
    pub fn for_bucket(bucket: impl Into<String>) -> Self {
        Self {
            bucket: bucket.into(),
            endpoint: "https://storage.googleapis.com".to_owned(),
            pool_max_idle_per_host: 128,
            pool_idle_timeout: Duration::from_secs(90),
            connect_timeout: Duration::from_secs(5),
            request_timeout: Duration::from_secs(30),
        }
    }
}

/// Production GCS `ObjectStore` client speaking HTTP/1.1 exclusively.
#[derive(Debug, Clone)]
pub struct GcsObjectStore {
    http: reqwest::Client,
    config: GcsConfig,
    tokens: TokenProvider,
}

impl GcsObjectStore {
    /// Build an HTTP/1.1-only GCS client for `config`.
    pub fn new(config: GcsConfig) -> Result<Self, ObjectError> {
        let http = reqwest::Client::builder()
            .http1_only()
            .tcp_nodelay(true)
            .pool_max_idle_per_host(config.pool_max_idle_per_host)
            .pool_idle_timeout(config.pool_idle_timeout)
            .connect_timeout(config.connect_timeout)
            .timeout(config.request_timeout)
            .build()
            .map_err(|err| {
                ObjectError::Auth(format!("failed to build GCS HTTP/1.1 client: {err}"))
            })?;
        let tokens = TokenProvider::new()?;
        Ok(Self {
            http,
            config,
            tokens,
        })
    }

    /// Target bucket name.
    pub fn bucket(&self) -> &str {
        &self.config.bucket
    }

    /// Delete an object (used by test/probe cleanup; not exposed on `ObjectStore`).
    pub async fn delete_object(&self, key: &ObjectKey) -> Result<(), ObjectError> {
        let url = self.object_url(key);
        let token = self.tokens.bearer_token(false).await?;
        let resp = self
            .http
            .delete(&url)
            .header(AUTHORIZATION, format!("Bearer {token}"))
            .send()
            .await
            .map_err(|err| ObjectError::Transport {
                key: key.to_string(),
                detail: err.to_string(),
            })?;
        match resp.status() {
            StatusCode::NO_CONTENT | StatusCode::OK | StatusCode::NOT_FOUND => Ok(()),
            status => Err(map_status_error(status, key)),
        }
    }

    fn object_url(&self, key: &ObjectKey) -> String {
        let base = self.config.endpoint.trim_end_matches('/');
        format!("{base}/{}/{}", self.config.bucket, key.as_str())
    }

    async fn put_conditional(
        &self,
        key: &ObjectKey,
        expected: Generation,
        body: Bytes,
    ) -> Result<ObjectMeta, ObjectError> {
        let url = self.object_url(key);
        let body_len = u64::try_from(body.len()).unwrap_or(u64::MAX);
        let mut force_refresh = false;

        for attempt in 0..2 {
            let token = self.tokens.bearer_token(force_refresh).await?;
            let resp = self
                .http
                .put(&url)
                .header(AUTHORIZATION, format!("Bearer {token}"))
                .header(HEADER_GOOG_IF_GENERATION_MATCH, expected.0.to_string())
                .body(body.clone())
                .send()
                .await
                .map_err(|err| ObjectError::Transport {
                    key: key.to_string(),
                    detail: err.to_string(),
                })?;

            let status = resp.status();
            if status == StatusCode::UNAUTHORIZED && attempt == 0 {
                force_refresh = true;
                continue;
            }
            if status.is_success() {
                let generation = parse_generation(resp.headers(), key)?;
                return Ok(ObjectMeta {
                    generation,
                    size_bytes: body_len,
                });
            }
            return Err(map_status_error(status, key));
        }

        Err(ObjectError::Auth(format!("unauthorized on PUT {key}")))
    }
}

impl ObjectStore for GcsObjectStore {
    async fn get_range(
        &self,
        key: &ObjectKey,
        range: Option<ByteRange>,
    ) -> Result<(Bytes, ObjectMeta), ObjectError> {
        let url = self.object_url(key);
        let mut force_refresh = false;

        for attempt in 0..2 {
            let token = self.tokens.bearer_token(force_refresh).await?;
            let mut req = self
                .http
                .get(&url)
                .header(AUTHORIZATION, format!("Bearer {token}"));
            if let Some(byte_range) = range {
                req = req.header(RANGE, byte_range.to_http_header_value());
            }

            let resp = req.send().await.map_err(|err| ObjectError::Transport {
                key: key.to_string(),
                detail: err.to_string(),
            })?;

            let status = resp.status();
            if status == StatusCode::UNAUTHORIZED && attempt == 0 {
                force_refresh = true;
                continue;
            }
            if status == StatusCode::OK || status == StatusCode::PARTIAL_CONTENT {
                let headers = resp.headers().clone();
                let generation = parse_generation(&headers, key)?;
                let body = resp.bytes().await.map_err(|err| ObjectError::Transport {
                    key: key.to_string(),
                    detail: err.to_string(),
                })?;
                let size_bytes = parse_total_size(&headers)
                    .unwrap_or_else(|| u64::try_from(body.len()).unwrap_or(u64::MAX));
                return Ok((
                    body,
                    ObjectMeta {
                        generation,
                        size_bytes,
                    },
                ));
            }
            return Err(map_status_error(status, key));
        }

        Err(ObjectError::Auth(format!("unauthorized on GET {key}")))
    }

    async fn put_if_absent(&self, key: &ObjectKey, body: Bytes) -> Result<ObjectMeta, ObjectError> {
        self.put_conditional(key, Generation::ABSENT, body).await
    }

    async fn put_if_generation(
        &self,
        key: &ObjectKey,
        expected: Generation,
        body: Bytes,
    ) -> Result<ObjectMeta, ObjectError> {
        self.put_conditional(key, expected, body).await
    }

    async fn head(&self, key: &ObjectKey) -> Result<ObjectMeta, ObjectError> {
        let url = self.object_url(key);
        let mut force_refresh = false;

        for attempt in 0..2 {
            let token = self.tokens.bearer_token(force_refresh).await?;
            let resp = self
                .http
                .head(&url)
                .header(AUTHORIZATION, format!("Bearer {token}"))
                .send()
                .await
                .map_err(|err| ObjectError::Transport {
                    key: key.to_string(),
                    detail: err.to_string(),
                })?;

            let status = resp.status();
            if status == StatusCode::UNAUTHORIZED && attempt == 0 {
                force_refresh = true;
                continue;
            }
            if status.is_success() {
                let generation = parse_generation(resp.headers(), key)?;
                let size_bytes = parse_content_length(resp.headers()).unwrap_or(0);
                return Ok(ObjectMeta {
                    generation,
                    size_bytes,
                });
            }
            return Err(map_status_error(status, key));
        }

        Err(ObjectError::Auth(format!("unauthorized on HEAD {key}")))
    }
}

fn parse_generation(headers: &HeaderMap, key: &ObjectKey) -> Result<Generation, ObjectError> {
    let raw = headers
        .get(HEADER_GOOG_GENERATION)
        .and_then(|val| val.to_str().ok())
        .ok_or_else(|| ObjectError::Transport {
            key: key.to_string(),
            detail: "missing x-goog-generation response header".to_owned(),
        })?;
    let parsed = raw.parse::<u64>().map_err(|err| ObjectError::Transport {
        key: key.to_string(),
        detail: format!("invalid x-goog-generation header '{raw}': {err}"),
    })?;
    Ok(Generation(parsed))
}

fn parse_content_length(headers: &HeaderMap) -> Option<u64> {
    headers
        .get(CONTENT_LENGTH)
        .and_then(|val| val.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
}

fn parse_total_size(headers: &HeaderMap) -> Option<u64> {
    if let Some(range_val) = headers.get(CONTENT_RANGE).and_then(|val| val.to_str().ok())
        && let Some((_, total)) = range_val.rsplit_once('/')
        && let Ok(parsed) = total.parse::<u64>()
    {
        return Some(parsed);
    }
    parse_content_length(headers)
}

fn map_status_error(status: StatusCode, key: &ObjectKey) -> ObjectError {
    match status {
        StatusCode::NOT_FOUND => ObjectError::NotFound(key.to_string()),
        StatusCode::PRECONDITION_FAILED => ObjectError::PreconditionFailed(key.to_string()),
        StatusCode::TOO_MANY_REQUESTS => ObjectError::RateLimited(key.to_string()),
        StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => {
            ObjectError::Auth(format!("HTTP {status} on {key}"))
        }
        StatusCode::RANGE_NOT_SATISFIABLE => ObjectError::InvalidRange {
            start_inclusive: 0,
            end_exclusive: 0,
        },
        s if s.is_server_error() => ObjectError::Transient {
            key: key.to_string(),
            detail: format!("HTTP {s}"),
        },
        other => ObjectError::Transport {
            key: key.to_string(),
            detail: format!("unexpected HTTP status {other}"),
        },
    }
}
