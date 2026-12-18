//! Narrow object-storage trait grounded in GCS conditional-write preconditions.

use std::fmt;
use std::future::Future;

use bytes::Bytes;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Validated object path relative to a bucket root (no leading `/`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ObjectKey(String);

impl ObjectKey {
    /// Construct a new object key, rejecting empty keys or leading slashes.
    pub fn new(raw: impl Into<String>) -> Result<Self, ObjectError> {
        let key = raw.into();
        if key.is_empty() || key.starts_with('/') {
            return Err(ObjectError::InvalidKey(key));
        }
        Ok(Self(key))
    }

    /// Borrow the underlying object key string.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ObjectKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Half-open byte range `[start_inclusive, end_exclusive)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ByteRange {
    /// First byte offset to read (inclusive).
    pub start_inclusive: u64,
    /// End byte offset (exclusive); must satisfy `end_exclusive > start_inclusive`.
    pub end_exclusive: u64,
}

impl ByteRange {
    /// Construct a validated non-empty half-open byte range.
    pub fn new(start_inclusive: u64, end_exclusive: u64) -> Result<Self, ObjectError> {
        if end_exclusive <= start_inclusive {
            return Err(ObjectError::InvalidRange {
                start_inclusive,
                end_exclusive,
            });
        }
        Ok(Self {
            start_inclusive,
            end_exclusive,
        })
    }

    /// Number of bytes spanned by this range.
    pub const fn byte_len(self) -> u64 {
        self.end_exclusive - self.start_inclusive
    }

    /// Format as an HTTP `Range` header value (`bytes=start-end_inclusive`).
    pub fn to_http_header_value(self) -> String {
        format!("bytes={}-{}", self.start_inclusive, self.end_exclusive - 1)
    }
}

/// Object-store generation number used for CAS (`ifGenerationMatch`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Generation(pub u64);

impl Generation {
    /// Sentinel representing absence (`ifGenerationMatch=0`).
    pub const ABSENT: Self = Self(0);
}

impl fmt::Display for Generation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Metadata returned by `head`, `get_range`, and conditional `put` operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObjectMeta {
    /// Server-assigned generation identifying this exact immutable version.
    pub generation: Generation,
    /// Total object length in bytes (for ranged GETs, the full object size if known, else slice length).
    pub size_bytes: u64,
}

/// Typed errors returned by `ObjectStore` implementations.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ObjectError {
    /// Object key was empty or malformed.
    #[error("invalid object key: {0}")]
    InvalidKey(String),

    /// Byte range was empty or out of bounds.
    #[error("invalid byte range [{start_inclusive}, {end_exclusive})")]
    InvalidRange {
        /// Requested start offset.
        start_inclusive: u64,
        /// Requested exclusive end offset.
        end_exclusive: u64,
    },

    /// Object does not exist (`404 Not Found`).
    #[error("object not found: {0}")]
    NotFound(String),

    /// Conditional precondition failed (`412 Precondition Failed`).
    #[error("precondition failed on {0}")]
    PreconditionFailed(String),

    /// Server rate-limited the request (`429 Too Many Requests`).
    #[error("rate limited on {0}")]
    RateLimited(String),

    /// Transient server error (`500`/`502`/`503`/`504`).
    #[error("transient object store error on {key}: {detail}")]
    Transient {
        /// Key being accessed.
        key: String,
        /// Diagnostic detail.
        detail: String,
    },

    /// Transport or response-drop error; server mutation state is UNKNOWN.
    #[error("transport error on {key}: {detail}")]
    Transport {
        /// Key being accessed.
        key: String,
        /// Diagnostic detail.
        detail: String,
    },

    /// Authentication or configuration error (non-retryable).
    #[error("object store auth/config error: {0}")]
    Auth(String),
}

impl ObjectError {
    /// Returns true when the error is transient and safe to retry (with idempotency check for writes).
    pub const fn is_retryable(&self) -> bool {
        matches!(
            self,
            Self::RateLimited(_) | Self::Transient { .. } | Self::Transport { .. }
        )
    }
}

/// Minimal object-storage interface supporting GCS preconditions and ranged reads.
pub trait ObjectStore: Send + Sync {
    /// Read full object (`range == None`) or a byte range (`range == Some(...)`).
    fn get_range(
        &self,
        key: &ObjectKey,
        range: Option<ByteRange>,
    ) -> impl Future<Output = Result<(Bytes, ObjectMeta), ObjectError>> + Send;

    /// Create an immutable object only if it does not exist (`ifGenerationMatch=0`).
    fn put_if_absent(
        &self,
        key: &ObjectKey,
        body: Bytes,
    ) -> impl Future<Output = Result<ObjectMeta, ObjectError>> + Send;

    /// Atomically replace an object only if its current generation matches `expected`.
    fn put_if_generation(
        &self,
        key: &ObjectKey,
        expected: Generation,
        body: Bytes,
    ) -> impl Future<Output = Result<ObjectMeta, ObjectError>> + Send;

    /// Fetch object metadata (`generation` and `size_bytes`) without downloading its body.
    fn head(&self, key: &ObjectKey)
    -> impl Future<Output = Result<ObjectMeta, ObjectError>> + Send;
}
