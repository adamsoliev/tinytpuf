//! Core domain identifiers shared across namespaces, WAL, and indexes.

use std::fmt;

use serde::{Deserialize, Serialize};

/// Validated namespace name (alphanumeric, `-`, `_`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct NamespaceId(String);

impl NamespaceId {
    /// Construct a validated namespace identifier.
    pub fn new(raw: impl Into<String>) -> Result<Self, String> {
        let name = raw.into();
        if name.is_empty()
            || name.len() > 128
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            return Err(format!("invalid namespace id: {name}"));
        }
        Ok(Self(name))
    }

    /// Borrow the namespace name.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for NamespaceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// External document identifier (`u64` or 128-bit UUID).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DocId {
    /// 64-bit unsigned integer document ID.
    U64(u64),
    /// 128-bit UUID stored in big-endian byte order.
    Uuid([u8; 16]),
}

/// Monotonically increasing WAL sequence number assigned on `head.bin` CAS commit.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub struct WalSeq(pub u64);

impl WalSeq {
    /// Return the next sequence number.
    pub const fn next(self) -> Self {
        Self(self.0 + 1)
    }
}
