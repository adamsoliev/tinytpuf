//! Unit tests for `tinytpuf-core` value types and invariants.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::time::Duration;

use tinytpuf_core::{ByteRange, NamespaceId, ObjectError, ObjectKey, SimInstant};

#[test]
fn object_key_validation() {
    assert!(ObjectKey::new("ns/demo/head.bin").is_ok());
    assert!(matches!(
        ObjectKey::new(""),
        Err(ObjectError::InvalidKey(_))
    ));
    assert!(matches!(
        ObjectKey::new("/leading/slash"),
        Err(ObjectError::InvalidKey(_))
    ));
}

#[test]
fn byte_range_http_header_formatting() {
    let range = ByteRange::new(4096, 8192).expect("valid range");
    assert_eq!(range.byte_len(), 4096);
    assert_eq!(range.to_http_header_value(), "bytes=4096-8191");
    assert!(matches!(
        ByteRange::new(100, 100),
        Err(ObjectError::InvalidRange { .. })
    ));
    assert!(matches!(
        ByteRange::new(200, 100),
        Err(ObjectError::InvalidRange { .. })
    ));
}

#[test]
fn namespace_id_validation() {
    assert!(NamespaceId::new("cohere_wiki-10m").is_ok());
    assert!(NamespaceId::new("").is_err());
    assert!(NamespaceId::new("bad/slash").is_err());
}

#[test]
fn sim_instant_monotonic_arithmetic() {
    let t0 = SimInstant::ZERO;
    let t1 = t0.saturating_add(Duration::from_millis(15));
    assert_eq!(t1.saturating_duration_since(t0), Duration::from_millis(15));
    assert_eq!(t0.saturating_duration_since(t1), Duration::ZERO);
}
