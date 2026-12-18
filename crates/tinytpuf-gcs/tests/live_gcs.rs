//! Live GCS precondition smoke test against `gs://mintpuf-e2e-test` (ignored in offline CI).

#![allow(clippy::expect_used, clippy::unwrap_used)]

use bytes::Bytes;
use tinytpuf_core::{ByteRange, ObjectError, ObjectKey, ObjectStore, RngSource};
use tinytpuf_gcs::{GcsConfig, GcsObjectStore, OsRngSource};

#[tokio::test]
#[ignore = "requires live GCS access to gs://mintpuf-e2e-test"]
async fn live_gcs_http1_preconditions_and_ranged_get() {
    let bucket =
        std::env::var("TINYTPUF_E2E_BUCKET").unwrap_or_else(|_| "mintpuf-e2e-test".to_owned());
    let store = GcsObjectStore::new(GcsConfig::for_bucket(bucket)).expect("build GCS store");
    let rng = OsRngSource::new().expect("seed OS rng");
    let nonce = rng.next_u128();
    let key = ObjectKey::new(format!("e2e/day0-precond-{nonce:032x}.bin")).expect("valid key");

    // 1. Create-only PUT succeeds on absent key.
    let v1 = Bytes::from_static(b"0123456789abcdef");
    let meta1 = store
        .put_if_absent(&key, v1.clone())
        .await
        .expect("initial create-only PUT");
    assert_eq!(meta1.size_bytes, 16);

    // 2. Second create-only PUT fails with 412 PreconditionFailed.
    let dup = store.put_if_absent(&key, Bytes::from_static(b"nope")).await;
    assert!(matches!(dup, Err(ObjectError::PreconditionFailed(_))));

    // 3. HEAD returns exact generation and length.
    let head_meta = store.head(&key).await.expect("HEAD");
    assert_eq!(head_meta.generation, meta1.generation);
    assert_eq!(head_meta.size_bytes, 16);

    // 4. Ranged GET returns exact slice and total size.
    let (slice, range_meta) = store
        .get_range(&key, Some(ByteRange::new(4, 10).expect("range")))
        .await
        .expect("ranged GET");
    assert_eq!(slice.as_ref(), b"456789");
    assert_eq!(range_meta.generation, meta1.generation);
    assert_eq!(range_meta.size_bytes, 16);

    // 5. CAS update with matching generation succeeds; stale generation fails 412.
    let meta2 = store
        .put_if_generation(
            &key,
            meta1.generation,
            Bytes::from_static(b"updated-payload!"),
        )
        .await
        .expect("CAS update");
    assert_ne!(meta2.generation, meta1.generation);

    let stale_cas = store
        .put_if_generation(&key, meta1.generation, Bytes::from_static(b"stale"))
        .await;
    assert!(matches!(stale_cas, Err(ObjectError::PreconditionFailed(_))));

    // Cleanup scratch object.
    store
        .delete_object(&key)
        .await
        .expect("cleanup scratch object");
}
