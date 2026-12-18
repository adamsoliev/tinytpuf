//! Deterministic simulation tests for create-only PUTs and CAS retry/re-read invariants.

#![allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

use std::collections::BTreeSet;
use std::time::Duration;

use bytes::Bytes;
use tinytpuf_core::{
    ByteRange, CasLogClient, CommitConfig, CommitError, CommitOutcome, HeadDoc, NamespaceId,
    ObjectError, ObjectKey, ObjectStore, WalSeq, cas_log::fnv1a_64,
};
use tinytpuf_dst::{FaultConfig, SimExecutor, SimObjectStore, SimRng, SimStoreStats};

#[derive(Debug, PartialEq, Eq)]
struct RunSummary {
    trace_digest: u64,
    trace_events: u64,
    final_time_ns: u64,
    stats: SimStoreStats,
    head_doc: HeadDoc,
    outcomes: Vec<CommitOutcome>,
}

fn run_cas_workload(
    seed: u64,
    writers: usize,
    writes_per_writer: usize,
    faults: FaultConfig,
) -> RunSummary {
    let mut exec = SimExecutor::new();
    let clock = exec.clock();
    let master_rng = SimRng::new(seed);
    let store = SimObjectStore::new(clock.clone(), master_rng.fork(), faults);
    let namespace = NamespaceId::new("dst-cas-ns").expect("valid namespace");

    let config = CommitConfig {
        max_unindexed_wal_bytes: 16 * 1024 * 1024,
        max_attempts: 128,
        base_backoff: Duration::from_millis(2),
        max_backoff: Duration::from_millis(40),
    };

    let mut handles = Vec::with_capacity(writers);
    for writer_id in 0..writers {
        let store_clone = store.clone();
        let clock_clone = clock.clone();
        let writer_rng = master_rng.fork();
        let ns_clone = namespace.clone();
        let handle = exec.spawn(async move {
            let client =
                CasLogClient::new(ns_clone, &store_clone, &clock_clone, &writer_rng, config);
            let mut results = Vec::with_capacity(writes_per_writer);
            for seq_idx in 0..writes_per_writer {
                let payload = Bytes::from(format!(
                    "writer={writer_id:02}:item={seq_idx:04}:seed={seed}"
                ));
                let outcome = client
                    .commit_payload(payload)
                    .await
                    .expect("CAS commit must converge under transient faults");
                results.push(outcome);
            }
            results
        });
        handles.push(handle);
    }

    let final_instant = exec.run_until_idle().expect("simulation must not deadlock");
    let mut all_outcomes = Vec::new();
    for handle in handles {
        all_outcomes.extend(handle.take_output().expect("task completed"));
    }

    let head_key = ObjectKey::new("ns/dst-cas-ns/head.bin").expect("valid head key");
    let (head_bytes, _gen) = store
        .inspect_object(&head_key)
        .expect("head.bin must exist after commits");
    let head_doc = HeadDoc::from_bytes(&head_bytes).expect("head.bin must decode cleanly");

    // Verify all hard invariants on head_doc and stored payloads.
    let expected_total = writers * writes_per_writer;
    assert_eq!(head_doc.unindexed_wals.len(), expected_total);
    assert_eq!(head_doc.latest_wal_seq, WalSeq(expected_total as u64));

    let mut seen_seqs = BTreeSet::new();
    let mut seen_keys = BTreeSet::new();
    let mut summed_bytes = 0_u64;

    for (idx, entry) in head_doc.unindexed_wals.iter().enumerate() {
        assert_eq!(
            entry.seq,
            WalSeq((idx + 1) as u64),
            "sequences must be contiguous"
        );
        assert!(
            seen_seqs.insert(entry.seq),
            "duplicate sequence in head.bin"
        );
        assert!(
            seen_keys.insert(entry.wal_key.clone()),
            "duplicate wal_key in head.bin"
        );
        summed_bytes += entry.byte_len;

        let (payload_bytes, _payload_gen) = store
            .inspect_object(&entry.wal_key)
            .expect("every head.bin entry must point to a durable WAL object");
        assert_eq!(payload_bytes.len() as u64, entry.byte_len);
        assert_eq!(fnv1a_64(&payload_bytes), entry.checksum_fnv1a64);
    }
    assert_eq!(summed_bytes, head_doc.unindexed_wal_bytes);

    // Every acknowledged outcome matches the exact committed sequence and key in head.bin.
    assert_eq!(all_outcomes.len(), expected_total);
    let mut ack_seqs = BTreeSet::new();
    for outcome in &all_outcomes {
        assert!(
            ack_seqs.insert(outcome.seq),
            "two writers received identical WalSeq"
        );
        let entry = head_doc
            .find_by_wal_key(&outcome.wal_key)
            .expect("acknowledged wal_key missing from head.bin");
        assert_eq!(entry.seq, outcome.seq);
    }

    // Payload objects are never re-uploaded on head.bin 412 retries: exact 1 commit per WAL + 1 initial head.bin.
    let stats = store.stats();
    assert_eq!(
        stats.put_if_absent_commits,
        (expected_total + 1) as u64,
        "each WAL payload and initial head.bin must commit via put_if_absent exactly once"
    );

    let (trace_digest, trace_events) = store.trace_digest();
    RunSummary {
        trace_digest,
        trace_events,
        final_time_ns: final_instant.as_nanos(),
        stats,
        head_doc,
        outcomes: all_outcomes,
    }
}

#[test]
fn single_seed_is_bit_for_bit_deterministic() {
    let faults = FaultConfig {
        min_latency_us: 4_000,
        max_latency_us: 20_000,
        p_429_bps: 700,
        p_503_bps: 700,
        p_drop_write_response_bps: 1_500,
        p_drop_read_response_bps: 500,
    };

    let seed = 0x5eed_cafe_0001;
    let first = run_cas_workload(seed, 6, 10, faults);
    let second = run_cas_workload(seed, 6, 10, faults);

    assert_eq!(
        first, second,
        "same DST seed must produce identical output across repeated runs"
    );
    assert!(
        first.stats.precondition_failures > 0,
        "expected real 412 contention"
    );
    assert!(first.stats.injected_429 > 0, "expected injected 429 faults");
    assert!(first.stats.injected_503 > 0, "expected injected 503 faults");
    assert!(
        first.stats.injected_dropped_write_responses > 0,
        "expected dropped write responses after commit"
    );
    assert!(
        first.outcomes.iter().any(|o| o.confirmed_via_reread),
        "expected at least one commit confirmed via dropped-response re-read"
    );
}

#[test]
fn create_only_put_if_absent_has_exactly_one_immutable_winner() {
    let faults = FaultConfig {
        min_latency_us: 2_000,
        max_latency_us: 15_000,
        p_429_bps: 800,
        p_503_bps: 800,
        p_drop_write_response_bps: 2_000,
        p_drop_read_response_bps: 500,
    };

    let mut exec = SimExecutor::new();
    let clock = exec.clock();
    let master_rng = SimRng::new(0xdead_beef_0042);
    let store = SimObjectStore::new(clock, master_rng.fork(), faults);
    let shared_key = ObjectKey::new("ns/race/wal/single.wal").expect("valid key");

    let mut handles = Vec::new();
    for racer_id in 0..16_u32 {
        let store_clone = store.clone();
        let key_clone = shared_key.clone();
        handles.push(exec.spawn(async move {
            let payload = Bytes::from(format!("racer-{racer_id:02}"));
            loop {
                match store_clone.put_if_absent(&key_clone, payload.clone()).await {
                    Ok(meta) => return Some((racer_id, meta.generation)),
                    Err(ObjectError::PreconditionFailed(_)) => return None,
                    Err(ObjectError::Transport { .. }) => {
                        // Re-read object to see if our create-only write actually landed.
                        if let Ok((existing, meta)) = store_clone.get_range(&key_clone, None).await
                        {
                            if existing == payload {
                                return Some((racer_id, meta.generation));
                            }
                            return None;
                        }
                    }
                    Err(err) if err.is_retryable() => continue,
                    Err(err) => panic!("unexpected non-retryable error: {err}"),
                }
            }
        }));
    }

    exec.run_until_idle().expect("race must finish");
    let winners: Vec<_> = handles
        .into_iter()
        .filter_map(|h| h.take_output().expect("task finished"))
        .collect();

    assert_eq!(
        winners.len(),
        1,
        "exactly one racer must win create-only PUT"
    );
    assert_eq!(store.stats().put_if_absent_commits, 1);

    let (winner_id, winner_gen) = winners[0];
    let (stored_bytes, stored_gen) = store
        .inspect_object(&shared_key)
        .expect("object must exist");
    assert_eq!(stored_gen, winner_gen);
    assert_eq!(stored_bytes, Bytes::from(format!("racer-{winner_id:02}")));

    // Also verify byte-range reading on the committed immutable object using the same executor/clock.
    let store_ref = store.clone();
    let key_ref = shared_key.clone();
    let h = exec.spawn(async move {
        let range = ByteRange::new(0, 5).expect("valid range");
        loop {
            match store_ref.get_range(&key_ref, Some(range)).await {
                Ok((slice, meta)) => return (slice, meta),
                Err(err) if err.is_retryable() => continue,
                Err(err) => panic!("unexpected range error: {err}"),
            }
        }
    });
    exec.run_until_idle().expect("range read completes");
    let (slice, meta) = h.take_output().expect("output");
    assert_eq!(slice.as_ref(), b"racer");
    assert_eq!(meta.generation, winner_gen);
    assert_eq!(meta.size_bytes, stored_bytes.len() as u64);
}

#[test]
fn backpressure_cap_never_exceeded_under_concurrent_writers() {
    let faults = FaultConfig {
        min_latency_us: 1_000,
        max_latency_us: 10_000,
        p_429_bps: 400,
        p_503_bps: 400,
        p_drop_write_response_bps: 1_000,
        p_drop_read_response_bps: 300,
    };

    let mut exec = SimExecutor::new();
    let clock = exec.clock();
    let master_rng = SimRng::new(0x1234_5678);
    let store = SimObjectStore::new(clock.clone(), master_rng.fork(), faults);
    let namespace = NamespaceId::new("bp-ns").expect("valid ns");

    // 10-byte payloads with a 50-byte cap => at most 5 commits may ever succeed.
    let cap_bytes = 50_u64;
    let config = CommitConfig {
        max_unindexed_wal_bytes: cap_bytes,
        max_attempts: 128,
        base_backoff: Duration::from_millis(1),
        max_backoff: Duration::from_millis(20),
    };

    let mut handles = Vec::new();
    for writer_id in 0..10_u32 {
        let store_clone = store.clone();
        let clock_clone = clock.clone();
        let rng = master_rng.fork();
        let ns_clone = namespace.clone();
        handles.push(exec.spawn(async move {
            let client = CasLogClient::new(ns_clone, &store_clone, &clock_clone, &rng, config);
            let payload = Bytes::from(format!("bp-{writer_id:02}-xxxx")); // exactly 10 bytes
            assert_eq!(payload.len(), 10);
            client.commit_payload(payload).await
        }));
    }

    exec.run_until_idle()
        .expect("backpressure simulation finishes");

    let mut committed = 0_usize;
    let mut backpressured = 0_usize;
    for handle in handles {
        match handle.take_output().expect("task finished") {
            Ok(_) => committed += 1,
            Err(CommitError::Backpressure { .. }) => backpressured += 1,
            Err(other) => panic!("unexpected error under backpressure: {other}"),
        }
    }

    assert_eq!(committed, 5);
    assert_eq!(backpressured, 5);

    let head_key = ObjectKey::new("ns/bp-ns/head.bin").expect("valid key");
    let (raw, _) = store.inspect_object(&head_key).expect("head.bin exists");
    let head = HeadDoc::from_bytes(&raw).expect("valid head");
    assert_eq!(head.unindexed_wal_bytes, cap_bytes);
    assert_eq!(head.unindexed_wals.len(), 5);
}

#[test]
fn multi_seed_sweep_verifies_cas_invariants_quickly() {
    let faults = FaultConfig {
        min_latency_us: 2_000,
        max_latency_us: 12_000,
        p_429_bps: 500,
        p_503_bps: 500,
        p_drop_write_response_bps: 1_200,
        p_drop_read_response_bps: 400,
    };

    for seed in 0..32_u64 {
        let summary = run_cas_workload(seed, 4, 8, faults);
        assert_eq!(summary.head_doc.unindexed_wals.len(), 32);
    }
}
