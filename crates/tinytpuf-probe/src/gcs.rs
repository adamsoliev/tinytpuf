//! GCS HTTP/1.1 ranged-GET latency, concurrency, throughput, HEAD, and CAS probe.
//!
//! Reads from the read-only benchmark dataset (`gs://mintpuf-bench-data/.../vectors.f32`)
//! and tests conditional PUTs (`ifGenerationMatch=0` / `<gen>`) against `gs://mintpuf-e2e-test`.

#![allow(clippy::disallowed_methods)] // Hardware timing probe at OS edge.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use bytes::Bytes;
use serde::Serialize;
use tinytpuf_core::{ByteRange, ObjectError, ObjectKey, ObjectStore, RngSource};
use tinytpuf_gcs::{GcsConfig, GcsObjectStore, OsRngSource};

use crate::stats::{LatencySummaryMs, summarize_us};

/// Measured latency and throughput for a single GCS ranged-GET concurrency point.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct GcsRangePoint {
    /// Range size in bytes (e.g., 4096, 262144, 1048576).
    pub range_bytes: u64,
    /// Concurrent in-flight HTTP/1.1 requests.
    pub concurrency: usize,
    /// Total requests executed.
    pub requests: usize,
    /// Achieved requests per second.
    pub rps: f64,
    /// Achieved aggregate throughput (MB/s).
    pub mb_per_sec: f64,
    /// Per-request latency summary (ms).
    pub latency: LatencySummaryMs,
}

/// Complete GCS HTTP/1.1 characterization report.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct GcsReport {
    /// Read-only benchmark bucket probed.
    pub bench_bucket: String,
    /// Dataset object probed for ranged GETs.
    pub dataset_key: String,
    /// Dataset object size in bytes.
    pub dataset_bytes: u64,
    /// Scratch bucket probed for conditional PUT/CAS.
    pub e2e_bucket: String,
    /// Total GCS HTTP/1.1 requests issued.
    pub total_requests: u64,
    /// Single-stream `HEAD` latency (warm strong 1-RTT floor).
    pub head_latency: LatencySummaryMs,
    /// Ranged-GET sweeps across sizes and concurrencies.
    pub ranged_gets: Vec<GcsRangePoint>,
    /// Create-only `put_if_absent` RTT latency (ms).
    pub put_if_absent_latency: LatencySummaryMs,
    /// Conditional CAS `put_if_generation` RTT latency (ms).
    pub put_if_generation_latency: LatencySummaryMs,
}

/// Run the GCS HTTP/1.1 latency, concurrency, throughput, and CAS probe.
pub(crate) async fn run_gcs_probe(
    bench_bucket: &str,
    dataset_key_str: &str,
    e2e_bucket: &str,
    quick: bool,
) -> Result<GcsReport, ObjectError> {
    let bench_store = Arc::new(GcsObjectStore::new(GcsConfig::for_bucket(bench_bucket))?);
    let e2e_store = Arc::new(GcsObjectStore::new(GcsConfig::for_bucket(e2e_bucket))?);
    let dataset_key = ObjectKey::new(dataset_key_str)?;
    let rng = OsRngSource::new().map_err(|err| ObjectError::Auth(err.to_string()))?;
    let total_requests = Arc::new(AtomicU64::new(0));

    // Warm connection + fetch dataset size via HEAD.
    let dataset_meta = bench_store.head(&dataset_key).await?;
    total_requests.fetch_add(1, Ordering::Relaxed);
    let dataset_bytes = dataset_meta.size_bytes;

    // 1. Sequential HEAD latency (warm strong 1-RTT floor).
    let head_iters = if quick { 15 } else { 40 };
    let mut head_us = Vec::with_capacity(head_iters);
    for _ in 0..head_iters {
        let t0 = Instant::now();
        let _ = bench_store.head(&dataset_key).await?;
        head_us.push(u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX));
        total_requests.fetch_add(1, Ordering::Relaxed);
    }
    let head_latency = summarize_us(&mut head_us);

    // 2. Ranged-GET sweeps: 4 KiB (rerank scatter-gather), 256 KiB (cluster pack), 1 MiB (throughput).
    let points: Vec<(u64, usize, usize)> = if quick {
        vec![
            (4096, 1, 15),
            (4096, 16, 48),
            (4096, 64, 128),
            (262_144, 16, 48),
            (1_048_576, 32, 64),
        ]
    } else {
        vec![
            (4096, 1, 30),
            (4096, 8, 80),
            (4096, 32, 160),
            (4096, 64, 256),
            (262_144, 16, 96),
            (262_144, 64, 192),
            (1_048_576, 16, 64),
            (1_048_576, 64, 128),
        ]
    };

    let mut ranged_gets = Vec::with_capacity(points.len());
    for (range_bytes, concurrency, total_ops) in points {
        let max_start = dataset_bytes.saturating_sub(range_bytes).max(1);
        let max_aligned_slots = (max_start / 4096).max(1);
        let ops_per_worker = total_ops.div_ceil(concurrency);

        let t_start = Instant::now();
        let mut join_set = tokio::task::JoinSet::new();
        for _worker in 0..concurrency {
            let store_clone = Arc::clone(&bench_store);
            let key_clone = dataset_key.clone();
            let req_counter = Arc::clone(&total_requests);
            let mut offsets = Vec::with_capacity(ops_per_worker);
            for _ in 0..ops_per_worker {
                let slot = rng.next_u64_below(max_aligned_slots);
                offsets.push(slot * 4096);
            }
            join_set.spawn(async move {
                let mut lats = Vec::with_capacity(offsets.len());
                for start in offsets {
                    let range = ByteRange::new(start, start + range_bytes)?;
                    let t0 = Instant::now();
                    let (bytes, _) = store_clone.get_range(&key_clone, Some(range)).await?;
                    let elapsed_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
                    if bytes.len() as u64 != range_bytes {
                        return Err(ObjectError::Transport {
                            key: key_clone.to_string(),
                            detail: format!(
                                "short ranged GET: expected {range_bytes}, got {}",
                                bytes.len()
                            ),
                        });
                    }
                    lats.push(elapsed_us);
                    req_counter.fetch_add(1, Ordering::Relaxed);
                }
                Ok::<Vec<u64>, ObjectError>(lats)
            });
        }

        let mut all_lats = Vec::with_capacity(total_ops);
        while let Some(res) = join_set.join_next().await {
            let worker_lats = res.map_err(|err| ObjectError::Transport {
                key: dataset_key.to_string(),
                detail: format!("worker join error: {err}"),
            })??;
            all_lats.extend(worker_lats);
        }

        let elapsed_s = t_start.elapsed().as_secs_f64().max(1e-9);
        let completed = all_lats.len();
        let rps = (completed as f64) / elapsed_s;
        let mb_per_sec = ((completed as f64) * (range_bytes as f64)) / elapsed_s / 1e6;
        let latency = summarize_us(&mut all_lats);

        ranged_gets.push(GcsRangePoint {
            range_bytes,
            concurrency,
            requests: completed,
            rps,
            mb_per_sec,
            latency,
        });
    }

    // 3. Create-only PUT and CAS PUT latency against `gs://mintpuf-e2e-test/probe/`.
    let put_iters = if quick { 5 } else { 10 };
    let nonce = rng.next_u128();
    let mut create_us = Vec::with_capacity(put_iters);
    let mut created_keys = Vec::with_capacity(put_iters);

    for idx in 0..put_iters {
        let key = ObjectKey::new(format!("probe/{nonce:032x}-create-{idx}.bin"))?;
        let payload = Bytes::from(vec![0xab_u8; 4096]);
        let t0 = Instant::now();
        let _ = e2e_store.put_if_absent(&key, payload).await?;
        create_us.push(u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX));
        total_requests.fetch_add(1, Ordering::Relaxed);
        created_keys.push(key);
    }

    // CAS updates on a single key (spaced slightly below 1/s limit if many, or small burst of 5).
    let cas_key = ObjectKey::new(format!("probe/{nonce:032x}-cas.bin"))?;
    let mut current_gen = e2e_store
        .put_if_absent(&cas_key, Bytes::from_static(b"init"))
        .await?
        .generation;
    total_requests.fetch_add(1, Ordering::Relaxed);
    created_keys.push(cas_key.clone());

    let mut cas_us = Vec::with_capacity(5);
    for step in 0..5_u32 {
        let payload = Bytes::from(format!("cas-step-{step}"));
        let t0 = Instant::now();
        let meta = e2e_store
            .put_if_generation(&cas_key, current_gen, payload)
            .await?;
        cas_us.push(u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX));
        total_requests.fetch_add(1, Ordering::Relaxed);
        current_gen = meta.generation;
    }

    // Clean up all scratch objects in e2e bucket.
    for key in &created_keys {
        let _ = e2e_store.delete_object(key).await;
    }

    Ok(GcsReport {
        bench_bucket: bench_bucket.to_owned(),
        dataset_key: dataset_key_str.to_owned(),
        dataset_bytes,
        e2e_bucket: e2e_bucket.to_owned(),
        total_requests: total_requests.load(Ordering::Relaxed),
        head_latency,
        ranged_gets,
        put_if_absent_latency: summarize_us(&mut create_us),
        put_if_generation_latency: summarize_us(&mut cas_us),
    })
}
