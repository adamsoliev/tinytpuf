//! Latency percentile helpers and compact JSONL observability report schema.

use serde::Serialize;

/// Latency summary in milliseconds.
#[derive(Debug, Clone, Copy, Serialize)]
pub(crate) struct LatencySummaryMs {
    /// Sample count.
    pub samples: usize,
    /// Median latency (ms).
    pub p50_ms: f64,
    /// 95th percentile latency (ms).
    pub p95_ms: f64,
    /// 99th percentile latency (ms).
    pub p99_ms: f64,
    /// Mean latency (ms).
    pub mean_ms: f64,
    /// Maximum latency (ms).
    pub max_ms: f64,
}

/// Compute exact nearest-rank percentiles over microsecond latency samples.
pub(crate) fn summarize_us(samples_us: &mut [u64]) -> LatencySummaryMs {
    if samples_us.is_empty() {
        return LatencySummaryMs {
            samples: 0,
            p50_ms: 0.0,
            p95_ms: 0.0,
            p99_ms: 0.0,
            mean_ms: 0.0,
            max_ms: 0.0,
        };
    }
    samples_us.sort_unstable();
    let count = samples_us.len();
    let sum: u128 = samples_us.iter().map(|&v| u128::from(v)).sum();
    let mean_us = (sum as f64) / (count as f64);

    let at_pct = |pct: f64| -> f64 {
        let idx = ((pct / 100.0) * (count.saturating_sub(1) as f64)).round() as usize;
        (samples_us[idx.min(count - 1)] as f64) / 1_000.0
    };

    LatencySummaryMs {
        samples: count,
        p50_ms: at_pct(50.0),
        p95_ms: at_pct(95.0),
        p99_ms: at_pct(99.0),
        mean_ms: mean_us / 1_000.0,
        max_ms: (samples_us[count - 1] as f64) / 1_000.0,
    }
}

/// Physical counters logged on every verification and hardware probe run.
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub(crate) struct PhysicalCounters {
    /// Total GCS HTTP/1.1 requests issued.
    pub gcs_requests: u64,
    /// Total direct NVMe `pread`/`pwrite` operations issued.
    pub nvme_ios: u64,
    /// Cache hit ratio in `[0.0, 1.0]` (`0.0` for raw hardware probes).
    pub cache_hit_ratio: f64,
    /// Peak/allocated RAM buffer bytes used by the run.
    pub ram_bytes: u64,
    /// Local NVMe file bytes allocated by the run.
    pub nvme_bytes: u64,
}

/// Correctness verification counters logged on every run.
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub(crate) struct CorrectnessCounters {
    /// Number of hard-invariant or SIMD-vs-scalar parity mismatches (must be 0).
    pub oracle_mismatches: u64,
    /// Exact-kNN recall@10 when running an ANN workload (`None` for raw hardware probes).
    pub recall_at_10: Option<f64>,
}

/// Compact per-release verification and hardware-ceiling JSONL record.
#[derive(Debug, Serialize)]
pub(crate) struct VerifyRecord {
    /// Git commit SHA tested.
    pub git_sha: String,
    /// Machine type label (e.g., `c4d-standard-8-lssd` or `apple-silicon-local`).
    pub machine_type: String,
    /// Target architecture and OS.
    pub target: String,
    /// Logical CPU count observed.
    pub logical_cpus: usize,
    /// Whether runtime detected x86_64 AVX-512 `VPOPCNTDQ`.
    pub avx512_vpopcntdq: bool,
    /// Correctness summary.
    pub correctness: CorrectnessCounters,
    /// Headline p50 latency (ms) — GCS 4 KiB single-stream RTT when GCS probe runs, else NVMe QD=1.
    pub p50_ms: f64,
    /// Headline p99 latency (ms).
    pub p99_ms: f64,
    /// Physical counters observed during the run.
    pub counters: PhysicalCounters,
    /// RAM bandwidth probe result (if executed).
    pub ram: Option<crate::ram::RamReport>,
    /// RaBitQ `VPOPCNTDQ` vs scalar probe result (if executed).
    pub vpopcntdq: Option<crate::vpopcntdq::VpopcntdqReport>,
    /// Direct NVMe probe result (if executed).
    pub nvme: Option<crate::nvme::NvmeReport>,
    /// GCS HTTP/1.1 probe result (if executed).
    pub gcs: Option<crate::gcs::GcsReport>,
}
