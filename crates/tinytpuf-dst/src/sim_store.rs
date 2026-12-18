//! Fault-injecting, deterministic in-memory `ObjectStore` for DST.
//!
//! Uses `BTreeMap` exclusively (no `RandomState`) and records an exact FNV-1a
//! trace digest over every operation and fault so identical seeds produce
//! bit-for-bit identical traces.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use tinytpuf_core::{
    ByteRange, Clock, Generation, ObjectError, ObjectKey, ObjectMeta, ObjectStore, RngSource,
    SimInstant,
};

use crate::executor::SimClock;
use crate::rng::SimRng;

/// Deterministic fault and latency injection parameters (rates in basis points: 10_000 = 100%).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FaultConfig {
    /// Minimum simulated GCS request latency in microseconds.
    pub min_latency_us: u64,
    /// Maximum simulated GCS request latency in microseconds.
    pub max_latency_us: u64,
    /// Probability (bps) of returning `429 RateLimited` before applying an op.
    pub p_429_bps: u16,
    /// Probability (bps) of returning `503 Transient` before applying an op.
    pub p_503_bps: u16,
    /// Probability (bps) of committing a write on the server, then dropping the response (`Transport`).
    pub p_drop_write_response_bps: u16,
    /// Probability (bps) of dropping a read/head response (`Transport`).
    pub p_drop_read_response_bps: u16,
}

impl Default for FaultConfig {
    fn default() -> Self {
        Self {
            min_latency_us: 5_000,
            max_latency_us: 25_000,
            p_429_bps: 0,
            p_503_bps: 0,
            p_drop_write_response_bps: 0,
            p_drop_read_response_bps: 0,
        }
    }
}

/// Exact physical and fault counters recorded by `SimObjectStore`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SimStoreStats {
    /// Total `get_range` invocations.
    pub get_calls: u64,
    /// Total `head` invocations.
    pub head_calls: u64,
    /// Total `put_if_absent` invocations.
    pub put_if_absent_calls: u64,
    /// Total `put_if_absent` mutations that actually committed on the server.
    pub put_if_absent_commits: u64,
    /// Total `put_if_generation` invocations.
    pub put_if_generation_calls: u64,
    /// Total `put_if_generation` mutations that actually committed on the server.
    pub put_if_generation_commits: u64,
    /// Total `412 PreconditionFailed` outcomes.
    pub precondition_failures: u64,
    /// Total injected `429 RateLimited` faults.
    pub injected_429: u64,
    /// Total injected `503 Transient` faults.
    pub injected_503: u64,
    /// Total writes that committed on the server before the response was dropped.
    pub injected_dropped_write_responses: u64,
    /// Total reads/heads whose response was dropped.
    pub injected_dropped_read_responses: u64,
}

#[derive(Debug, Clone)]
struct SimObject {
    generation: Generation,
    body: Bytes,
}

#[derive(Debug)]
struct StoreInner {
    objects: BTreeMap<ObjectKey, SimObject>,
    next_generation: u64,
    stats: SimStoreStats,
    trace_digest: u64,
    trace_events: u64,
}

impl StoreInner {
    fn new() -> Self {
        Self {
            objects: BTreeMap::new(),
            next_generation: 1,
            stats: SimStoreStats::default(),
            trace_digest: 0xcbf2_9ce4_8422_2325,
            trace_events: 0,
        }
    }

    fn alloc_generation(&mut self) -> Generation {
        let generation = Generation(self.next_generation);
        self.next_generation += 1;
        generation
    }

    fn record_trace(
        &mut self,
        now: SimInstant,
        op_tag: u8,
        key: &ObjectKey,
        outcome_tag: u8,
        generation: u64,
    ) {
        self.trace_events += 1;
        self.mix_u64(now.as_nanos());
        self.mix_u8(op_tag);
        for &b in key.as_str().as_bytes() {
            self.mix_u8(b);
        }
        self.mix_u8(outcome_tag);
        self.mix_u64(generation);
    }

    fn mix_u8(&mut self, byte: u8) {
        self.trace_digest ^= u64::from(byte);
        self.trace_digest = self.trace_digest.wrapping_mul(0x0100_0000_01b3);
    }

    fn mix_u64(&mut self, val: u64) {
        for b in val.to_le_bytes() {
            self.mix_u8(b);
        }
    }
}

/// Fault-injecting deterministic `ObjectStore` shared across simulated stateless nodes.
#[derive(Debug, Clone)]
pub struct SimObjectStore {
    inner: Arc<Mutex<StoreInner>>,
    clock: SimClock,
    rng: Arc<SimRng>,
    faults: FaultConfig,
}

impl SimObjectStore {
    /// Create a fresh simulated store driven by `clock`, `rng`, and `faults`.
    pub fn new(clock: SimClock, rng: SimRng, faults: FaultConfig) -> Self {
        Self {
            inner: Arc::new(Mutex::new(StoreInner::new())),
            clock,
            rng: Arc::new(rng),
            faults,
        }
    }

    /// Return current exact counters.
    pub fn stats(&self) -> SimStoreStats {
        match self.inner.lock() {
            Ok(g) => g.stats,
            Err(p) => p.into_inner().stats,
        }
    }

    /// Return deterministic FNV-1a 64-bit digest of all simulated events and their logical timestamps.
    pub fn trace_digest(&self) -> (u64, u64) {
        match self.inner.lock() {
            Ok(g) => (g.trace_digest, g.trace_events),
            Err(p) => {
                let g = p.into_inner();
                (g.trace_digest, g.trace_events)
            }
        }
    }

    /// Inspect raw stored bytes and generation directly without injecting faults (for test oracles).
    pub fn inspect_object(&self, key: &ObjectKey) -> Option<(Bytes, Generation)> {
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard
            .objects
            .get(key)
            .map(|obj| (obj.body.clone(), obj.generation))
    }

    /// List all stored keys in deterministic sorted order (for test oracles).
    pub fn all_keys(&self) -> Vec<ObjectKey> {
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.objects.keys().cloned().collect()
    }

    async fn simulate_rtt_half(&self) {
        let span = self
            .faults
            .max_latency_us
            .saturating_sub(self.faults.min_latency_us);
        let total_us = self
            .faults
            .min_latency_us
            .saturating_add(self.rng.next_u64_below(span.saturating_add(1)));
        let half_us = (total_us / 2).max(1);
        self.clock.sleep(Duration::from_micros(half_us)).await;
    }

    fn maybe_inject_pre_fault(&self, op_tag: u8, key: &ObjectKey) -> Option<ObjectError> {
        if self.rng.hit_bps(self.faults.p_429_bps) {
            let mut guard = match self.inner.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.stats.injected_429 += 1;
            guard.record_trace(self.clock.now(), op_tag, key, 42, 0);
            return Some(ObjectError::RateLimited(key.to_string()));
        }
        if self.rng.hit_bps(self.faults.p_503_bps) {
            let mut guard = match self.inner.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.stats.injected_503 += 1;
            guard.record_trace(self.clock.now(), op_tag, key, 53, 0);
            return Some(ObjectError::Transient {
                key: key.to_string(),
                detail: "simulated 503 ServiceUnavailable".to_owned(),
            });
        }
        None
    }
}

impl ObjectStore for SimObjectStore {
    async fn get_range(
        &self,
        key: &ObjectKey,
        range: Option<ByteRange>,
    ) -> Result<(Bytes, ObjectMeta), ObjectError> {
        {
            let mut guard = match self.inner.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.stats.get_calls += 1;
        }
        self.simulate_rtt_half().await;
        if let Some(err) = self.maybe_inject_pre_fault(1, key) {
            self.simulate_rtt_half().await;
            return Err(err);
        }

        let outcome: Result<(Bytes, ObjectMeta), ObjectError> = {
            let mut guard = match self.inner.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            if let Some(obj) = guard.objects.get(key).cloned() {
                let total_len = u64::try_from(obj.body.len()).unwrap_or(u64::MAX);
                match range {
                    None => {
                        guard.record_trace(self.clock.now(), 1, key, 20, obj.generation.0);
                        Ok((
                            obj.body,
                            ObjectMeta {
                                generation: obj.generation,
                                size_bytes: total_len,
                            },
                        ))
                    }
                    Some(r) if r.start_inclusive >= total_len => {
                        guard.record_trace(self.clock.now(), 1, key, 46, obj.generation.0);
                        Err(ObjectError::InvalidRange {
                            start_inclusive: r.start_inclusive,
                            end_exclusive: r.end_exclusive,
                        })
                    }
                    Some(r) => {
                        let start = usize::try_from(r.start_inclusive).unwrap_or(usize::MAX);
                        let end = usize::try_from(r.end_exclusive.min(total_len))
                            .unwrap_or(obj.body.len());
                        guard.record_trace(self.clock.now(), 1, key, 20, obj.generation.0);
                        Ok((
                            obj.body.slice(start..end),
                            ObjectMeta {
                                generation: obj.generation,
                                size_bytes: total_len,
                            },
                        ))
                    }
                }
            } else {
                guard.record_trace(self.clock.now(), 1, key, 44, 0);
                Err(ObjectError::NotFound(key.to_string()))
            }
        };

        self.simulate_rtt_half().await;
        let outcome = outcome?;
        if self.rng.hit_bps(self.faults.p_drop_read_response_bps) {
            let mut guard = match self.inner.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.stats.injected_dropped_read_responses += 1;
            guard.record_trace(self.clock.now(), 1, key, 99, outcome.1.generation.0);
            return Err(ObjectError::Transport {
                key: key.to_string(),
                detail: "simulated dropped GET response".to_owned(),
            });
        }
        Ok(outcome)
    }

    async fn put_if_absent(&self, key: &ObjectKey, body: Bytes) -> Result<ObjectMeta, ObjectError> {
        {
            let mut guard = match self.inner.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.stats.put_if_absent_calls += 1;
        }
        self.simulate_rtt_half().await;
        if let Some(err) = self.maybe_inject_pre_fault(2, key) {
            self.simulate_rtt_half().await;
            return Err(err);
        }

        let committed_meta: Result<ObjectMeta, ObjectError> = {
            let mut guard = match self.inner.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            if let Some(existing) = guard.objects.get(key) {
                let existing_gen = existing.generation.0;
                guard.stats.precondition_failures += 1;
                guard.record_trace(self.clock.now(), 2, key, 41, existing_gen);
                Err(ObjectError::PreconditionFailed(key.to_string()))
            } else {
                let generation = guard.alloc_generation();
                let size_bytes = u64::try_from(body.len()).unwrap_or(u64::MAX);
                guard
                    .objects
                    .insert(key.clone(), SimObject { generation, body });
                guard.stats.put_if_absent_commits += 1;
                guard.record_trace(self.clock.now(), 2, key, 20, generation.0);
                Ok(ObjectMeta {
                    generation,
                    size_bytes,
                })
            }
        };

        self.simulate_rtt_half().await;
        let committed_meta = committed_meta?;
        if self.rng.hit_bps(self.faults.p_drop_write_response_bps) {
            let mut guard = match self.inner.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.stats.injected_dropped_write_responses += 1;
            guard.record_trace(self.clock.now(), 2, key, 98, committed_meta.generation.0);
            return Err(ObjectError::Transport {
                key: key.to_string(),
                detail: "simulated dropped PUT(if_absent) response AFTER server commit".to_owned(),
            });
        }
        Ok(committed_meta)
    }

    async fn put_if_generation(
        &self,
        key: &ObjectKey,
        expected: Generation,
        body: Bytes,
    ) -> Result<ObjectMeta, ObjectError> {
        {
            let mut guard = match self.inner.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.stats.put_if_generation_calls += 1;
        }
        self.simulate_rtt_half().await;
        if let Some(err) = self.maybe_inject_pre_fault(3, key) {
            self.simulate_rtt_half().await;
            return Err(err);
        }

        let committed_meta: Result<ObjectMeta, ObjectError> = {
            let mut guard = match self.inner.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let current_gen = guard
                .objects
                .get(key)
                .map(|o| o.generation)
                .unwrap_or(Generation::ABSENT);
            if current_gen != expected {
                guard.stats.precondition_failures += 1;
                guard.record_trace(self.clock.now(), 3, key, 41, current_gen.0);
                Err(ObjectError::PreconditionFailed(key.to_string()))
            } else {
                let generation = guard.alloc_generation();
                let size_bytes = u64::try_from(body.len()).unwrap_or(u64::MAX);
                guard
                    .objects
                    .insert(key.clone(), SimObject { generation, body });
                guard.stats.put_if_generation_commits += 1;
                guard.record_trace(self.clock.now(), 3, key, 20, generation.0);
                Ok(ObjectMeta {
                    generation,
                    size_bytes,
                })
            }
        };

        self.simulate_rtt_half().await;
        let committed_meta = committed_meta?;
        if self.rng.hit_bps(self.faults.p_drop_write_response_bps) {
            let mut guard = match self.inner.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.stats.injected_dropped_write_responses += 1;
            guard.record_trace(self.clock.now(), 3, key, 98, committed_meta.generation.0);
            return Err(ObjectError::Transport {
                key: key.to_string(),
                detail: "simulated dropped PUT(if_gen) response AFTER server commit".to_owned(),
            });
        }
        Ok(committed_meta)
    }

    async fn head(&self, key: &ObjectKey) -> Result<ObjectMeta, ObjectError> {
        {
            let mut guard = match self.inner.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.stats.head_calls += 1;
        }
        self.simulate_rtt_half().await;
        if let Some(err) = self.maybe_inject_pre_fault(4, key) {
            self.simulate_rtt_half().await;
            return Err(err);
        }

        let meta: Result<ObjectMeta, ObjectError> = {
            let mut guard = match self.inner.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            if let Some(obj) = guard.objects.get(key) {
                let size_bytes = u64::try_from(obj.body.len()).unwrap_or(u64::MAX);
                let generation = obj.generation;
                guard.record_trace(self.clock.now(), 4, key, 20, generation.0);
                Ok(ObjectMeta {
                    generation,
                    size_bytes,
                })
            } else {
                guard.record_trace(self.clock.now(), 4, key, 44, 0);
                Err(ObjectError::NotFound(key.to_string()))
            }
        };

        self.simulate_rtt_half().await;
        let meta = meta?;
        if self.rng.hit_bps(self.faults.p_drop_read_response_bps) {
            let mut guard = match self.inner.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.stats.injected_dropped_read_responses += 1;
            guard.record_trace(self.clock.now(), 4, key, 99, meta.generation.0);
            return Err(ObjectError::Transport {
                key: key.to_string(),
                detail: "simulated dropped HEAD response".to_owned(),
            });
        }
        Ok(meta)
    }
}
