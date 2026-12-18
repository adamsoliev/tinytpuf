//! Sans-IO create-only payload + `head.bin` CAS coordination protocol.
//!
//! This module implements the core GCS precondition write loop used by stateless
//! writers:
//! 1. Upload an immutable payload with `put_if_absent` (`ifGenerationMatch=0`).
//! 2. Read `head.bin` (initializing it via `put_if_absent` if missing).
//! 3. Enforce `unindexed_wal_bytes` backpressure and CAS-update `head.bin` via
//!    `put_if_generation`.
//! 4. On `412 PreconditionFailed`, re-read `head.bin` and retry WITHOUT
//!    re-uploading the immutable payload.
//! 5. On transport / dropped-response errors, re-read `head.bin` to check if the
//!    payload key already committed before retrying, guaranteeing exactly-once
//!    WAL inclusion.

use std::time::Duration;

use bytes::Bytes;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::object_store::{Generation, ObjectError, ObjectKey, ObjectStore};
use crate::runtime::{Clock, RngSource};
use crate::types::{NamespaceId, WalSeq};

/// Metadata for a single committed WAL payload referenced by `head.bin`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WalEntryMeta {
    /// Contiguous sequence number assigned at `head.bin` CAS commit time.
    pub seq: WalSeq,
    /// Object key of the immutable WAL payload (`ns/<ns>/wal/<id>.wal`).
    pub wal_key: ObjectKey,
    /// Exact payload length in bytes.
    pub byte_len: u64,
    /// Deterministic FNV-1a 64-bit payload checksum.
    pub checksum_fnv1a64: u64,
}

/// Root CAS document stored at `ns/<namespace>/head.bin`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct HeadDoc {
    /// Current compacted manifest epoch (0 before first compaction).
    pub manifest_epoch: u64,
    /// Highest WAL sequence included in `manifest_epoch`.
    pub indexed_wal_seq: WalSeq,
    /// Highest WAL sequence committed to `head.bin`.
    pub latest_wal_seq: WalSeq,
    /// Exact sum of `byte_len` over `unindexed_wals`.
    pub unindexed_wal_bytes: u64,
    /// Ordered, contiguous unindexed WAL entries (`indexed_wal_seq + 1 ..= latest_wal_seq`).
    pub unindexed_wals: Vec<WalEntryMeta>,
}

impl HeadDoc {
    /// Find an already-committed WAL entry by its unique immutable object key.
    pub fn find_by_wal_key(&self, wal_key: &ObjectKey) -> Option<&WalEntryMeta> {
        self.unindexed_wals
            .iter()
            .find(|entry| &entry.wal_key == wal_key)
    }

    /// Encode to canonical JSON bytes for `head.bin`.
    pub fn to_bytes(&self) -> Result<Bytes, CommitError> {
        serde_json::to_vec(self)
            .map(Bytes::from)
            .map_err(|err| CommitError::CorruptHead(err.to_string()))
    }

    /// Decode from `head.bin` bytes.
    pub fn from_bytes(raw: &[u8]) -> Result<Self, CommitError> {
        serde_json::from_slice(raw).map_err(|err| CommitError::CorruptHead(err.to_string()))
    }
}

/// Configuration for the stateless CAS writer loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommitConfig {
    /// Hard cap on `unindexed_wal_bytes` in `head.bin` (backpressure limit).
    pub max_unindexed_wal_bytes: u64,
    /// Maximum CAS/retry iterations before failing with `RetriesExhausted`.
    pub max_attempts: u32,
    /// Base backoff duration on transient / rate-limit errors.
    pub base_backoff: Duration,
    /// Maximum backoff duration cap.
    pub max_backoff: Duration,
}

impl Default for CommitConfig {
    fn default() -> Self {
        Self {
            max_unindexed_wal_bytes: 256 * 1024 * 1024,
            max_attempts: 64,
            base_backoff: Duration::from_millis(5),
            max_backoff: Duration::from_millis(250),
        }
    }
}

/// Result of a committed payload append.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommitOutcome {
    /// Assigned contiguous WAL sequence number.
    pub seq: WalSeq,
    /// Unique immutable payload key.
    pub wal_key: ObjectKey,
    /// Generation of `head.bin` that includes this entry.
    pub head_generation: Generation,
    /// Total number of `head.bin` CAS attempts made by this commit.
    pub cas_attempts: u32,
    /// True if commit was confirmed via post-transport-error re-read of `head.bin`.
    pub confirmed_via_reread: bool,
}

/// Typed errors returned by `CasLogClient`.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum CommitError {
    /// Unindexed WAL byte cap would be exceeded by this payload.
    #[error(
        "write backpressure: unindexed_wal_bytes={current_bytes} + payload={payload_bytes} exceeds cap={cap_bytes}"
    )]
    Backpressure {
        /// Current committed unindexed WAL bytes.
        current_bytes: u64,
        /// Incoming payload size.
        payload_bytes: u64,
        /// Configured hard cap.
        cap_bytes: u64,
    },

    /// `head.bin` failed to deserialize.
    #[error("corrupt head.bin: {0}")]
    CorruptHead(String),

    /// Retry budget exhausted under persistent contention or faults.
    #[error("commit retries exhausted after {attempts} attempts: {last_error}")]
    RetriesExhausted {
        /// Number of attempts executed.
        attempts: u32,
        /// Last underlying error message.
        last_error: String,
    },

    /// Non-retryable object store error.
    #[error(transparent)]
    ObjectStore(#[from] ObjectError),
}

/// Deterministic FNV-1a 64-bit checksum for immutable payloads.
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

/// Stateless sans-IO client committing immutable WAL payloads via GCS preconditions.
#[derive(Debug)]
pub struct CasLogClient<'a, S, C, R> {
    namespace: NamespaceId,
    store: &'a S,
    clock: &'a C,
    rng: &'a R,
    config: CommitConfig,
}

impl<'a, S, C, R> CasLogClient<'a, S, C, R>
where
    S: ObjectStore,
    C: Clock,
    R: RngSource,
{
    /// Construct a new stateless CAS log client for `namespace`.
    pub fn new(
        namespace: NamespaceId,
        store: &'a S,
        clock: &'a C,
        rng: &'a R,
        config: CommitConfig,
    ) -> Self {
        Self {
            namespace,
            store,
            clock,
            rng,
            config,
        }
    }

    /// Object key of this namespace's root CAS pointer (`ns/<ns>/head.bin`).
    pub fn head_key(&self) -> Result<ObjectKey, ObjectError> {
        ObjectKey::new(format!("ns/{}/head.bin", self.namespace))
    }

    /// Read the current `head.bin` and its generation (or `None` if namespace is uninitialized).
    pub async fn read_head(&self) -> Result<Option<(HeadDoc, Generation)>, CommitError> {
        let head_key = self.head_key()?;
        let mut attempt = 0_u32;
        loop {
            attempt += 1;
            match self.store.get_range(&head_key, None).await {
                Ok((bytes, meta)) => {
                    let head_doc = HeadDoc::from_bytes(&bytes)?;
                    return Ok(Some((head_doc, meta.generation)));
                }
                Err(ObjectError::NotFound(_)) => return Ok(None),
                Err(err) if err.is_retryable() && attempt < self.config.max_attempts => {
                    self.sleep_backoff(attempt).await;
                }
                Err(err) if err.is_retryable() => {
                    return Err(CommitError::RetriesExhausted {
                        attempts: attempt,
                        last_error: err.to_string(),
                    });
                }
                Err(err) => return Err(CommitError::ObjectStore(err)),
            }
        }
    }

    /// Commit an immutable payload using `put_if_absent` + `head.bin` CAS with idempotent re-read.
    pub async fn commit_payload(&self, payload: Bytes) -> Result<CommitOutcome, CommitError> {
        let payload_len = u64::try_from(payload.len()).unwrap_or(u64::MAX);
        if payload_len > self.config.max_unindexed_wal_bytes {
            return Err(CommitError::Backpressure {
                current_bytes: 0,
                payload_bytes: payload_len,
                cap_bytes: self.config.max_unindexed_wal_bytes,
            });
        }

        let wal_id = self.rng.next_u128();
        let wal_key = ObjectKey::new(format!("ns/{}/wal/{wal_id:032x}.wal", self.namespace))?;
        let checksum_fnv1a64 = fnv1a_64(&payload);

        // Step 1: Create-only upload of the immutable payload (never re-uploaded on head.bin 412).
        self.upload_payload_once(&wal_key, payload).await?;

        // Step 2: CAS loop on `head.bin` (with dropped-response re-read confirmation).
        let head_key = self.head_key()?;
        let mut cas_attempts = 0_u32;
        let mut saw_ambiguous_transport = false;

        loop {
            cas_attempts += 1;
            if cas_attempts > self.config.max_attempts {
                return Err(CommitError::RetriesExhausted {
                    attempts: cas_attempts - 1,
                    last_error: "head.bin CAS retry limit reached".to_owned(),
                });
            }

            let current = self.read_head().await?;
            let (mut head_doc, expected_gen) = match current {
                Some((doc, generation)) => {
                    // If a previous CAS attempt had a dropped response, check whether it actually committed.
                    if let Some(existing) = doc.find_by_wal_key(&wal_key) {
                        return Ok(CommitOutcome {
                            seq: existing.seq,
                            wal_key,
                            head_generation: generation,
                            cas_attempts,
                            confirmed_via_reread: saw_ambiguous_transport,
                        });
                    }
                    (doc, Some(generation))
                }
                None => (HeadDoc::default(), None),
            };

            let next_unindexed_bytes = head_doc.unindexed_wal_bytes.saturating_add(payload_len);
            if next_unindexed_bytes > self.config.max_unindexed_wal_bytes {
                return Err(CommitError::Backpressure {
                    current_bytes: head_doc.unindexed_wal_bytes,
                    payload_bytes: payload_len,
                    cap_bytes: self.config.max_unindexed_wal_bytes,
                });
            }

            let assigned_seq = head_doc.latest_wal_seq.next();
            head_doc.latest_wal_seq = assigned_seq;
            head_doc.unindexed_wal_bytes = next_unindexed_bytes;
            head_doc.unindexed_wals.push(WalEntryMeta {
                seq: assigned_seq,
                wal_key: wal_key.clone(),
                byte_len: payload_len,
                checksum_fnv1a64,
            });
            let encoded_head = head_doc.to_bytes()?;

            let put_result = match expected_gen {
                None => self.store.put_if_absent(&head_key, encoded_head).await,
                Some(generation) => {
                    self.store
                        .put_if_generation(&head_key, generation, encoded_head)
                        .await
                }
            };

            match put_result {
                Ok(meta) => {
                    return Ok(CommitOutcome {
                        seq: assigned_seq,
                        wal_key,
                        head_generation: meta.generation,
                        cas_attempts,
                        confirmed_via_reread: false,
                    });
                }
                Err(ObjectError::PreconditionFailed(_)) => {
                    // Another stateless node updated head.bin first; re-read and retry with next seq.
                    self.sleep_backoff(cas_attempts.min(4)).await;
                }
                Err(ObjectError::Transport { .. }) => {
                    // Server may have committed head.bin before dropping the response.
                    // Next iteration re-reads head.bin and checks `find_by_wal_key` before retrying.
                    saw_ambiguous_transport = true;
                    self.sleep_backoff(cas_attempts).await;
                }
                Err(err) if err.is_retryable() => {
                    self.sleep_backoff(cas_attempts).await;
                }
                Err(err) => return Err(CommitError::ObjectStore(err)),
            }
        }
    }

    async fn upload_payload_once(
        &self,
        wal_key: &ObjectKey,
        payload: Bytes,
    ) -> Result<(), CommitError> {
        let mut attempt = 0_u32;
        loop {
            attempt += 1;
            match self.store.put_if_absent(wal_key, payload.clone()).await {
                Ok(_) => return Ok(()),
                Err(ObjectError::PreconditionFailed(_)) => {
                    // Payload already exists (e.g., previous attempt succeeded before a dropped response).
                    return Ok(());
                }
                Err(ObjectError::Transport { .. }) => {
                    // Check via HEAD whether the immutable create-only upload already landed.
                    if self.store.head(wal_key).await.is_ok() {
                        return Ok(());
                    }
                    if attempt >= self.config.max_attempts {
                        return Err(CommitError::RetriesExhausted {
                            attempts: attempt,
                            last_error: "payload upload transport errors".to_owned(),
                        });
                    }
                    self.sleep_backoff(attempt).await;
                }
                Err(err) if err.is_retryable() && attempt < self.config.max_attempts => {
                    self.sleep_backoff(attempt).await;
                }
                Err(err) if err.is_retryable() => {
                    return Err(CommitError::RetriesExhausted {
                        attempts: attempt,
                        last_error: err.to_string(),
                    });
                }
                Err(err) => return Err(CommitError::ObjectStore(err)),
            }
        }
    }

    async fn sleep_backoff(&self, attempt: u32) {
        let shift = attempt.saturating_sub(1).min(8);
        let base_ms = u64::try_from(self.config.base_backoff.as_millis()).unwrap_or(5);
        let cap_ms = u64::try_from(self.config.max_backoff.as_millis()).unwrap_or(250);
        let scaled_ms = base_ms.saturating_mul(1_u64 << shift).min(cap_ms).max(1);
        let jittered_ms = self.rng.next_u64_below(scaled_ms) + 1;
        self.clock.sleep(Duration::from_millis(jittered_ms)).await;
    }
}
