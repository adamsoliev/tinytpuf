//! Seeded deterministic PRNG (`SplitMix64`) implementing `tinytpuf_core::RngSource`.

use std::sync::atomic::{AtomicU64, Ordering};

use tinytpuf_core::RngSource;

/// Deterministic lock-free SplitMix64 PRNG.
#[derive(Debug)]
pub struct SimRng {
    state: AtomicU64,
}

impl SimRng {
    /// Construct a deterministic PRNG from an explicit 64-bit seed.
    pub const fn new(seed: u64) -> Self {
        Self {
            state: AtomicU64::new(seed),
        }
    }

    /// Derive an independent deterministic child RNG stream.
    pub fn fork(&self) -> Self {
        Self::new(self.next_u64())
    }

    /// Return true with probability `bps / 10_000` (exact integer basis points).
    pub fn hit_bps(&self, bps: u16) -> bool {
        if bps == 0 {
            return false;
        }
        if bps >= 10_000 {
            return true;
        }
        self.next_u64_below(10_000) < u64::from(bps)
    }
}

impl RngSource for SimRng {
    fn next_u64(&self) -> u64 {
        let z = self
            .state
            .fetch_add(0x9e37_79b9_7f4a_7c15, Ordering::Relaxed)
            .wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}
