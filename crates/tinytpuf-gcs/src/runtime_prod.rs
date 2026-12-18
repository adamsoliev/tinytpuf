//! Production `Clock` and `RngSource` implementations at the OS edge.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use tinytpuf_core::{Clock, RngSource, SimInstant};

/// Monotonic production clock anchored at creation time.
#[derive(Debug)]
pub struct SystemClock {
    origin: Instant,
}

impl SystemClock {
    /// Capture current monotonic instant as epoch zero for this node.
    #[allow(clippy::disallowed_methods)] // Production clock adapter.
    pub fn new() -> Self {
        Self {
            origin: Instant::now(),
        }
    }
}

impl Default for SystemClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for SystemClock {
    #[allow(clippy::disallowed_methods)] // Production clock adapter.
    fn now(&self) -> SimInstant {
        let elapsed_nanos = u64::try_from(self.origin.elapsed().as_nanos()).unwrap_or(u64::MAX);
        SimInstant::from_nanos(elapsed_nanos)
    }

    async fn sleep(&self, duration: Duration) {
        tokio::time::sleep(duration).await;
    }
}

/// Lock-free SplitMix64 PRNG seeded from OS entropy (`getrandom`).
#[derive(Debug)]
pub struct OsRngSource {
    state: AtomicU64,
}

impl OsRngSource {
    /// Seed a new production RNG from OS cryptographic entropy.
    pub fn new() -> Result<Self, getrandom::Error> {
        let mut seed_bytes = [0_u8; 8];
        getrandom::fill(&mut seed_bytes)?;
        Ok(Self {
            state: AtomicU64::new(u64::from_le_bytes(seed_bytes)),
        })
    }
}

impl RngSource for OsRngSource {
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
