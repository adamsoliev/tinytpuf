//! Deterministic runtime traits separating sans-IO logic from wall clocks and OS entropy.

use std::future::Future;
use std::time::Duration;

/// Monotonic logical or real timestamp in nanoseconds since runtime epoch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct SimInstant(u64);

impl SimInstant {
    /// Epoch timestamp (0 ns).
    pub const ZERO: Self = Self(0);

    /// Construct from nanoseconds since runtime epoch.
    pub const fn from_nanos(nanos: u64) -> Self {
        Self(nanos)
    }

    /// Return nanoseconds since runtime epoch.
    pub const fn as_nanos(self) -> u64 {
        self.0
    }

    /// Add a duration, saturating at `u64::MAX` nanoseconds.
    pub fn saturating_add(self, duration: Duration) -> Self {
        let delta_nanos = u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX);
        Self(self.0.saturating_add(delta_nanos))
    }

    /// Elapsed duration since `earlier`, saturating at zero.
    pub fn saturating_duration_since(self, earlier: Self) -> Duration {
        Duration::from_nanos(self.0.saturating_sub(earlier.0))
    }
}

/// Deterministic or wall-clock time source.
pub trait Clock: Send + Sync {
    /// Current monotonic instant.
    fn now(&self) -> SimInstant;

    /// Sleep until `duration` has elapsed on this clock.
    fn sleep(&self, duration: Duration) -> impl Future<Output = ()> + Send;
}

/// Deterministic or OS-backed random number source.
pub trait RngSource: Send + Sync {
    /// Produce the next pseudo-random 64-bit unsigned integer.
    fn next_u64(&self) -> u64;

    /// Uniformly sample an integer in `0..upper_exclusive` (returns `0` if `upper_exclusive == 0`).
    fn next_u64_below(&self, upper_exclusive: u64) -> u64 {
        if upper_exclusive <= 1 {
            return 0;
        }
        // Rejection sampling avoids modulo bias across arbitrary bounds.
        let threshold = upper_exclusive.wrapping_neg() % upper_exclusive;
        loop {
            let sample = self.next_u64();
            if sample >= threshold {
                return sample % upper_exclusive;
            }
        }
    }

    /// Sample a 128-bit identifier for unique immutable object keys.
    fn next_u128(&self) -> u128 {
        let hi = u128::from(self.next_u64());
        let lo = u128::from(self.next_u64());
        (hi << 64) | lo
    }
}
