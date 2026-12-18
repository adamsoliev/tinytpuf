//! Deterministic simulation testing (DST) harness: single-threaded logical clock,
//! seeded PRNG, and fault-injecting `SimObjectStore`.

pub mod executor;
pub mod rng;
pub mod sim_store;

pub use executor::{JoinHandle, SimClock, SimExecutor};
pub use rng::SimRng;
pub use sim_store::{FaultConfig, SimObjectStore, SimStoreStats};
