//! Production Google Cloud Storage `ObjectStore` backend over HTTP/1.1 exclusively,
//! plus production `SystemClock` and `OsRngSource` runtime adapters.

mod auth;
mod client;
mod runtime_prod;

pub use auth::TokenProvider;
pub use client::{GcsConfig, GcsObjectStore};
pub use runtime_prod::{OsRngSource, SystemClock};
