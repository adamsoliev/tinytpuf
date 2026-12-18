//! Sans-IO runtime boundary, `ObjectStore` trait, and core coordination state machines.

pub mod cas_log;
pub mod object_store;
pub mod runtime;
pub mod types;

pub use cas_log::{CasLogClient, CommitConfig, CommitError, CommitOutcome, HeadDoc, WalEntryMeta};
pub use object_store::{ByteRange, Generation, ObjectError, ObjectKey, ObjectMeta, ObjectStore};
pub use runtime::{Clock, RngSource, SimInstant};
pub use types::{DocId, NamespaceId, WalSeq};
