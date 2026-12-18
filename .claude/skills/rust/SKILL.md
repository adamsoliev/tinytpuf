---
name: rust
description: Rust coding best practices for idiomatic, efficient, and maintainable code in tinytpuf. Use when writing or reviewing Rust code.
allowed-tools: Read, Edit, Write, Bash, Grep, Glob, Task
---

# Rust Best Practices

Guidelines for writing idiomatic, efficient, deterministic, and maintainable Rust in `tinytpuf`.
Adapted from [pgdog's Rust skill](https://github.com/pgdogdev/pgdog/blob/main/.claude/skills/rust/SKILL.md) with `tinytpuf`'s sans-IO determinism constraints.

## Core Principles

1. **Leverage the type system** - Make invalid states unrepresentable.
2. **Prefer compile-time checks** - Catch errors before runtime.
3. **Be explicit about ownership** - Don't fight the borrow checker.
4. **Write code that passes `fmt` and `clippy` first** - Not after fixing.

## Code Health

1. Prefer smaller files; refactor large files into multi-file modules.
2. Refactor large modules into focused submodules.
3. Prefer reusable functions; don't extract single-use helpers that obscure control flow.

## Error Handling

Use `thiserror` for typed errors:

```rust
use thiserror::Error;

#[derive(Error, Debug)]
pub enum ConfigError {
    #[error("failed to read config: {0}")]
    Io(#[from] std::io::Error),

    #[error("invalid configuration: {message}")]
    Invalid { message: String },
}
```

### Never Use `.unwrap()`

`clippy::unwrap_used` is denied workspace-wide.

```rust
// BAD
let value = map.get("key").unwrap();

// GOOD
let value = map.get("key").ok_or_else(|| Error::MissingKey("key"))?;

// GOOD (only when None is truly impossible)
let value = map.get("key").expect("key always present after init");
```

## Ownership & Borrowing

### Prefer Borrowing Over Cloning

```rust
// BAD - unnecessary clone
fn process(data: String) { ... }
process(my_string.clone());

// GOOD - borrow when possible
fn process(data: &str) { ... }
process(&my_string);
```

### Use `Cow` for Flexible Ownership

```rust
use std::borrow::Cow;

fn process(data: Cow<'_, str>) -> Cow<'_, str> {
    if data.contains("bad") {
        Cow::Owned(data.replace("bad", "good"))
    } else {
        data
    }
}
```

### Return Owned Data from Constructors

```rust
impl NamespaceId {
    pub fn new(name: impl Into<String>) -> Result<Self, String> { ... }
}
```

## API Design

### Builder Pattern for Complex Configuration

```rust
#[derive(Default)]
pub struct ClientBuilder {
    bucket: Option<String>,
    timeout: Option<Duration>,
}
```

### Newtype Pattern for Type Safety

```rust
// BAD - easy to mix up
fn read_cluster(extent_id: u32, cluster_id: u32) { ... }

// GOOD - compile-time safety
pub struct ExtentId(pub u32);
pub struct ClusterId(pub u32);
```

### Use `#[must_use]` for Important Returns

```rust
#[must_use]
pub fn validate(&self) -> Result<(), ValidationError> { ... }
```

## Collections & Determinism

`clippy.toml` denies `std::collections::hash_map::RandomState`.
Prefer `BTreeMap`/`BTreeSet` (or an explicitly seeded hasher) so iteration order is deterministic across DST runs.

### Prefer Iterators Over Loops (Outside Hot SIMD Kernels)

```rust
let results: Vec<_> = items
    .into_iter()
    .filter(|item| item.is_valid())
    .map(|item| item.transform())
    .collect();
```

## Async & Sans-IO Patterns

- Keep core logic sans-IO behind `Clock`, `RngSource`, `ObjectStore`, and `PageStore`.
- Never call `std::time::SystemTime::now`, `std::time::Instant::now`, or `tokio::task::spawn_blocking` in core or DST crates (`clippy.toml` denies them).
- Use `Clock::sleep` in engine logic; reserve `tokio::time::sleep` and OS clocks strictly for production I/O edge adapters.
- Never block an async runtime thread with synchronous disk/sleep calls.

## Testing

- Put focused unit tests in `#[cfg(test)] mod tests` in the same file, or integration/DST tests in `tests/`.
- Every SIMD kernel must have property tests asserting bit-exact equality against a scalar reference.
- Update `tinytpuf-dst` in lockstep with protocol, storage, filter, or ANN changes.

## Performance

- Zero per-candidate heap allocation on the query hot path: pass reusable scratch buffers.
- Pre-size containers with `Vec::with_capacity` when length is known.
- Import types instead of spelling out deep absolute paths inline.
- Profile and measure physical counters (`gcs_requests`, `nvme_ios`, bytes scanned, cycles) before optimizing.

## Module Organization

- Keep `lib.rs` clean: declare submodules and re-export the public API.
- Use `pub(crate)` for crate-internal items (`unreachable_pub` is warned/denied).
- Document all public items (`RUSTDOCFLAGS="-D warnings"` is enforced in CI).

## Anti-Patterns to Avoid

| Anti-Pattern | Better Approach |
|---|---|
| `.unwrap()` in non-test code | Use `?` or typed errors |
| `clone()` to appease borrow checker | Restructure ownership or borrow |
| `HashMap` with `RandomState` in core/DST | Use `BTreeMap` or seeded hasher |
| `String` parameters | Use `&str` or `impl Into<String>` |
| Boolean parameters | Use explicit enums |
| Deep nesting | Use early returns |
| Magic numbers | Use named constants |

## Quick Reference

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo-zigbuild clippy --workspace --all-targets --target x86_64-unknown-linux-gnu.2.36 -- -D warnings
cargo test --workspace
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
```
