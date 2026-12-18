# tinytpuf Agent and Contributor Rules

## Mission and Scope

Keep `tinytpuf` lean (target 10–15k LOC excluding tests) and deeply focused on object-storage-native ANN (unfiltered and filtered, warm and cold, strong and eventual, under continuous update/delete churn).
Reject scope creep outside the design document (`docs/src/design.md`): no FTS/BM25, `SparseKNN`, `Highlight`, `Fuzzy`, `GROUP BY`/`ORDER BY`, `Regex`/`Glob`, `patch_rows`/`patch_by_filter`/`delete_by_filter`, dynamic schemas, string document IDs, MUVERA, server-side `embed`, or multi-node routing.

## Pull Request Discipline

Keep every PR focused and human-reviewable in one sitting.
Do not bundle unrelated refactors with feature work, and do not leave empty placeholder crates or dead scaffolding in `main`.
When a PR introduces a new binary or test suite, add its `.vscode/launch.json` entry in the same PR.

## Hardware Ceilings vs. Library Limits

Never treat a library's measured throughput or latency as a hardware ceiling.
Verify physical ceilings on `c4d-standard-8-lssd` with small, targeted probes (`tinytpuf-probe`) covering RAM bandwidth, AVX-512 `VPOPCNTDQ`, `O_DIRECT` NVMe read/write/mixed ceilings, and GCS HTTP/1.1 ranged-GET latency and concurrency.
Ground every optimization claim in which physical counter moved (`gcs_requests`, `nvme_ios`, `cache_hit_ratio`, bytes scanned, CPU cycles) rather than guesses.
Speak HTTP/1.1 exclusively to GCS (avoid `h2` multi-core contention and immature HTTP/3 stacks).
Use `O_DIRECT` + `pread` (with portable macOS fallback) behind `PageStore`; do not use `mmap` for working sets exceeding RAM, and add `io_uring` only if profiling proves syscall dispatch is the bottleneck.

## Determinism and DST Lockstep

Keep core logic sans-IO behind `Clock`, `RngSource`, `ObjectStore`, and `PageStore`.
Never call `SystemTime::now`, `Instant::now`, `tokio::task::spawn_blocking`, or `RandomState`-backed hashing in core or simulation code (`clippy.toml` denies them).
Every protocol, storage, filter, or ANN invariant change must land with lockstep deterministic simulation testing (DST) updates in `tinytpuf-dst`.
Never enable simulation features in release builds; CI enforces this invariant.

## Documentation and Primary Sources

Tag every architectural mechanism in `docs/src/design.md` as **confirmed turbopuffer (with URL)**, **not disclosed by turbopuffer**, or **our choice**.
Read arXiv papers from their TeX source (`https://arxiv.org/src/{arxiv_id}`, cached under `~/.cache/arxiv/{arxiv_id}`), follow every `\input` and `\include`, keep paper terminology, and explicitly list every deviation.
In `docs/src/design.md`, write prose paragraphs with one sentence per line, plain text or Unicode math (never LaTeX), clean ASCII diagrams, and problem-to-mechanism ordering.
Be ruthlessly concise: if a thing can be said in one word, use one word; if two words, two words; if one sentence, use one sentence, never two.
Use natural technical voice: `I` for personal hypotheses, skepticism, and empirical checks; `we` when walking through derivations; `you` when addressing the reader's tradeoffs and choices.
Link sources inline as Markdown links instead of printing raw URLs, and omit metadata the reader can find by clicking the link.
In napkin-math tables, round each metric to one clean order-of-magnitude number per cell.

## Local Feedback Loop and Linux Clippy Gate

Keep unit tests and seeded DST checks fast so edits verify in seconds.
Before pushing from macOS, run both native checks and the Linux cross-check gate:

1. `cargo fmt --all -- --check`
2. `cargo clippy --workspace --all-targets -- -D warnings`
3. `cargo-zigbuild clippy --workspace --all-targets --target x86_64-unknown-linux-gnu.2.36 -- -D warnings`
4. `cargo test --workspace`
5. `cargo doc --workspace --no-deps`
6. `mdbook build docs`

## Rust Style and Hygiene

Prefer explicit, domain-specific names over generic `len`/`size`/`tmp`/`data`.
No per-candidate heap allocation on the query hot path: pass reusable scratch buffers into scoring and rescoring routines.
Verify every SIMD kernel against a bit-exact scalar reference with property tests behind runtime CPU feature detection.
Avoid `unwrap()` in non-test code (`clippy::unwrap_used` is denied); return typed errors.
