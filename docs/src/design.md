# tinytpuf Architecture and Design

## Problem Statement and Scope

Vector search workloads exhibit extreme skew between total stored volume and active working set.
A 10M-vector corpus of 1024-d `f32` embeddings occupies 40.96 GB of raw vector data before indexes or metadata.
Holding raw vectors in DRAM across hundreds of idle or spiky namespaces wastes memory and couples compute capacity to storage capacity.
Cloud object storage solves durability and cost by separating stateless compute from cheap persistent storage, which is **confirmed turbopuffer (https://turbopuffer.com/docs/architecture)**.
Moving the source of truth to Google Cloud Storage introduces three hard problems that shape the entire design of `tinytpuf`: tens-of-milliseconds round-trip latency on cold reads, strict object immutability under continuous updates and deletes, and multi-node concurrency without a centralized routing or consensus layer.

`tinytpuf` solves these problems with narrow scope and deep engineering around object-storage-native ANN.
The codebase targets 10k to 15k lines of Rust excluding tests so one engineer can hold every file, layout, concurrency invariant, and hot loop in working memory.
The document model contains `{ id: DocId (u64 | Uuid), vector: [f32; 1024], tags: Map<String, TagValue> }` where `TagValue` is `Int(i64) | Bool(bool) | Str(String)` (**our choice**).
Supported query operators are cosine ANN, exact cosine `kNN`, and boolean filters composed of `Eq`, `In`, `Missing`, `Not`, `And`, and `Or` (**our choice**).
Everything outside this scope is excluded: full-text search, BM25, `SparseKNN`, `Highlight`, `Fuzzy`, `GROUP BY`, `ORDER BY`, `Regex`, `Glob`, `patch_rows`, `patch_by_filter`, `delete_by_filter`, conditional row writes, dynamic schemas, array/datetime/bytes types, string document IDs, MUVERA multi-vector search, server-side `embed`, and multi-node routing or sharding.

This document locks the irreversible boundaries: sans-IO determinism, storage and I/O traits, GCS precondition coordination, decoupled primary storage with SPFresh LIRE over immutable ANN fragments, RaBitQ quantization with dynamic rescoring, three-valued cluster filter pruning, and capacity math for 10M to 100M vectors.
Exact byte-level wire formats and minor HTTP/JSON details remain free to evolve as individual PRs land (**our choice**).

## High-Level Architecture and Hardware Ceilings

Stateless compute nodes read and write a single GCS bucket (`mintpuf-bench-data` for read-only benchmark corpora, `mintpuf-e2e-test` for test and namespace state) with no routing layer and no external metadata store (**our choice**; turbopuffer uses a stateless compute fleet on object storage, **confirmed turbopuffer (https://turbopuffer.com/docs/architecture)**, but adds load-balancer cache affinity and separate `./tpuf query` and `./tpuf indexer` pools).
Each node caches immutable objects across two local tiers: DRAM for compact hot structures (centroids, 1-bit RaBitQ codes, filter summaries, live bitsets, and hot pages) and a Local NVMe SSD for raw 4 KiB vectors and row-level filter bitmaps (**confirmed turbopuffer (https://turbopuffer.com/blog/ann-v3)**).

```
+-------------------------------------------------------------------+
|                       Stateless Compute Node                      |
|                    (e.g., GCP c4d-standard-8-lssd)                |
|                                                                   |
|  HTTP/1.1 API ---> Query / Write / Compactor Engine (sans-IO)     |
|                          |                      |                 |
|                 PageStore trait         ObjectStore trait         |
|                          |                      |                 |
|             +------------+------------+         |                 |
|             | RAM Tier (~26 GiB)      |         |                 |
|             | - Centroid hierarchy    |         | HTTP/1.1 only   |
|             | - 1-bit RaBitQ codes    |         | (no h2 / h3)    |
|             | - Cluster tag counts    |         |                 |
|             | - Hot raw vector pages  |         |                 |
|             +------------+------------+         |                 |
|                          | O_DIRECT + pread     |                 |
|             +------------v------------+         |                 |
|             | Local NVMe SSD Cache    |         |                 |
|             | - Raw f32 vector pages  |         |                 |
|             | - Row filter bitmaps    |         |                 |
|             +-------------------------+         |                 |
+-------------------------------------------------|-----------------+
                                                  |
                        GCS Preconditions         v
                     (ifGenerationMatch=0 / <gen>)
+-------------------------------------------------------------------+
|                   Google Cloud Storage (Source of Truth)          |
|  ns/<namespace>/head.bin          (CAS root pointer)              |
|  ns/<namespace>/wal/<id>.wal      (create-only WAL payloads)      |
|  ns/<namespace>/manifests/<e>.bin (immutable index manifests)     |
|  ns/<namespace>/extents/<id>.ext  (immutable raw row extents)     |
|  ns/<namespace>/ann/<id>.pack     (immutable RaBitQ fragments)    |
|  ns/<namespace>/filter/<id>.flt   (immutable filter bitmaps)      |
+-------------------------------------------------------------------+
```

Target hardware is GCP `c4-standard` and `c4d-standard` LSSD machines, with development and benchmarking on `c4d-standard-8-lssd` in `us-central1` (8 vCPUs on AMD EPYC Turin / Zen 5 with AVX-512 `VPOPCNTDQ`, 31 GiB RAM, and 1 bundled NVMe Local SSD partition; **our choice**; turbopuffer does not disclose its exact single-node query SKU and cites storage-dense `z3`, `I7i`, and `Lsv4` VMs for 100B-scale clusters, **confirmed turbopuffer (https://turbopuffer.com/blog/ann-v3)**).
Library benchmarks frequently hide software bottlenecks beneath apparent hardware limits.
Rust's `h2` HTTP/2 implementation suffers cross-core lock contention under parallel ranged GETs, and HTTP/3 stacks remain immature, so `tinytpuf` speaks HTTP/1.1 exclusively to GCS over pooled keep-alive connections (**our choice**; HTTP protocol details are **not disclosed by turbopuffer** in its public docs).
Similarly, `mmap` degrades sharply once working sets exceed DRAM because OS page-cache reclamation thrashes unpredictably; `tinytpuf` bypasses the OS page cache with `O_DIRECT` and `pread` on Linux behind a clean batched `PageStore` boundary (**our choice**; turbopuffer labels its NVMe tier as a direct I/O cache, **confirmed turbopuffer (https://turbopuffer.com/blog/ann-v3)**, while its exact syscall interface is **not disclosed by turbopuffer**).
We start with a small worker pool issuing aligned `pread` calls on Linux (with a portable `pread` fallback on macOS) and defer `io_uring` until hardware probes and profiles show syscall dispatch is an actual bottleneck (**our choice**).
Before building engine internals, `tinytpuf-probe` measures the true ceilings of `c4d-standard-8-lssd` for DRAM bandwidth, AVX-512 `VPOPCNTDQ` throughput, `O_DIRECT` NVMe random and sequential I/O, and GCS HTTP/1.1 ranged-GET latency and concurrency (**our choice**).

### Measured Day-0 Baselines on `c4d-standard-8-lssd`

Running `tinytpuf-probe all` on `c4d-standard-8-lssd` in `us-central1-a` (AMD EPYC 9B45 Zen 5, 8 vCPUs, 31 GiB RAM, 1 × 375 GiB Local NVMe SSD at `/mnt/lssd`, commit `bc2e5dd6588b`) against `gs://mintpuf-bench-data/datasets/cohere-wiki-en-10m/vectors.f32` (40.96 GB) and `gs://mintpuf-e2e-test` established the following physical ceilings (**our choice**):

```
Subsystem / Workload                              Measured Ceiling (c4d-standard-8-lssd)
------------------------------------------------  ------------------------------------------------
RAM (512 MiB total; 256 MiB src fits in Zen5 L3)  163.1 GB/s 1T read; 52.1 GB/s 8T read; 31.1 GB/s 8T write
RaBitQ B_q=4 scalar (1024-bit, 1T)                28.4M vec/s (35.2 ns/vec), 0 parity mismatches
RaBitQ B_q=4 AVX-512 VPOPCNTDQ (1024-bit, 1T)     451.1M vec/s (2.22 ns/vec, 15.87x speedup!)
RaBitQ B_q=4 AVX-512 VPOPCNTDQ (8 vCPUs)          622.0M vec/s (memory-bandwidth bound)
NVMe O_DIRECT 128 KiB seq read / write            681.1 MB/s read / 351.9 MB/s write
NVMe O_DIRECT 4 KiB rand read QD=1                14.5K IOPS, 0.064 ms p50 / 0.112 ms p99
NVMe O_DIRECT 4 KiB rand read QD=8                113.4K IOPS (464.5 MB/s), 0.065 ms p50 / 0.117 ms p99
NVMe O_DIRECT 4 KiB rand read QD=16 (ceiling)     166.7K IOPS (682.8 MB/s), 0.073 ms p50 / 0.238 ms p99
NVMe O_DIRECT 4 KiB rand read QD=32 / QD=64       166.5K IOPS (saturated; p99 rises to 0.43 / 0.55 ms)
NVMe O_DIRECT mixed 80/20 (16R 4K + 2W 128K)      17.4K read IOPS (0.99 ms p50 / 2.02 ms p99) + 315 MB/s W
GCS HTTP/1.1 HEAD (warm strong 1-RTT floor)       28.5 ms p50 / 51.3 ms p99
GCS HTTP/1.1 4 KiB ranged-GET (c=1 / c=32 / c=64) 118.5 ms / 99.5 ms / 98.0 ms p50 (up to 190 req/s)
GCS HTTP/1.1 1 MiB ranged-GET (c=64)              292.8 MB/s aggregate (103.9 ms p50 / 352.2 ms p99)
GCS HTTP/1.1 put_if_absent / put_if_generation    82.0 ms p50 / 75.5 ms p50
```

Three immediate engineering consequences follow from these counters.
First, single-thread AVX-512 `VPOPCNTDQ` scans 15,000 RaBitQ vectors in ~33 microseconds (15.87x faster than scalar), so Phase 1 scoring is completely negligible relative to I/O.
Second, `O_DIRECT` + `pread` saturates the single 375 GiB Local SSD hardware ceiling at QD=16 (166.7K IOPS and 682.8 MB/s), leaving no reason to add `io_uring` prematurely; however, unthrottled background writes (315 MB/s out of 352 MB/s ceiling) inflate 4 KiB random-read p99 by ~8.5x (0.24 ms to 2.02 ms), so `PageStore` in PR 3 must pace background cache-warming and compaction writes below ~100–150 MB/s.
Third, the GCS `HEAD` p50 of 28.5 ms (p99 51.3 ms) directly anchors our warm strong latency floor, while 100 parallel cold 4 KiB ranged-GETs complete in ~100–350 ms over HTTP/1.1.

## Sans-IO Core and Irreversible Trait Boundaries

Distributed object-storage engines fail in subtle ways under concurrent CAS conflicts, dropped HTTP responses after server-side commits, stale caches, and partial compactions.
Testing those failure modes against real GCS is slow, noisy, and non-reproducible.
Therefore, all protocol, WAL, compaction, filter, and ANN state machines live in sans-IO crates that never touch wall-clock time, OS entropy, threads, or network sockets directly (**our choice**; turbopuffer's internal testing architecture is **not disclosed by turbopuffer**).

Four narrow traits define the irreversible boundary between pure engine logic and real or simulated I/O (**our choice**):

```
trait Clock: Send + Sync {
    fn now(&self) -> SimInstant;
    async fn sleep(&self, duration: Duration);
}

trait RngSource: Send + Sync {
    fn next_u64(&self) -> u64;
}

trait ObjectStore: Send + Sync {
    async fn get_range(&self, key: &ObjectKey, range: Option<ByteRange>) -> Result<(Bytes, ObjectMeta), ObjectError>;
    async fn put_if_absent(&self, key: &ObjectKey, body: Bytes) -> Result<ObjectMeta, ObjectError>;
    async fn put_if_generation(&self, key: &ObjectKey, expected: Generation, body: Bytes) -> Result<ObjectMeta, ObjectError>;
    async fn head(&self, key: &ObjectKey) -> Result<ObjectMeta, ObjectError>;
}

trait PageStore: Send + Sync {
    async fn read_pages(&self, requests: &[PageRead]) -> Result<Vec<AlignedPage>, PageError>;
    async fn put_page(&self, key: PageKey, page: AlignedPage) -> Result<(), PageError>;
}
```

`clippy.toml` bans `std::time::SystemTime::now`, `std::time::Instant::now`, `tokio::task::spawn_blocking`, and `std::collections::hash_map::RandomState` workspace-wide (**our choice**).
Only the concrete production adapters (`tinytpuf-gcs`, future `tinytpuf-storage` OS I/O backend, and `tinytpuf-probe`) locally allow those lints at the edge.
In deterministic simulation testing (`tinytpuf-dst`), a single-threaded runtime drives a paused logical `Clock`, a seeded `SimRng`, `BTreeMap`/`BTreeSet` deterministic ordering, and a fault-injecting `SimObjectStore` that models deterministic latencies, `412 PreconditionFailed`, `429 TooManyRequests`, `503 ServiceUnavailable`, and dropped responses where the mutation committed on the server before the client saw a transport error (**our choice**).
CI enforces that release builds never enable simulation features or depend on `tinytpuf-dst` (**our choice**).

## Keyspace, Addressing, and Decoupled Primary Storage

Early turbopuffer versions keyed every document and attribute by its primary ANN address `(ClusterId, LocalId)`, which caused storage amplification for multi-vector rows, cascaded full-document rewrites during SPFresh rebalancing, and constrained scans to 100–200 document cluster blocks (**confirmed turbopuffer (https://turbopuffer.com/blog/rip-vector-database)**).
turbopuffer v3 solved this by decoupling primary columnar storage from ANN and making ANN a secondary index (**confirmed turbopuffer (https://turbopuffer.com/v3)**).
`tinytpuf` adopts this decoupled model from Day 0 (**our choice**).

Every committed version of a document receives a monotonically increasing internal `RowId(u64)` assigned at compaction time (**our choice**; turbopuffer's internal row addressing in v3 is **not disclosed by turbopuffer**).
External `DocId` (`u64` or `Uuid`) maps to the currently live `RowId` via an immutable, versioned `DocId -> RowId` lookup table, and a compact Roaring bitmap `live_rows` marks every currently live `RowId` (**our choice**).
Primary data lives in immutable **Row Extents** (`extents/<extent_id>.ext`, ~64–128 MiB each) containing contiguous `RowId` ranges: a 4 KiB-aligned array of unit-normalized `1024-d f32` raw vectors (one vector is exactly `4,096` bytes, matching one NVMe page!), a compact `DocId` column, and columnar scalar tags (**our choice**).

```
External DocId (u64 | Uuid)
       |
       v  (DocIdIndex: DocId -> latest live RowId)
Internal RowId (u64) = (extent_id: u32, slot: u32)
       |
       +---> live_rows Roaring bitmap (1 bit per live RowId)
       |
       +---> Primary Row Extent (immutable GCS object, cached on NVMe)
       |       [4 KiB page per raw f32 vector | DocId col | Tag cols]
       |       NEVER rewritten when ANN clusters split, merge, or reassign!
       |
       +---> ANN Secondary Index (immutable packed RaBitQ fragments)
       |       Cluster c -> [(RowId, 128 B x_bar_b, norms, popcount)]
       |       144 B per entry (~28x smaller than raw vector + tags)
       |
       +---> Filter Secondary Index (immutable cluster counts + Roaring bitmaps)
               Cluster c -> (live_count, present_count[k], value_count[k][v])
               Tag (k, v) -> RoaringBitmap<RowId>
```

Because `RowId` encodes `(extent_id, slot)`, reading a raw 1024-d `f32` vector for exact reranking computes its exact 4 KiB page offset `raw_vectors_offset + slot * 4096` with zero extra metadata lookup (**our choice**).
Deleting or overwriting a `DocId` clears its old `RowId` bit in `live_rows` and inserts a new `RowId` in the next compacted extent.
Primary row extents are garbage-collected only when their dead-row fraction exceeds 35%, completely isolating raw-vector NVMe cache pages from ANN index rebalancing (**our choice**).

## Concurrency, WAL, and Consistency Without a Routing Layer

Any number of stateless nodes may write to, compact, and query the same namespace simultaneously with no routing layer or lease coordinator (**our choice**; turbopuffer uses object storage as its sole stateful dependency without a separate consensus plane, **confirmed turbopuffer (https://turbopuffer.com/docs/guarantees)**, while its exact manifest and CAS protocol is **not disclosed by turbopuffer**).
Correctness rests strictly on two GCS conditional-write primitives: `put_if_absent` (`ifGenerationMatch=0`) for immutable objects and `put_if_generation` (`ifGenerationMatch=<gen>`) for CAS updates to a single per-namespace root object `ns/<namespace>/head.bin` (**our choice**).

`head.bin` is a small (< 16 KiB) versioned document holding `{ manifest_epoch, manifest_key, indexed_wal_seq, latest_wal_seq, unindexed_wal_bytes, unindexed_wals: Vec<WalEntryMeta> }`, where each `WalEntryMeta` records `{ seq, wal_key, byte_len, checksum }` (**our choice**).
A writer batches concurrent requests on the local node (targeting <= 1 commit/s per namespace to respect GCS's single-object mutation ceiling, matching turbopuffer's documented <= 1 WAL entry/s group-commit rate, **confirmed turbopuffer (https://turbopuffer.com/docs/architecture)**).
The write path executes in two steps (**our choice**):

```
Writer Node (stateless)                              GCS
  |                                                   |
  | 1. PUT wal/<uuid>.wal (ifGenerationMatch=0)       |
  |-------------------------------------------------->| (immutable payload)
  |                                                   |
  | 2. GET head.bin (if not cached) -> gen G          |
  |<--------------------------------------------------|
  | 3. Check unindexed_wal_bytes + len <= 256 MiB     |
  |    (else reject with Backpressure / 429)          |
  | 4. PUT head.bin (ifGenerationMatch=G)             |
  |    append { seq = latest + 1, wal_key, len }      |
  |-------------------------------------------------->|
  |    [If 412: re-read head.bin, re-assign seq,      |
  |     retry step 4 WITHOUT re-uploading wal payload]|
  |    [If response dropped: re-read head.bin to see  |
  |     if wal_key already committed before retrying] |
```

Because the immutable WAL payload `wal/<uuid>.wal` does not bake its final `seq` into the payload, a 412 CAS conflict never re-uploads payload bytes (**our choice**).
If a transport error drops the response to step 4, the writer reads `head.bin` and checks whether `wal_key` already appears in `unindexed_wals` (or `indexed_wal_seq` moved past it) before retrying, preventing duplicate commits under dropped responses (**our choice**).
An orphaned `wal/<uuid>.wal` from a crashed writer is never referenced by `head.bin`, remains invisible to all readers, and is swept by GC after a grace period (**our choice**).

Compaction follows the exact same CAS discipline (**our choice**).
Any compactor snapshots `head.bin` at generation `G`, reads a prefix of `unindexed_wals` up to `target_seq`, writes all new immutable objects (`extents/`, `ann/`, `filter/`, and `manifests/<epoch+1>.bin`) with `ifGenerationMatch=0`, and CAS-updates `head.bin` (`ifGenerationMatch=G`).
If writers appended new WAL entries (`seq > target_seq`) during compaction, the compactor gets 412, re-reads `head.bin`, checks that `manifest_epoch` has not already advanced, preserves all `unindexed_wals` with `seq > target_seq`, and retries the `head.bin` CAS.
If another compactor already advanced `manifest_epoch`, the losing compactor aborts cleanly and leaves its unreferenced output objects for GC (**our choice**).

This single CAS root directly enforces the consistency contract.
Under strong consistency (the default), every query begins with one GCS GET of `head.bin`.
If the cached generation matches, the node fetches zero additional metadata and reads immediately from local cache.
If `head.bin` advanced, the node loads the newly referenced manifest and every entry in `unindexed_wals` up to `latest_wal_seq`, guaranteeing linearizable reads of all writes committed before the query started (**confirmed turbopuffer (https://turbopuffer.com/docs/guarantees)**).
Because `tinytpuf` has no namespace lease or routing layer, warm strong latency is honestly bounded below by 1 GCS RTT (~10–30 ms in `us-central1`) plus local warm execution (**our choice**).

Under eventual consistency, a node whose cached `head.bin` age is <= `max_staleness_seconds` (default 60 s, configurable up to 3600 s; **confirmed turbopuffer (https://turbopuffer.com/docs/query)**) executes with 0 GCS RTTs and triggers an asynchronous background refresh of `head.bin`.
If the cached `head.bin` is older than `max_staleness_seconds`, the query waits for one `head.bin` refresh to bound staleness on idle nodes (**confirmed turbopuffer (https://turbopuffer.com/docs/architecture)**).
In either case, an eventual query scans only the oldest-first prefix of `unindexed_wals` whose cumulative byte length is <= 128 MiB (**confirmed turbopuffer (https://turbopuffer.com/docs/guarantees)**).

Rather than building a second ANN index over unindexed writes, writers apply backpressure once `unindexed_wal_bytes` exceeds a hard cap (default 256 MiB; **our choice**; turbopuffer's exact backpressure threshold is **not disclosed by turbopuffer**).
Unindexed WAL entries are scanned exhaustively in RAM during query execution and merged by `DocId` recency so higher `wal_seq` overrides older indexed `RowId` entries and tombstones suppress deleted rows (**our choice**).

## Incremental Index Maintenance on Immutable GCS Objects

Maintaining an ANN index under continuous inserts, updates, and deletes on immutable object storage presents a core architectural fork: **SPFresh LIRE (`split / merge / reassign`) over immutable cluster fragments** versus **tiered immutable centroid runs (LSM-style independent IVF runs)**.
We evaluate both designs on read amplification, write amplification, and NVMe cache invalidation before committing (**our choice**; turbopuffer confirms hierarchical SPFresh-style dynamic split/merge in **https://turbopuffer.com/blog/ann-v3** and **https://turbopuffer.com/blog/native-filtering**, while its exact immutable-object compaction and rebalancing mechanics are **not disclosed by turbopuffer**).

```
Comparison under 10M x 1024-d f32 with 1% daily update/delete churn:

Dimension             Tiered Immutable Centroid Runs      Decoupled Row Extents + SPFresh LIRE Fragments
--------------------  ----------------------------------  ----------------------------------------------
Read Amplification    O(L) across L = 4..8 independent    1 centroid tree; <= F_max (4) tiny fragments
                      centroid trees; multiplies cluster  per probed cluster; constant probe count
                      probes & filtered fan-out by L.     independent of write history.

Write Amplification   O(L) global KMeans + RaBitQ         Batch WAL appends into packed delta objects;
                      rebuilds (4..8x WA); major merge    LIRE moves only 144 B (RowId + RaBitQ code),
                      rewrites tens of GBs & spikes CPU.  never 4 KiB raw vectors (~30x less WA).

NVMe Cache Churn      Major merge replaces object IDs     Surgical: only touched/split clusters (~1..2%
                      for 50..100% of corpus at once,     per epoch) change IDs; 100% of uncompacted
                      triggering cold-latency storms.     raw-vector NVMe pages stay hot.
```

Tiered centroid runs lose on every axis that matters for latency-sensitive object-storage ANN.
Probing `L` separate centroid trees multiplies cold GCS fan-out and filtered-query work by `L`, and periodic major compactions both saturate an 8-vCPU node with global KMeans rebuilds and wipe out tens of GBs of warm Local NVMe cache in one cliff.

We therefore choose **decoupled primary row extents plus SPFresh-inspired LIRE over immutable packed ANN cluster fragments** (**our choice**).
Leaf clusters target 128–200 live entries (split above `max_cluster_size = 320`, merge below `min_cluster_size = 32`; **our choice**, informed by turbopuffer's confirmed optimal cluster size of ~100–200 documents in **https://turbopuffer.com/blog/rip-vector-database**).
Leaf centroids are organized in a two-level hierarchical centroid tree with ~100x branching factor (e.g., ~640 level-1 centroids -> ~64,000 level-2 leaf centroids for 10M vectors; **confirmed turbopuffer (https://turbopuffer.com/blog/ann-v3)**).

During a compaction epoch, the compactor ingests a batch of WAL entries, writes new primary row extents, assigns each new vector to its nearest leaf cluster (without SPANN's 5.47x disk replication — see SPFresh deviations below), and writes one packed delta object `ann/<epoch>.pack` containing per-cluster append slices of `(RowId, 144 B RaBitQ entry)` (**our choice**).
Each cluster in the manifest points to a base slice plus at most `F_max = 4` delta slices; when a cluster exceeds `F_max` slices, the compactor compacts that cluster's live entries into a single slice (**our choice**).
When a cluster's live entry count exceeds `max_cluster_size`, the compactor runs LIRE `Split` (first garbage-collecting dead `RowId`s; if still oversized, running balanced 2-means clustering to emit two child clusters `A_1, A_2` and updating the parent centroid node) (**our choice**, adapted from SPFresh `arXiv:2410.14452` §3.2, §4.2.1).
When a cluster falls below `min_cluster_size`, the compactor runs LIRE `Merge` into its nearest neighbor cluster (**our choice**, adapted from SPFresh §3.2, §4.2.1).
After a split of `A_o` into `A_1, A_2`, LIRE `Reassign` applies SPFresh's exact Nearest Partition Assignment (NPA) necessary conditions (`arXiv:2410.14452` §3.3, Eqs. 1–2).
Under Condition 1, a vector `v` from `A_o` requires reassignment checking only if `D(v, A_o) <= D(v, A_i)` for both `i in {1, 2}`.
Under Condition 2, a vector `v` from one of the `R` nearest neighbor clusters `B` of `A_o` (bounded at `R = 32..64`) requires checking only if `D(v, A_i) <= D(v, A_o)` for at least one `i in {1, 2}`.
Because `tinytpuf` moves only 144 B secondary-index entries rather than 4 KiB raw vectors, and because the compactor batches splits across an epoch and evaluates candidate conditions using cached local NVMe raw vectors, LIRE stays bounded in I/O and leaves ~98–99% of ANN fragments and 100% of raw-vector NVMe pages warm across compactions (**our choice**).

### Deviations from SPFresh (`arXiv:2410.14452`)

SPFresh stores raw vectors inside posting lists (`<vec_id, ver, raw_vec>`), whereas `tinytpuf` keeps raw vectors in immutable primary `RowId` extents and stores only `(RowId, RaBitQ code, scalar metadata)` in ANN clusters, cutting rebalance write amplification by ~28x (**our choice**).

SPFresh routes centroids with an in-memory SPTAG graph (KMeans tree + RNG) and replicates boundary vectors across an average of 5.47 postings (`evaluation.tex` §5.2.2).
`tinytpuf` replaces SPTAG and multi-replica posting assignment with a hierarchical centroid tree (~100x fanout, matching turbopuffer ANN v3) and single-assignment (`1x` replication) paired with wider RaBitQ probing, avoiding 5.47x storage bloat and multi-replica deduplication overhead (**our choice**; single versus multi-replica assignment in turbopuffer v3 is **not disclosed by turbopuffer**).

SPFresh performs in-place block-level CoW `APPEND` on raw NVMe through an SPDK `Block Controller` backed by an in-memory 40 B/posting `Block Mapping` and 1-byte `version map`.
`tinytpuf` replaces mutable NVMe blocks and posting locks with immutable GCS objects, a global `live_rows` Roaring bitmap, and CAS manifest snapshots for lock-free multi-node reads (**our choice**).

SPFresh appends synchronously on foreground inserts using a 2:1 foreground-to-background thread pipeline.
`tinytpuf` commits writes to the immutable WAL and runs LIRE in micro-batched compaction epochs so GCS object creation and neighbor scans amortize across thousands of writes (**our choice**).

## RaBitQ 1-Bit Quantization and Dynamic Vector Rescoring

With 40.96 GB of raw 1024-d `f32` vectors exceeding the 31 GiB RAM of `c4d-standard-8-lssd`, reading full-precision vectors for all ~10,000–15,000 probed candidates from NVMe or GCS would saturate I/O.
RaBitQ (`arXiv:2405.12497`) compresses each `D`-dimensional vector to a `D`-bit binary code (`128 B` for `D = 1024`, a 32x reduction vs `f32`) while providing an unbiased inner-product estimator and an analytical error bound (`arXiv:2405.12497` §3.2, Theorem 3.2; **confirmed turbopuffer (https://turbopuffer.com/blog/ann-v3)** and **https://turbopuffer.com/blog/dynamic-vector-rescoring**).

On ingest, every raw vector `o_r` is normalized to unit L2 length (`‖o_r‖ = 1`), so cosine distance `1 − ⟨o_r, q_r⟩` equals `0.5 * ‖o_r − q_r‖²` (**our choice**).
Inside cluster centroid `c`, RaBitQ centers and normalizes the residual: `o = (o_r − c) / ‖o_r − c‖` and `q = (q_r − c) / ‖q_r − c‖` (`arXiv:2405.12497` §3.1.1).
Using the exact squared-L2 identity (Eq. 2 of `2405.12497`):

```
‖o_r − q_r‖² = ‖o_r − c‖² + ‖q_r − c‖² − 2 · ‖o_r − c‖ · ‖q_r − c‖ · ⟨o, q⟩
```

Applying an orthogonal transform `P` (`P⁻¹ = Pᵀ`), the binary code `x̄_b in {0, 1}ᴰ` records the sign of each coordinate of `P⁻¹ o` (`x̄_b[i] = 1` iff `(P⁻¹ o)[i] >= 0`), representing the unit codeword `x̄ = (2 x̄_b − 1_D) / √D` and rotated vector `ō = P x̄` (`2405.12497` §3.1.3).
At index time, each ANN entry stores `x̄_b` (128 bytes for 1024 bits), `row_id` (8 bytes), `norm_o = ‖o_r − c‖` (`f32`, 4 bytes), `dot_o = ⟨ō, o⟩` (`f32`, 4 bytes), and `popcount(x̄_b)` (`u16`, 2 bytes), padded to 152 or 160 bytes for SIMD alignment (**our choice**; exact turbopuffer byte packing is **not disclosed by turbopuffer**, and exact struct layout remains free to evolve in PR 6).

At query time, because `P⁻¹(q_r − c) = P⁻¹ q_r − P⁻¹ c`, we apply `P⁻¹` to `q_r` once per query rather than once per probed cluster, and pre-store rotated centroids `c' = P⁻¹ c` (**our choice**).
For each probed cluster, we form `q' = (P⁻¹ q_r − c') / ‖q_r − c‖` and apply RaBitQ's randomized uniform `B_q = 4`-bit scalar quantization (`2405.12497` §3.3.1, Eq. 16): `Δ = (v_r − v_l) / 15`, `q̄_u[i] = floor((q'[i] − v_l) / Δ + u_i)` with `u_i ~ Uniform[0, 1]` drawn from `RngSource`.
Decomposing `q̄_u` into 4 bit-planes `q̄_u^{(0..3)}` yields the exact algebraic inner product (Eqs. 17–18 of `2405.12497`):

```
⟨x̄_b, q̄_u⟩ = Σ_{j=0..3} 2^j · popcount(x̄_b & q̄_u^{(j)})

⟨x̄, q̄⟩ = (2 Δ / √D) · ⟨x̄_b, q̄_u⟩ + (2 v_l / √D) · popcount(x̄_b)
         − (Δ / √D) · Σ q̄_u[i] − √D · v_l

est_ip = ⟨x̄, q̄⟩ / ⟨ō, o⟩
err_ip = √((1 − ⟨ō, o⟩²) / ⟨ō, o⟩²) · (ε_0 / √(D − 1))

dist_lb² = ‖o_r − c‖² + ‖q_r − c‖² − 2 · ‖o_r − c‖ · ‖q_r − c‖ · (est_ip + err_ip)
dist_ub² = ‖o_r − c‖² + ‖q_r − c‖² − 2 · ‖o_r − c‖ · ‖q_r − c‖ · (est_ip − err_ip)
```

By Theorem 3.2 (`2405.12497` §3.2.2), the true unit inner product `⟨o, q⟩` lies within `[est_ip − err_ip, est_ip + err_ip]` with probability >= `1 − 2 exp(−c_0 ε_0²)` (paper default `ε_0 = 1.9`).
On x86_64 with `avx512vpopcntdq` (detected at runtime via `is_x86_feature_detected!`), each 1024-bit code is two 512-bit ZMM registers, so `⟨x̄_b, q̄_u⟩` executes in 8 `VPANDQ` + 8 `VPOPCNTDQ` instructions (**confirmed turbopuffer (https://turbopuffer.com/blog/ann-v3)**).
A bit-exact scalar reference implementation runs on macOS and non-AVX-512 CPUs and serves as the property-test oracle for SIMD parity (**our choice**).

Dynamic vector rescoring eliminates fixed `k * c` overfetching (**confirmed turbopuffer (https://turbopuffer.com/blog/dynamic-vector-rescoring)**; exact `ε_0` tuning and bound-violation monitoring are **not disclosed by turbopuffer**).
In Phase 1 (RAM, zero per-candidate heap allocation), the query scans probed cluster RaBitQ codes using reusable scratch buffers, computes `[dist_lb², dist_ub²]`, tracks the `k`-th smallest `dist_ub²` seen so far as `global_worst_case`, discards any candidate with `dist_lb² > global_worst_case`, and retains surviving `(dist_lb², RowId)` pairs.
In Phase 2 (batched NVMe or GCS scatter-gather with MAXSCORE continuous pruning), the query sorts surviving candidates by `dist_lb²` ascending, fetches raw 4 KiB vectors in concurrent batches of 16–32 to saturate NVMe queue depth or parallel HTTP/1.1 GCS connections, computes exact cosine distance `1 − ⟨o_r, q_r⟩`, tightens `global_worst_case` to the exact `k`-th best distance found, and stops as soon as the next candidate satisfies `dist_lb² > global_worst_case`.
`tinytpuf` instruments the empirical bound-violation rate (the fraction of true top-`k` results whose exact squared distance falls outside `[dist_lb², dist_ub²]`) so `ε_0` is calibrated against measured recall rather than guessed (**our choice**).

### Deviations from RaBitQ (`arXiv:2405.12497`)

RaBitQ constructs a dense `D x D` Haar-random orthogonal matrix `P` via Gaussian sampling and Gram-Schmidt orthonormalization (`2405.12497` §3.1.2, App. B.3), requiring 4 MB storage and `O(D²)` query rotation work.
`tinytpuf` uses a 3-stage Randomized Walsh-Hadamard Transform (`H D_3 H D_2 H D_1` with random `±1` diagonal sign masks, requiring 384 B storage and `3 D log2 D` ops, zero-padding dimensions that are not powers of 2 to the next power of 2 >= 64) and verifies empirically that `E[⟨ō, o⟩] ≈ 0.798`, per-bit entropy exceeds 99.9%, and bound-violation rates match dense `P` (**our choice**).

RaBitQ targets squared L2 directly (`2405.12497` §3.1.1) and delegates cosine and inner product to footnote 9.
`tinytpuf` normalizes ingested vectors to unit length and reduces cosine distance to `0.5 * ‖o_r − q_r‖²` while preserving cluster-centroid centering (**our choice**).

RaBitQ benchmarks AVX2 `PQx4fs` LUT shuffles and AVX2 scalar popcount (`2405.12497` §3.3.2, §5.1).
`tinytpuf` implements bit-serial `B_q = 4` using AVX-512 `VPOPCNTDQ` on Zen 5 plus a bit-exact scalar reference (**our choice**, informed by **https://turbopuffer.com/blog/ann-v3**).

RaBitQ Algorithm 2 fetches raw vectors synchronously one by one from RAM inside the cluster loop (`pseudocode/query.tex`).
Because `tinytpuf` stores raw vectors on NVMe and GCS, Phase 1 finishes all RAM RaBitQ scans first and Phase 2 issues concurrent batched 4 KiB reads with MAXSCORE early termination (**our choice**, matching **https://turbopuffer.com/blog/dynamic-vector-rescoring**).

## Native Filtering with Negation and Missing-Tag Predicates

Supporting `Not` and `Missing` predicates alongside `Eq`, `In`, `And`, and `Or` breaks naive cluster-level presence bitmaps (**our choice**; turbopuffer v2 used downsampled cluster-level presence bitmaps, **confirmed turbopuffer (https://turbopuffer.com/blog/native-filtering)**, while v3's cluster-pruning representation under secondary-index ANN is **not disclosed by turbopuffer**).
A presence bitmap tells the planner that cluster `c` contains at least one document with `lang = "en"`, which suffices to prune `Eq("lang", "en")` when absent, but cannot prove that every document in `c` has `lang = "en"` in order to prune `Not(Eq("lang", "en"))` or `Missing("lang")`.

`tinytpuf` solves this with **exact per-cluster count summaries evaluated in three-valued logic (`All | Some | None`)** (**our choice**).
For each leaf cluster `c`, the filter summary stores `live_doc_count: u32`, and for each tag key `k` present in `c`, `present_count[k]: u32` plus `value_counts[k][v]: u32` (for every distinct value `v` occurring in `c`).
Because a leaf cluster contains only ~128–200 documents, these per-cluster maps are tiny and stay resident in RAM alongside centroids.

Every filter node evaluates against a cluster summary `S(c)` in three-valued logic (**our choice**).
`Eq(k, v)` returns `All` when `live > 0 && count(k, v) == live`, `None` when `count(k, v) == 0`, and `Some` otherwise.
`In(k, V)` sums `total = sum_{v in dedup(V)} count(k, v)` and returns `All` when `live > 0 && total == live`, `None` when `total == 0`, and `Some` otherwise.
`Missing(k)` returns `All` when `live > 0 && present(k) == 0`, `None` when `present(k) == live`, and `Some` otherwise.
`Not(e)` maps `All` to `None`, `None` to `All`, and `Some` to `Some`.
`And(a, b)` returns `None` if either operand is `None`, `All` if both are `All`, and `Some` otherwise, while `Or(a, b)` returns `All` if either operand is `All`, `None` if both are `None`, and `Some` otherwise.

This three-valued algebra is sound under arbitrary nesting: if `eval(filter, S(c)) == None`, zero live documents in cluster `c` match the filter, so pruning `c` introduces zero false negatives (**our choice**).
If `eval(filter, S(c)) == All`, every live document in `c` matches, so the query skips row-level bitmap intersections for `c`.
Only clusters returning `Some` check row-level compressed Roaring bitmaps (`Tag(k, v) -> RoaringBitmap<RowId>` and `Present(k) -> RoaringBitmap<RowId>`, stored in `filter/<id>.flt` and cached on NVMe/RAM).

For filtered ANN queries, the planner evaluates row-level bitmaps when selective predicates are present; if total matching live rows <= `knn_fallback_threshold` (default 2,000 rows, tunable), it switches automatically to exact filtered `kNN` over the matching `RowId`s (**our choice**; turbopuffer's fallback threshold is **not disclosed by turbopuffer**).
Explicit `mode = ExactKnn` always scans all filter-matching live rows in primary extents and unindexed WAL entries, returning 100% exact top-`k` cosine results (**confirmed turbopuffer (https://turbopuffer.com/docs/query)**).

## Query Read Path (Warm Eventual, Warm Strong, Cold)

The read path unifies unfiltered ANN, filtered ANN, exact `kNN`, and unindexed WAL merging without duplicating query code (**our choice**):

```
Query(vec, filter, top_k, mode, consistency)
  |
  +---> [Strong]   GET head.bin (1 GCS RTT; 0 extra fetch if gen unchanged)
  +---> [Eventual] Reuse cached head.bin if age <= max_staleness_seconds
  |                (0 GCS RTT; async refresh), else 1 GCS RTT.
  |                Cap unindexed WAL slice to oldest-first <= 128 MiB.
  |
  +---> Snapshot(manifest_epoch, wal_prefix)
          |
          +---> (A) Exhaustive scan of unindexed WAL prefix (RAM)
          |         -> latest DocId tombstones + WAL candidates matching filter
          |
          +---> (B) Indexed search on manifest_epoch:
                    1. Evaluate cluster filter summary -> 3-valued mask per cluster
                       (prune all None clusters; check selective kNN fallback)
                    2. Level-1 -> Level-2 centroid search over non-None clusters
                       -> top N_probe clusters
                    3. Phase 1 (RAM): VPOPCNTDQ RaBitQ scan of probed clusters'
                       live, filter-matching entries -> [dist_lb², dist_ub²]
                       pruned against running global_worst_case
                    4. Phase 2 (PageStore -> NVMe / GCS): batched 4 KiB raw-vector
                       reads in dist_lb² order with MAXSCORE continuous pruning
          |
          +---> Merge (A) and (B): suppress any indexed DocId superseded or
                deleted in WAL prefix; return exact top_k sorted by cosine dist.
```

On a cold query (empty RAM and NVMe cache), parallel I/O keeps GCS round-trips to 4 RTTs (**confirmed turbopuffer (https://turbopuffer.com/docs/architecture)**).
RTT 1 fetches `head.bin` to discover `manifest_key` and `unindexed_wals`.
RTT 2 fetches the manifest, upper centroids, cluster filter summaries, and unindexed WAL prefix in parallel.
RTT 3 issues parallel ranged GETs for the probed leaf clusters' RaBitQ code packs (~2 MB total for 100 clusters rather than 60 MB of raw vectors) alongside row-level filter bitmaps for `Some` clusters.
RTT 4 issues parallel ranged GETs for only the ~40–100 surviving 4 KiB raw vectors after dynamic rescoring (~200–400 KB total).
Separating compact RaBitQ codes from 4 KiB primary row extents cuts cold-query GCS transfer volume by >100x compared to fetching full raw clusters (**our choice**).

## Capacity, Latency, and Scaling Budgets (10M, 50M, and 100M)

All calculations below assume `1024-d f32` cosine vectors (4,096 B/vector raw), ~150 vectors per leaf cluster, ~152 B/vector RaBitQ entry (128 B code + 24 B metadata/alignment), and `top_k = 10` at >90% recall (**our choice**).
`c4d-standard-8-lssd` provides 8 vCPUs, 31 GiB RAM (~26 GiB usable for engine), and 1 NVMe Local SSD partition (exact formatted capacity and bandwidth are recorded by `tinytpuf-probe` in PR 2).

```
Corpus Scale (1024-d f32)         10M Vectors        50M Vectors         100M Vectors
-------------------------------   ----------------   -----------------   ------------------
Raw f32 vectors (NVMe + GCS)      40.96 GB           204.80 GB           409.60 GB
RaBitQ 1-bit codes + meta (RAM)   1.52 GB            7.60 GB             15.20 GB
Leaf centroids (~150 vec/cl)      66.7K clusters     333K clusters       667K clusters
  - f32 centroids                 273 MB             1.36 GB             2.73 GB
  - f16 / 1-bit option            137 MB / 8.5 MB    683 MB / 43 MB      1.37 GB / 85 MB
Upper centroids (~100x fanout)    ~667 (2.7 MB)      ~3.3K (13.6 MB)     ~6.7K (27.3 MB)
Live bitmap + DocId index         ~200 MB            ~1.0 GB             ~2.0 GB
Filter cluster counts + hot bmps  ~150 MB            ~750 MB             ~1.5 GB
Unindexed WAL buffer (<=256 MiB)  256 MB             256 MB              256 MB
-------------------------------   ----------------   -----------------   ------------------
Total Warm RAM (excl. raw cache)  ~2.4 GB            ~11.0 GB            ~21.7 GB (f32 c.)
                                                                         ~20.3 GB (f16 c.)
Total Local NVMe Footprint        ~45 GB             ~220 GB             ~440 GB
Fits on c4d-standard-8-lssd?      Yes (wide margin;  Yes in RAM; fits    RAM tight (22/26G);
                                  >23 GB raw cache)  NVMe if >=375 GiB   needs >=64 GB RAM
                                                                         & >=750 GB NVMe
                                                                         (e.g. c4d-16-lssd)
```

For the 10M × 1024-d `f32` Cohere Wikipedia benchmark (`gs://mintpuf-bench-data/datasets/cohere-wiki-en-10m`, `top_k = 10`, 8 QPS steady load), napkin math sets clear latency expectations across all three regimes.
In warm eventual mode, probing ~64–100 clusters scans ~10,000–15,000 RaBitQ entries (~2.3 MB in RAM, <0.5 ms with `VPOPCNTDQ`), and dynamic rescoring fetches ~40–100 raw 4 KiB vectors from Local NVMe (~1–3 ms at QD 16–32).
Total warm eventual latency therefore targets < 8 ms p50 and < 20 ms p99 at >90% recall, comparing favorably against turbopuffer's published homepage warm numbers (14 ms p50 and 27 ms p99 on 10M × 768-d `f16`; **confirmed turbopuffer (https://turbopuffer.com/docs/architecture)**) and turbopuffer v3's 10M × 1024-d Cohere Wikipedia benchmark (20 ms hot p90 at 8 QPS; **confirmed turbopuffer (https://turbopuffer.com/v3)**).
In warm strong mode, adding 1 GCS `head.bin` RTT (~10–30 ms in `us-central1`, measured directly by `tinytpuf-probe`) gives an honest floor of ~20–40 ms p50 and ~50–80 ms p99 because `tinytpuf` has no namespace lease or routing layer (**our choice**).
In cold mode, 4 parallel GCS RTTs transferring ~2–4 MB total target < 800 ms p50 and < 1,500 ms p99 at >90% recall, compared against turbopuffer's homepage cold numbers (874 ms p50 and 1,686 ms p99 on 10M × 768-d `f16`; **confirmed turbopuffer (https://turbopuffer.com/docs/architecture)**) and v3's 1,255 ms cold p90 on 10M × 1024-d Cohere Wikipedia (**confirmed turbopuffer (https://turbopuffer.com/v3)**).

Scaling to 50M and 100M vectors on a single node requires three architectural adjustments once raw vectors exceed ~300 GB or RAM approaches 26 GiB.
First, 100M raw `f32` vectors occupy 409.6 GB, which exceeds a single 375 GiB Local SSD partition and requires a larger node such as `c4d-standard-16-lssd` with >= 64 GiB RAM and >= 750 GiB–1 TiB Local NVMe.
Second, level-2 leaf centroids move to `f16` (1.37 GB) or 1-bit quantized codes (85 MB) in RAM with exact centroids on NVMe, keeping upper centroid routing inside L3 cache.
Third, RaBitQ codes (15.2 GB at 100M) stay pinned in RAM while raw 4 KiB rerank vectors stream from NVMe; probing ~300–500 clusters (~60K codes = 9 MB) takes ~2 ms CPU with `VPOPCNTDQ` and ~100–250 NVMe 4 KiB reads (~3–5 ms), preserving < 15 ms warm eventual latency on a single node (**our choice**).

## Deterministic Simulation Oracle Plan

Future PRs extend `tinytpuf-dst` with a full ANN simulation oracle that strictly separates hard invariants (zero tolerance, where any violation fails the seed immediately) from statistical recall checks (**our choice**).
Hard invariants cover six properties: liveness and convergence under injected `412`, `429`, `503`, and dropped responses; atomicity and at-most-one live version per `DocId` across WAL, extents, and ANN clusters with zero duplicates or resurrected deletes; exactness of returned cosine distances within floating-point epsilon of stored raw vectors; filter soundness under arbitrary `Eq`, `In`, `Missing`, `Not`, `And`, and `Or` trees with zero false negatives in three-valued cluster pruning; 100% exactness of `ExactKnn` mode against a live brute-force reference; and strict consistency visibility where strong queries see every commit preceding query start while eventual queries see a valid historical snapshot plus at most the oldest-first 128 MiB unindexed WAL prefix within `max_staleness_seconds`.
Statistical checks run alongside the hard oracle to measure recall@10 against live brute-force ground truth across steady-state, post-split/merge churn, and filtered workloads, and to track empirical RaBitQ bound-violation rates against `ε_0`.

## Invariant Checklist

| ID | Invariant | Enforced By |
|---|---|---|
| I1 | All core state transitions are deterministic given `(seed, Clock, ObjectStore, PageStore)` | `clippy.toml` bans wall-clock, `RandomState`, `spawn_blocking`; DST repeatability tests |
| I2 | Release builds never enable simulation features or depend on `tinytpuf-dst` | GitHub Actions CI release metadata gate |
| I3 | No partial or duplicate WAL commits under concurrent writers, 412, 429, 503, or dropped responses | `put_if_absent` payloads + `head.bin` `put_if_generation` CAS + `wal_key` idempotency re-read |
| I4 | `unindexed_wal_bytes` never exceeds the configured backpressure cap on committed `head.bin` | Atomic check before `head.bin` CAS commit |
| I5 | Strong reads observe all writes committed before query start; eventual reads scan <= oldest-first 128 MiB WAL and bound idle staleness | `head.bin` generation check (1 RTT strong) + `max_staleness_seconds` and 128 MiB prefix slicing |
| I6 | Every `DocId` has at most one live `RowId`; deletes and overwrites never resurrect | `live_rows` Roaring bitmap + `wal_seq` precedence on merge |
| I7 | Primary raw-vector extents are immutable and unaffected by ANN cluster splits, merges, or reassignments | Decoupled `RowId` addressing + secondary ANN index |
| I8 | AVX-512 `VPOPCNTDQ` kernel produces bit-identical scores to the scalar reference | Property tests under runtime CPU feature dispatch |
| I9 | Query hot path performs zero per-candidate heap allocations | Reusable query scratch buffers + allocation-counting tests |
| I10 | Three-valued cluster filter pruning (`All / Some / None`) has zero false negatives for `Eq / In / Missing / Not / And / Or` | Exhaustive DST filter oracle against brute-force evaluation |
| I11 | Every optimization claim is grounded in measured hardware ceilings and physical counters (`gcs_requests`, `nvme_ios`, `cache_hit_ratio`, bytes scanned) | `tinytpuf-probe` baselines + per-release JSONL verification runner |

## PR-by-PR Roadmap

Each PR is sized to be human-reviewable in one sitting (~300–1,200 LOC excluding tests) and updates `tinytpuf-dst` and `.vscode/launch.json` in lockstep (**our choice**).

| PR | Scope | Key Deliverable and Verification |
|---|---|---|
| **0a** | Design doc, workspace, rules, lean CI | `docs/src/design.md` (`mdbook build`), `Cargo.toml`, `clippy.toml`, `AGENTS.md`, GitHub Actions CI |
| **PR 1 (0b)** | Sans-IO runtime boundary, `ObjectStore`, GCS HTTP/1.1 client, `tinytpuf-dst` foundation | `tinytpuf-core`, `tinytpuf-gcs`, `tinytpuf-dst`; seeded DST proofs of create-only PUTs and CAS retry/re-read under faults |
| **PR 2 (0c)** | Ephemeral `c4d-standard-8-lssd` scripts, hardware probes, lightweight observability, VS Code debugging | `scripts/vm/*`, `tinytpuf-probe` (RAM, `VPOPCNTDQ`, `O_DIRECT` NVMe, GCS HTTP/1.1), JSONL runner, `.vscode/launch.json` |
| **PR 3** | `PageStore` + RAM/NVMe direct I/O tiered cache | Aligned `O_DIRECT` + `pread` (Linux) + macOS fallback, admission/eviction, NVMe cache hit-ratio tests |
| **PR 4** | WAL, `head.bin` CAS state machine, backpressure, strong/eventual snapshot visibility | Multi-node concurrent writer/reader DST verifying I3, I4, I5 under 412/429/503/dropped responses |
| **PR 5** | Primary Row Extents, `DocId` index, `live_rows` bitmap, exact `kNN` | End-to-end write -> compact -> exact `kNN` path; DST oracle for I6, I7, and exact distances |
| **PR 6** | RaBitQ 1-bit quantization, 3-stage RHT, `VPOPCNTDQ` + scalar reference, dynamic rescoring | Bit-exact SIMD parity property tests (I8), zero-alloc hot path (I9), `ε_0` bound-violation calibration on Cohere 100k/1M |
| **PR 7** | Hierarchical centroid index + immutable packed ANN fragments + unfiltered ANN query | Cold and warm unfiltered ANN on 1M and 10M Cohere Wiki; verify recall@10 >90% and latency vs napkin math |
| **PR 8** | SPFresh LIRE (`Split`, `Merge`, `Reassign`) compactor + extent GC | Continuous churn DST (1% updates/deletes) verifying recall stability, NPA convergence, and low NVMe cache churn |
| **PR 9** | Scalar tags, 3-valued cluster pruning (`Eq/In/Missing/Not/And/Or`), Roaring filter index, selective `kNN` fallback | Exhaustive DST filter soundness oracle (I10) + filtered ANN benchmarks across 0.1%–50% selectivity |
| **PR 10** | Minimal HTTP/1.1 JSON server + full 10M Cohere Wiki benchmark suite & tuning | End-to-end 10M warm eventual, warm strong, cold, filtered, and churn benchmarks on `c4d-standard-8-lssd` |
