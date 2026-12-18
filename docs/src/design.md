# Serving 1 Billion f32 Vectors: Napkin Math

## Problem Statement

I want to serve nearest-neighbor search over 1 billion (`10^9`) 1024-dimensional `f32` vectors at 90–95%+ `recall@10` and `1K–10K QPS`.
One vector is `4 KiB`, so the corpus is `4 TB`.

Let's walk through six architectures in order, each forced by the wall the previous one hits.

## Napkin Math

All rounded numbers come from [napkin-math](https://github.com/sirupsen/napkin-math), cross-checked against [ANN v3](https://turbopuffer.com/blog/ann-v3), [Dynamic Vector Rescoring](https://turbopuffer.com/blog/dynamic-vector-rescoring), and Terence Z. Liu's [ANN v3 case study](https://terencezl.github.io/blog/2026/02/03/case-study-turbopuffer-ann-v3/).

| Tier | Latency | Throughput | Storage | Request fee |
|---|---|---|---|---|
| L3 cache | 50 ns | 600 GB/s | included | $0 |
| DRAM | 100 ns | 200 GB/s | $2.50/GB/mo | $0 |
| Local NVMe | 150 µs | 5 GB/s | $0.05/GB/mo | $0 |
| Object storage | 100 ms | 2 GB/s | $0.02/GB/mo | $0.40/1M GETs |

We use `1 month ≈ 2.6 × 10^6 s`, a stateless compute node at `~$2,000/mo` (`48 vCPU`, `$0.00074/s`), and a storage-dense NVMe node at `~$800/mo` (`8 vCPU`, `64 GiB` RAM, `4.8 TB` NVMe) or `~$2,500/mo` (`32 vCPU`, `256 GiB` RAM, `>= 5 TB` NVMe).
(Compute in the same region as object storage pays `$0/GB` transfer; cross-region adds `$0.02/GB`.)
A 1024-d `f32` dot product runs `2,048` FLOPs over `4,096` bytes (`0.5 FLOPs/byte`), far below a CPU's `~10–40 FLOPs/byte` ridge point, so uncompressed vector search is bandwidth-bound at every tier.
We compare the uncached and unindexed baselines at `1 QPS` (`2.6M` queries/mo), then size the viable designs for our `1K–10K QPS` target.

## Case 1: Exact Search from Object Storage

Store the `4 TB` raw vectors in object storage with no index and no cache, streaming all `4 TB` in `8 MiB` ranged GETs (`500K` GETs) per query for 100% recall.

One node at `2 GB/s` takes `2,000 s` (33 minutes) per query (`0.0005 QPS`).
To reach `1 QPS` (`2.6M` queries/mo), we need `2,000` VMs at `$2,000/mo` (`$4M/mo`), `500K` GETs/query cost `$520K/mo`, and idle storage is `$80/mo` — **`$4.52M/mo`** total!

## Case 2: Exact Search with Tiered Caching

Adding DRAM and local NVMe caches in front of object storage helps, though exact search limits how effective caching can be.
Because every query scans 100% of the `4 TB` corpus, any cache smaller than `4 TB` thrashes with a 0% hit rate.
To avoid thrashing, the entire corpus must fit in the cache tier:

- **Local NVMe:** A single `4.8 TB` node (`$800/mo`) reads at `5 GB/s`, taking `800 s` (`~13` minutes) per query.
  Sustaining `1 QPS` requires `800` nodes at **`$640K/mo`**.
- **DRAM:** Roughly `21` nodes with `192 GiB` of RAM (`~$25K/mo`) deliver `~4 TB/s` of aggregate bandwidth.
  That `40x` bandwidth advantage over NVMe brings latency down to `~1 s` at `1 QPS` and cuts costs by `25x`, since we no longer need `800` replicas.

While this is `180x` cheaper than Case 1, spending **`$25K/mo`** (`$300K/yr`) for `1 QPS` at `1 s` latency is hard to justify for a secondary search feature, especially when a primary relational database handles thousands of QPS for a fraction of that cost.
Reducing this further requires an index.

## Why Cluster Indexes Fit Object Storage

Approximate Nearest Neighbor (ANN) indexes trade 5–10% recall to inspect a tiny slice of the vectors.
Graph indexes (HNSW, DiskANN) shine in DRAM and NVMe, but break on object storage: walking a `1B`-node graph takes `~50` sequential dependent hops, or `~5 s` of pure `100 ms` RTTs.

Cluster indexes (IVF, [SPFresh](https://arxiv.org/abs/2410.14452)) pack nearby vectors into contiguous `~100`-vector (`400 KB`) leaves.
`1B` vectors create `10M` leaf centroids (`40 GB` in `f32`), still too big to scan flat.
Nesting centroids with a `~100x` branching factor ([ANN v3](https://turbopuffer.com/blog/ann-v3)) fixes this:

```
L1  1K centroids         (4 MB)    probe all    ->   4 MB (  1 GET)
L2  100K centroids       (400 MB)  probe 100    ->  40 MB (100 GETs)
L3  10M centroids        (40 GB)   probe 500    -> 200 MB (500 GETs)
L4  1B vecs              (4 TB)    probe 500    -> 200 MB (500 GETs)
```

Cold queries take at most **4 parallel RTTs**, centroids add only `~1%` storage (`40.4 GB`), and probing `500` leaf clusters (`50,000` vectors = `0.005%` of the corpus) cuts reads per query from `4 TB` to `444 MB` (`9,000x` less).

## Case 3: Hierarchical ANN from Object Storage

Traverse all four levels directly on object storage via parallel `400 KB` ranged GETs (one `100`-vector cluster per GET) with no cache.

Four `100 ms` RTTs plus `444 MB` at `2 GB/s` take `~650 ms` per query.
At `1 QPS` (`2.6M` queries/mo), `1` node costs `$2,000/mo`, `1,101` GETs/query cost `$1.14K/mo`, and idle storage is `$81/mo` — **`~$3.2K/mo`** total, `8x` cheaper than Case 2's `$25K/mo` DRAM at lower latency.
At our `1K–10K QPS` target, this is still unaffordable.

## Case 4: Hierarchical ANN with Tiered Caching

Pin L1–L3 centroids (`40.4 GB`) in DRAM and cache the `4 TB` of L4 vectors on Local NVMe inside one `64 GiB / 4.8 TB` node (`$800/mo`), keeping object storage (`$81/mo`) as the source of truth.

Warm queries scan `244 MB` in DRAM (`~1 ms`) and read `200 MB` of leaf clusters from NVMe at `5 GB/s`, dropping latency to **`~40 ms`**.
One node covers up to `25 QPS` (`~$900/mo`), still too expensive at our `1K–10K QPS` target.

NVMe bandwidth is the wall: every query drags `200 MB` of full `f32` vectors off disk just to keep `10` winners and discard `49,990` losers.

## Case 5: Hierarchical ANN + 1-Bit Quantization from Object Storage

1-bit [RaBitQ](https://arxiv.org/abs/2405.12497) shrinks each `4 KiB` vector to `~150 B` (`128 B` bits + metadata, `~27x` smaller) with a confidence bound so [Dynamic Vector Rescoring](https://turbopuffer.com/blog/dynamic-vector-rescoring) fetches full `4 KiB` vectors for only `~100` survivors (`< 0.2%`).
All four quantized levels total `152 GB` (`150 KB`, `15 MB`, `1.5 GB`, `150 GB`) alongside the `4 TB` raw vectors (`$83/mo`).

On uncached object storage, transfer drops `26x` (`444 MB -> 17 MB`), yet latency barely moves (`~550 ms` across five `100 ms` RTTs — four quantized levels plus one rerank round trip).
At `1 QPS`, `1` node costs `$2,000/mo`, `1,201` GETs/query cost `$1.25K/mo`, and idle storage is `$83/mo` — **`~$3.3K/mo`**, virtually unchanged from Case 3 because GET fees and RTTs dominate small reads.
At `1K–10K QPS`, GET fees alone still explode to `$1.25M–$12.5M/mo`; quantization pays off only with tiered caching.

## Case 6: Hierarchical ANN + 1-Bit Quantization + Tiered Caching

Now every level lands on the tier built for its size, and Terence's [case study](https://terencezl.github.io/blog/2026/02/03/case-study-turbopuffer-ann-v3/) exposes a key choice on where to put the `150 GB` of L4 RaBitQ codes.

Pinning all `150 GB` of L4 codes in DRAM (as [ANN v3](https://turbopuffer.com/blog/ann-v3) does) forces a `256 GiB` RAM node (`$2,500/mo`) and leaves the `4 TB` NVMe SSD 99% idle on `400 KB/query` of rerank reads.
Instead, keep L1–L3 centroids (`1.5 GB`) in DRAM and put the `150 GB` of L4 codes on Local NVMe next to the `4 TB` raw vectors:

```
L3 Cache (~200 MiB) : L1 (150 KB) + L2 (15 MB)             -> 600 GB/s
DRAM     (1.5 GB)   : L3 quantized leaf centroids          -> 200 GB/s
NVMe SSD (4.15 TB)  : L4 RaBitQ codes (7.5 MB/q) +         -> 5 GB/s
                      4 TB raw f32 rerank (0.4 MB/q)       -> ~600 QPS/node
Object Storage      : 4.15 TB source of truth ($83/mo)     -> 0 GETs warm
```

Each warm query reads `7.5 MB` of L4 codes (`500 × 15 KB`) plus `0.4 MB` of raw rerank vectors (`100 × 4 KiB`) = **`7.9 MB`** from NVMe (`25x` less than Case 4).
At `5 GB/s` NVMe that takes `~1.6 ms` (`~600 QPS` per node), while AVX-512 `VPOPCNTDQ` scores `100K` codes in `~0.2 ms` on one core, bringing warm latency to **`~5 ms`** (cold queries fall back to Case 5 at `~550 ms`).

Idle storage is **`$83/mo`**, and two layouts cover our `1K–10K QPS` target:

- **Case 6a (L4 on NVMe):** At `1K QPS`, `2` NVMe nodes cost **`~$1.7K/mo`** (`1` node covers `1 QPS` at `~$900/mo`).
  At `10K QPS`, `79 GB/s` of NVMe bandwidth needs `16` nodes (**`~$13K/mo`**).
- **Case 6b (L4 in DRAM):** Pinning L4 codes in `256 GiB` DRAM drops NVMe traffic to `400 KB/query` (`100` 4K IOs -> `~3,000 QPS/node`), costing **`~$2.5K/mo`** (`1` node) at `1K QPS` and flipping ahead at `10K QPS` on `3–4` nodes (**`~$8K–$10K/mo`**).

(Downcasting stored rerank vectors from `f32` to `f16` or `int8` cuts the `4 TB` SSD footprint another `2x–4x`.)

## Summary (1B × 1024-d f32, 90–95%+ Recall@10)

| Case | Architecture | Latency | Cost @ 1 QPS | Cost @ 1K QPS | Cost @ 10K QPS | Bottleneck |
|---|---|---|---|---|---|---|
| 1 | Exact, object storage | ~33 min | $4.52M/mo | ~$4.5B/mo | ~$45B/mo | Scan volume & blob BW |
| 2 | Exact + cache (NVMe / DRAM) | ~13 min / ~1 s | $640K / $25K | ~$25M/mo | ~$250M/mo | Zero working-set cut |
| 3 | Hierarchical ANN, object storage | ~650 ms | ~$3.2K/mo | ~$1.6M/mo | ~$16M/mo | GET fees & 4 RTTs |
| 4 | Hierarchical ANN + cache | ~40 ms | ~$900/mo | ~$32K/mo | ~$320K/mo | NVMe read BW |
| 5 | Hier. ANN + 1-bit, object storage | ~550 ms | ~$3.3K/mo | ~$1.3M/mo | ~$13M/mo | GET fees & 5 RTTs |
| 6a | Hier. ANN + 1-bit + cache (L4 NVMe) | ~5 ms | ~$900/mo | ~$1.7K/mo | ~$13K/mo | NVMe BW (>600 QPS/node) |
| 6b | Hier. ANN + 1-bit + cache (L4 DRAM) | ~4 ms | ~$2.5K/mo | ~$2.5K/mo | ~$8K–$10K/mo | NVMe IOPS (`100` 4K/q) |

Hierarchical clustering bounds cold RTTs and cuts scanned vectors `20,000x` (keeping idle storage at `$83/mo`).
Tiered caching kills per-GET fees and network RTTs.
1-bit quantization with dynamic rescoring shrinks NVMe reads `25x` (6a, cheapest up to `~2K QPS`) to `500x` (6b, cheapest at `3K–10K+ QPS`), cutting `10K QPS` cost from `$320K/mo` to `< $10K/mo`.

## References

- [napkin-math](https://github.com/sirupsen/napkin-math) — hardware latency, throughput, and cloud cost tables.
- [ANN v3](https://turbopuffer.com/blog/ann-v3) — roofline framing, hierarchical SPFresh clustering, 1-bit quantization, and `VPOPCNTDQ`.
- [Case Study: turbopuffer ANN v3](https://terencezl.github.io/blog/2026/02/03/case-study-turbopuffer-ann-v3/) — DRAM vs. NVMe placement for RaBitQ codes, instance-shape cost analysis, and `f16`/`int8` rerank precision tradeoffs.
- [Dynamic Vector Rescoring](https://turbopuffer.com/blog/dynamic-vector-rescoring) — confidence-bounded reranking over `< 1%` of candidates.
- [turbopuffer Architecture](https://turbopuffer.com/docs/architecture) — object-storage-native cold/warm caching.
- [RaBitQ](https://arxiv.org/abs/2405.12497) — 1-bit quantization with unbiased estimator and error bound.
- [SPFresh](https://arxiv.org/abs/2410.14452) — incremental balanced clustering for billion-scale search.
