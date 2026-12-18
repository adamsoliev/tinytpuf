# Serving 1 Billion f32 Vectors: Napkin Math

## Problem Statement

Say you want to serve nearest-neighbor search over 1 billion (`10^9`) 1024-dimensional `f32` vectors at 90–95%+ `recall@10` and `1K–10K QPS`.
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
Root centroids   1K   (4 MB)    probe all    ->   4 MB (  1 GET)
Mid centroids    100K (400 MB)  probe 100    ->  40 MB (100 GETs)
Leaf centroids   10M  (40 GB)   probe 500    -> 200 MB (500 GETs)
Data vectors     1B   (4 TB)    probe 500    -> 200 MB (500 GETs)
```

Cold queries take at most **4 parallel RTTs**, centroids add only `~1%` storage (`40.4 GB`), and probing `500` leaf clusters (`50,000` vectors = `0.005%` of the corpus) cuts reads per query from `4 TB` to `444 MB` (`9,000x` less).

## Case 3: Hierarchical ANN from Object Storage

Traverse all four levels directly on object storage via parallel `400 KB` ranged GETs (one `100`-vector cluster per GET) with no cache.

Four `100 ms` RTTs plus `444 MB` at `2 GB/s` take `~650 ms` per query.
At `1 QPS` (`2.6M` queries/mo), `1` node costs `$2,000/mo`, `1,101` GETs/query cost `$1.14K/mo`, and idle storage is `$81/mo` — **`~$3.2K/mo`** total, `8x` cheaper than Case 2's `$25K/mo` DRAM at lower latency.
At our `1K–10K QPS` target, this is still unaffordable.

## Case 4: Hierarchical ANN with Tiered Caching

Pin the centroid tree (`40.4 GB`) in DRAM and cache the `4 TB` of data vectors on Local NVMe inside one `64 GiB / 4.8 TB` node (`$800/mo`), keeping object storage (`$81/mo`) as the source of truth.

Warm queries scan `244 MB` in DRAM (`~1 ms`) and read `200 MB` of leaf clusters from NVMe at `5 GB/s`, dropping latency to **`~40 ms`**.
One node covers up to `25 QPS` (`~$900/mo`), still too expensive at our `1K–10K QPS` target.

NVMe bandwidth is the wall: every query drags `200 MB` of full `f32` vectors off disk just to keep `10` winners and discard `49,990` losers.

## Case 5: Hierarchical ANN + 1-Bit Quantization from Object Storage

1-bit quantization ([RaBitQ](https://arxiv.org/abs/2405.12497)) compresses each `32`-bit float dimension down to a single sign bit, shrinking a `4 KiB` vector to `~150 B` (`128 B` bit-vector + metadata, a `~27x` reduction).
Across all four tree levels, the entire quantized index takes just `152 GB`, stored alongside the `4 TB` of raw vectors (`$83/mo`).
Because 1-bit distances are approximate, search runs in two stages:

- **Coarse tree traversal (`4` RTTs, `1,101` GETs):** Scans quantized clusters to narrow candidates down to the top `~100` survivors (`~16.5 MB` transferred).
- **Exact rescoring (`1` RTT, `100` GETs):** Fetches the full `4 KiB` raw vectors for those `~100` survivors (`~0.4 MB`) via [dynamic rescoring](https://turbopuffer.com/blog/dynamic-vector-rescoring) to compute exact distances and recover accuracy.

Cutting transfer from `444 MB` to `~17 MB` lifts one node to `~100 QPS` (**`~$127K/mo`**, almost all GET fees; **`~$3.3K/mo`** at `1 QPS`).
Quantization cuts bandwidth, not request counts or round trips — it pays off only with tiered caching.

## Case 6: Hierarchical ANN + 1-Bit Quantization + Tiered Caching

With caching enabled, the quantized centroid tree (`1.5 GB`) fits easily in DRAM while the `4 TB` of raw vectors stay on Local NVMe.
The only placement choice is where to put the `150 GB` of quantized vector codes ([ANN v3](https://turbopuffer.com/blog/ann-v3) vs. Terence's [case study](https://terencezl.github.io/blog/2026/02/03/case-study-turbopuffer-ann-v3/)):

```
L3 Cache : Root (150 KB) + Mid (15 MB)             -> 600 GB/s
DRAM     : Leaf centroids (1.5 GB) [+ codes in 6b] -> 200 GB/s
NVMe SSD : 4 TB raw vectors [+ codes in 6a]        -> 5 GB/s
Obj Store: 4.15 TB source of truth ($83/mo)        -> 0 GETs warm
```

Two layouts cover our `1K–10K QPS` target:

- **Case 6a (codes on NVMe):** Cuts NVMe reads from `200 MB` (Case 4) to `~8 MB/query` (`7.5 MB` codes + `400 KB` rerank), bringing warm latency to **`~5 ms`** and capacity to `~600 QPS` per `$800/mo` node (`~$900/mo` at `1 QPS`).
  At `1K QPS`, `2` nodes cost **`~$1.7K/mo`**; at `10K QPS`, `79 GB/s` of NVMe bandwidth needs `16` nodes (**`~$13K/mo`**).
- **Case 6b (codes in DRAM):** Pinning vector codes in a `256 GiB` RAM node (`$2,500/mo`) cuts NVMe reads to `400 KB/query` (`100` 4K IOs -> `~3,000 QPS/node`, **`~4 ms`**).
  One node costs **`~$2.5K/mo`** at `1K QPS` and flips ahead at `10K QPS` on `3–4` nodes (**`~$8K–$10K/mo`**).

(Downcasting stored rerank vectors from `f32` to `f16` or `int8` cuts the `4 TB` SSD footprint another `2x–4x`.)

## Summary (1B × 1024-d f32, 90–95%+ Recall@10)

| Case | Architecture | Latency | Cost @ 1 QPS | Cost @ 1K QPS | Cost @ 10K QPS | Bottleneck |
|---|---|---|---|---|---|---|
| 1 | Exact, object storage | ~33 min | $4.52M/mo | ~$4.5B/mo | ~$45B/mo | Scan volume & blob BW |
| 2 | Exact + cache (NVMe / DRAM) | ~13 min / ~1 s | $640K / $25K | ~$25M/mo | ~$250M/mo | Zero working-set cut |
| 3 | Hierarchical ANN, object storage | ~650 ms | ~$3.2K/mo | ~$1.6M/mo | ~$16M/mo | GET fees & 4 RTTs |
| 4 | Hierarchical ANN + cache | ~40 ms | ~$900/mo | ~$32K/mo | ~$320K/mo | NVMe read BW |
| 5 | Hier. ANN + 1-bit, object storage | ~550 ms | ~$3.3K/mo | ~$1.3M/mo | ~$13M/mo | GET fees & 5 RTTs |
| 6a | Hier. ANN + 1-bit + cache (codes on NVMe) | ~5 ms | ~$900/mo | ~$1.7K/mo | ~$13K/mo | NVMe BW (>600 QPS/node) |
| 6b | Hier. ANN + 1-bit + cache (codes in DRAM) | ~4 ms | ~$2.5K/mo | ~$2.5K/mo | ~$8K–$10K/mo | NVMe IOPS (`100` 4K/q) |

Hierarchical clustering bounds cold RTTs and cuts scanned vectors `20,000x` (keeping idle storage at `$83/mo`).
Tiered caching kills per-GET fees and network RTTs.
1-bit quantization with dynamic rescoring shrinks NVMe reads `25x` (6a, cheapest up to `~2K QPS`) to `500x` (6b, cheapest at `3K–10K+ QPS`), cutting `10K QPS` cost from `$320K/mo` to `< $10K/mo`.

## References

- [napkin-math](https://github.com/sirupsen/napkin-math) — hardware latency, throughput, and cloud cost tables.
- [ANN v3](https://turbopuffer.com/blog/ann-v3) — roofline framing, hierarchical SPFresh clustering, 1-bit quantization, and `VPOPCNTDQ`.
- [Case Study: turbopuffer ANN v3](https://terencezl.github.io/blog/2026/02/03/case-study-turbopuffer-ann-v3/) — DRAM vs. NVMe placement for RaBitQ codes, instance-shape cost analysis, and `f16`/`int8` rerank precision tradeoffs.
- [Dynamic Vector Rescoring](https://turbopuffer.com/blog/dynamic-vector-rescoring) — confidence-bounded reranking over `< 1%` of candidates.
- [A Billion Vectors, One Bucket, One Second](https://spiraldb.com/blog/a-billion-vectors-in-a-bucket) — Case 5 in practice (uncached object-storage IVF + split 4-bit RaBitQ for low-QPS cold search).
- [turbopuffer Architecture](https://turbopuffer.com/docs/architecture) — object-storage-native cold/warm caching.
- [RaBitQ](https://arxiv.org/abs/2405.12497) — 1-bit quantization with unbiased estimator and error bound.
- [SPFresh](https://arxiv.org/abs/2410.14452) — incremental balanced clustering for billion-scale search.
