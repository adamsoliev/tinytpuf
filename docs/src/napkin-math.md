# Serving 1 Billion f32 Vectors: Napkin Math

## Problem Statement

Say you want to serve nearest-neighbor search over 1 billion (`10^9`) 1024-dimensional `f32` vectors at 90–95%+ `recall@10` and `1K–10K QPS`.
One vector is `4 KiB`, so the corpus is `~3.7 TiB`.

Let's walk through six architectures in order, each forced by the wall the previous one hits.

## Napkin Math

All rounded numbers come from [napkin-math](https://github.com/sirupsen/napkin-math), cross-checked against [ANN v3](https://turbopuffer.com/blog/ann-v3), [Dynamic Vector Rescoring](https://turbopuffer.com/blog/dynamic-vector-rescoring), and Terence Z. Liu's [ANN v3 case study](https://terencezl.github.io/blog/2026/02/03/case-study-turbopuffer-ann-v3/).

| Tier | Latency | Throughput | Storage | Request fee |
|---|---|---|---|---|
| L3 cache | 50 ns | 600 GiB/s | included | $0 |
| DRAM | 100 ns | 200 GiB/s | $2.50/GiB/mo | $0 |
| Local NVMe | 150 µs | 5 GiB/s | $0.05/GiB/mo | $0 |
| Object storage | 100 ms | 2 GiB/s | $0.02/GiB/mo | $0.40/1M GETs |

We use `1 month ≈ 2.6 × 10^6 s`, a stateless compute node at `~$2,000/mo` (`48 vCPU`, `$0.00074/s`), and a storage-dense NVMe node at `~$800/mo` (`8 vCPU`, `64 GiB` RAM, `4.4 TiB` NVMe) or `~$2,500/mo` (`32 vCPU`, `256 GiB` RAM, `>= 4.5 TiB` NVMe).
(Compute in the same region as object storage pays `$0/GiB` transfer; cross-region adds `$0.02/GiB`.)
A 1024-d `f32` dot product runs `2,048` FLOPs over `4,096` bytes (`0.5 FLOPs/byte`), far below a CPU's `~10–40 FLOPs/byte` ridge point, so uncompressed vector search is bandwidth-bound at every tier.
We compare the uncached and unindexed baselines at `1 QPS` (`2.6M` queries/mo), then size the viable designs for our `1K–10K QPS` target.

## Case 1: Exact Search from Object Storage

Store the `3.7 TiB` raw vectors in object storage with no index and no cache, streaming all `3.7 TiB` in `8 MiB` ranged GETs (`~488K` GETs) per query for 100% recall.

One node at `2 GiB/s` takes `~1,900 s` (`~32` minutes) per query (`~0.0005 QPS`).
To reach `1 QPS` (`2.6M` queries/mo), we need `~1,900` VMs at `$2,000/mo` (`$3.8M/mo`), `488K` GETs/query cost `$510K/mo`, and idle storage is `$76/mo` — **`~$4.3M/mo`** total!

## Case 2: Exact Search with Tiered Caching

Adding DRAM and local NVMe caches in front of object storage helps, though exact search limits how effective caching can be.
Because every query scans 100% of the `3.7 TiB` corpus, any cache smaller than `3.7 TiB` thrashes with a 0% hit rate.
To avoid thrashing, the entire corpus must fit in the cache tier:

- **Local NVMe:** A single `4.4 TiB` node (`$800/mo`) reads at `5 GiB/s`, taking `~760 s` (`~13` minutes) per query.
  Sustaining `1 QPS` requires `~760` nodes at **`~$610K/mo`**.
- **DRAM:** Roughly `21` nodes with `192 GiB` of RAM (`~$25K/mo`) deliver `~4 TiB/s` of aggregate bandwidth.
  That `40x` bandwidth advantage over NVMe brings latency down to `~1 s` at `1 QPS` and cuts costs by `~24x`, since we no longer need `~760` replicas.

While this is `~170x` cheaper than Case 1, spending **`$25K/mo`** (`$300K/yr`) for `1 QPS` at `1 s` latency is hard to justify for a secondary search feature, especially when a primary relational database handles thousands of QPS for a fraction of that cost.
Reducing this further requires an index.

## Why Cluster Indexes Fit Object Storage

Approximate Nearest Neighbor (ANN) indexes trade 5–10% recall to inspect a tiny slice of the vectors.
Graph indexes (HNSW, DiskANN) shine in DRAM and NVMe, but break on object storage: walking a `1B`-node graph takes `~50` sequential dependent hops, or `~5 s` of pure `100 ms` RTTs.

Cluster indexes (IVF, [SPFresh](https://arxiv.org/abs/2410.14452)) pack nearby vectors into contiguous `~100`-vector (`400 KiB`) leaves.
`1B` vectors create `10M` leaf centroids (`38 GiB` in `f32`), still too big to scan flat.
Nesting centroids with a `~100x` branching factor ([ANN v3](https://turbopuffer.com/blog/ann-v3)) fixes this:

```
Root centroids   1K   (3.9 MiB)  probe all          -> 3.9 MiB (  1 GET)
Mid centroids    100K (391 MiB)  probe 100 clusters ->  39 MiB (100 GETs)
Leaf centroids   10M  ( 38 GiB)  probe 500 clusters -> 195 MiB (500 GETs)
Data vectors     1B   (3.7 TiB)  probe 500 clusters -> 195 MiB (500 GETs)
```

Cold queries take at most **4 parallel RTTs**, centroids add only `~1%` storage (`38.5 GiB`), and probing `500` leaf clusters (`50,000` vectors = `0.005%` of the corpus) cuts reads per query from `3.7 TiB` to `434 MiB` (`9,000x` less).

## Case 3: Hierarchical ANN from Object Storage

Traverse all four levels directly on object storage via parallel `400 KiB` ranged GETs (one `100`-vector cluster per GET) with no cache.

Four `100 ms` RTTs plus `434 MiB` at `2 GiB/s` take `~610 ms` per query.
At `1 QPS` (`2.6M` queries/mo), `1` node costs `$2,000/mo`, `1,101` GETs/query cost `$1.14K/mo`, and idle storage is `$77/mo` — **`~$3.2K/mo`** total, `8x` cheaper than Case 2's `$25K/mo` DRAM at lower latency.
At our `1K–10K QPS` target, this is still unaffordable.

## Case 4: Hierarchical ANN with Tiered Caching

Pin the centroid tree (`38.5 GiB`) in DRAM and cache the `3.7 TiB` of data vectors on Local NVMe inside one `64 GiB / 4.4 TiB` node (`$800/mo`), keeping object storage (`$77/mo`) as the source of truth.

Warm queries scan `238 MiB` in DRAM (`~1 ms`) and read `195 MiB` of leaf clusters from NVMe at `5 GiB/s`, dropping latency to **`~40 ms`**.
One node covers up to `~26 QPS` (`~$900/mo`), still too expensive at our `1K–10K QPS` target.

NVMe bandwidth is the wall: every query drags `195 MiB` of full `f32` vectors off disk just to keep `10` winners and discard `49,990` losers.

## Case 5: Hierarchical ANN + 1-Bit Quantization from Object Storage

1-bit quantization ([RaBitQ](https://arxiv.org/abs/2405.12497)) compresses each `32`-bit float dimension down to a single sign bit, shrinking a `4 KiB` vector to `~150 B` (`128 B` bit-vector + metadata, a `~27x` reduction).
Across all four tree levels, the entire quantized index takes just `141 GiB`, stored alongside the `3.7 TiB` of raw vectors (`$79/mo`):

```
Root centroids   1K   (146 KiB)  probe all          -> 146 KiB (  1 GET)
Mid centroids    100K ( 14 MiB)  probe 100 clusters -> 1.4 MiB (100 GETs)
Leaf centroids   10M  (1.4 GiB)  probe 500 clusters -> 7.2 MiB (500 GETs)
Data codes       1B   (140 GiB)  probe 500 clusters -> 7.2 MiB (500 GETs)
Raw vectors      1B   (3.7 TiB)  rerank 100 vectors -> 400 KiB (100 GETs)
```

Because 1-bit distances are approximate, search runs in two stages:

- **Coarse tree traversal (`4` RTTs, `1,101` GETs):** Scans quantized clusters to narrow candidates down to the top `~100` survivors (`~16 MiB` transferred).
- **Exact rescoring (`1` RTT, `100` GETs):** Fetches the full `4 KiB` raw vectors for those `~100` survivors (`400 KiB`) via [dynamic rescoring](https://turbopuffer.com/blog/dynamic-vector-rescoring) to compute exact distances and recover accuracy.

Cutting transfer from `434 MiB` to `~16 MiB` lifts one node to `~125 QPS` (**`~$158K/mo`**, almost all GET fees; **`~$3.3K/mo`** at `1 QPS`).
Quantization cuts bandwidth, not request counts or round trips — it pays off only with tiered caching.

## Case 6: Hierarchical ANN + 1-Bit Quantization + Tiered Caching

With caching enabled, the quantized centroid tree (`1.4 GiB`) fits easily in DRAM while the `3.7 TiB` of raw vectors stay on Local NVMe.
The only placement choice is where to put the `140 GiB` of quantized vector codes ([ANN v3](https://turbopuffer.com/blog/ann-v3) vs. Terence's [case study](https://terencezl.github.io/blog/2026/02/03/case-study-turbopuffer-ann-v3/)):

```
L3 Cache : Root (146 KiB) + Mid (14 MiB)            -> 600 GiB/s
DRAM     : Leaf centroids (1.4 GiB) [+ codes in 6b] -> 200 GiB/s
NVMe SSD : 3.7 TiB raw vectors [+ codes in 6a]      -> 5 GiB/s
Obj Store: 3.9 TiB source of truth ($79/mo)         -> 0 GETs warm
```

Two layouts cover our `1K–10K QPS` target:

- **Case 6a (codes on NVMe):** Cuts NVMe reads from `195 MiB` (Case 4) to `~7.5 MiB/query` (`7.2 MiB` codes + `400 KiB` rerank), bringing warm latency to **`~5 ms`** and capacity to `~680 QPS` per `$800/mo` node (`~$900/mo` at `1 QPS`).
  At `1K QPS`, `2` nodes cost **`~$1.7K/mo`**; at `10K QPS`, `74 GiB/s` of NVMe bandwidth needs `15` nodes (**`~$12K/mo`**).
- **Case 6b (codes in DRAM):** Pinning vector codes in a `256 GiB` RAM node (`$2,500/mo`) cuts NVMe reads to `400 KiB/query` (`100` `4 KiB` IOs -> `~3,000 QPS/node`, **`~4 ms`**).
  One node costs **`~$2.5K/mo`** at `1K QPS` and flips ahead at `10K QPS` on `3–4` nodes (**`~$8K–$10K/mo`**).

(Downcasting stored rerank vectors from `f32` to `f16` or `int8` cuts the `3.7 TiB` SSD footprint another `2x–4x`.)

## Summary (1B × 1024-d f32, 90–95%+ Recall@10)

| Case | Architecture | Latency | Cost @ 1 QPS | Cost @ 1K QPS | Cost @ 10K QPS | Bottleneck |
|---|---|---|---|---|---|---|
| 1 | Exact, object storage | ~32 min | ~$4.3M/mo | ~$4.3B/mo | ~$43B/mo | Scan volume & blob BW |
| 2 | Exact + cache (NVMe / DRAM) | ~13 min / ~1 s | $610K / $25K | ~$25M/mo | ~$250M/mo | Zero working-set cut |
| 3 | Hierarchical ANN, object storage | ~610 ms | ~$3.2K/mo | ~$1.6M/mo | ~$16M/mo | GET fees & 4 RTTs |
| 4 | Hierarchical ANN + cache | ~40 ms | ~$900/mo | ~$31K/mo | ~$310K/mo | NVMe read BW |
| 5 | Hier. ANN + 1-bit, object storage | ~510 ms | ~$3.3K/mo | ~$1.3M/mo | ~$13M/mo | GET fees & 5 RTTs |
| 6a | Hier. ANN + 1-bit + cache (codes on NVMe) | ~5 ms | ~$900/mo | ~$1.7K/mo | ~$12K/mo | NVMe BW (>680 QPS/node) |
| 6b | Hier. ANN + 1-bit + cache (codes in DRAM) | ~4 ms | ~$2.5K/mo | ~$2.5K/mo | ~$8K–$10K/mo | NVMe IOPS (`100` `4 KiB`/q) |

Hierarchical clustering bounds cold RTTs and cuts scanned vectors `20,000x` (keeping idle storage at `$79/mo`).
Tiered caching kills per-GET fees and network RTTs.
1-bit quantization with dynamic rescoring shrinks NVMe reads `26x` (6a, cheapest up to `~2K QPS`) to `500x` (6b, cheapest at `3K–10K+ QPS`), cutting `10K QPS` cost from `$310K/mo` to `< $10K/mo`.

## References

- [napkin-math](https://github.com/sirupsen/napkin-math) — hardware latency, throughput, and cloud cost tables.
- [ANN v3](https://turbopuffer.com/blog/ann-v3) — roofline framing, hierarchical SPFresh clustering, 1-bit quantization, and `VPOPCNTDQ`.
- [Case Study: turbopuffer ANN v3](https://terencezl.github.io/blog/2026/02/03/case-study-turbopuffer-ann-v3/) — DRAM vs. NVMe placement for RaBitQ codes, instance-shape cost analysis, and `f16`/`int8` rerank precision tradeoffs.
- [Dynamic Vector Rescoring](https://turbopuffer.com/blog/dynamic-vector-rescoring) — confidence-bounded reranking over `< 1%` of candidates.
- [turbopuffer Architecture](https://turbopuffer.com/docs/architecture) — object-storage-native cold/warm caching.
- [RaBitQ](https://arxiv.org/abs/2405.12497) — 1-bit quantization with unbiased estimator and error bound.
- [SPFresh](https://arxiv.org/abs/2410.14452) — incremental balanced clustering for billion-scale search.
