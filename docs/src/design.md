# Serving 1 Billion f32 Vectors: Napkin Math

## Problem Statement

We want to serve nearest-neighbor search over 1 billion (`10^9`) 1024-dimensional `f32` vectors at 90–95%+ `recall@10`.
One raw vector is `4 KiB`, so the corpus is `4 TB`.

We walk through six architectures in order, each motivated by the wall the previous one hits.
Two cases (Case 2 and Case 5) are dead ends, and quantifying why they fail makes the final architecture obvious.

## Napkin Math

All rounded cloud numbers come from [napkin-math](https://github.com/sirupsen/napkin-math), cross-checked against turbopuffer's [ANN v3](https://turbopuffer.com/blog/ann-v3) and [Dynamic Vector Rescoring](https://turbopuffer.com/blog/dynamic-vector-rescoring).

| Tier | Latency | Throughput | Storage | Read cost |
|---|---|---|---|---|
| L3 cache | 50 ns | 600 GB/s | included | ~free |
| DRAM | 100 ns | 200 GB/s | $2.50/GB/mo | $0.004/TiB |
| Local NVMe | 150 µs | 5 GB/s | $0.05/GB/mo | $0.20/TiB |
| Object storage | 100 ms | 2 GB/s | $0.02/GB/mo | $0.30/TiB + $0.40/1M GETs |

We use `1 month ≈ 2.6 × 10^6 s`, a stateless compute node at `~$2,000/mo` (`48 vCPU`, `$0.00074/s`), and a storage-dense NVMe node at `~$2,500/mo` (`32 vCPU`, `256 GiB` RAM, `>= 5 TB` NVMe).
A 1024-d `f32` dot product runs `2,048` FLOPs over `4,096` bytes (`0.5 FLOPs/byte`), well below a CPU's `~10–40 FLOPs/byte` ridge point, so uncompressed vector search is bandwidth-bound at every tier.
Each case reports per-query cost plus monthly cost at `1 QPS` (`2.6M` queries/mo) and `100 QPS` (`260M` queries/mo).

## Case 1: Exact Search from Object Storage

Store the `4 TB` raw vectors in object storage with no index and no cache, streaming all `4 TB` in `8 MiB` ranged GETs (`500K` GETs) per query for 100% recall.

One node at `2 GB/s` takes `2,000 s` (33 minutes) per query (`0.0005 QPS`).
Fanning out across 200 nodes still takes `~10 s` per query and costs `~$400K/mo` in compute.

Idle storage is `$80/mo`.
Each query costs `$0.20` in GET fees plus `$1.48` in compute time (`~$1.70/query`), totaling `~$4.4M/mo` at `1 QPS` and `~$440M/mo` at `100 QPS`.
Object storage makes idle bytes cheap, not `4 TB` scans.

## Case 2: Exact Search with Tiered Caching

Add DRAM and Local NVMe caches in front of object storage.
This is a dead end.

Exact search touches 100% of the `4 TB` corpus on every query, so any cache smaller than `4 TB` thrashes at a 0% hit rate.
Caching all `4 TB` on one Local NVMe node (`~$1,600/mo`) still takes `4,000 GB / 5 GB/s = 800 s` (13 minutes) per query (`0.001 QPS`, `~$0.80/query`).
Caching all `4 TB` in DRAM requires `~21` RAM nodes (`~$25K/mo` minimum rent) to reach `~1 s` latency at `~1 QPS`, and `~$2.5M/mo` at `100 QPS`.

You cannot cache your way out of scanning `4 TB`.
We need an index that skips 99.99%+ of the vectors.

## Why Cluster Indexes Fit Object Storage

Approximate Nearest Neighbor (ANN) indexes trade 5–10% recall to scan a tiny fraction of the dataset.
Graph indexes (HNSW, DiskANN) work well in DRAM and NVMe, but fail on object storage: traversing a 1B-node graph takes `~50` sequential dependent hops, or `~5 s` of pure `100 ms` RTTs.

Cluster indexes (IVF, [SPFresh](https://arxiv.org/abs/2410.14452)) group nearby vectors into contiguous `~100`-vector (`400 KB`) leaf clusters.
One billion vectors produce `10^7` leaf centroids (`40 GB` in `f32`), which is still too large to scan flat.
Nesting centroids hierarchically with a `~100x` branching factor ([ANN v3](https://turbopuffer.com/blog/ann-v3)) fixes this:

```
L1  1,000 centroids      (4 MB)    probe all    ->   4 MB (  1 GET)
L2  100,000 centroids    (400 MB)  probe 100    ->  40 MB (100 GETs)
L3  10,000,000 centroids (40 GB)   probe 500    -> 200 MB (500 GETs)
L4  1,000,000,000 vecs   (4 TB)    probe 500    -> 200 MB (500 GETs)
```

Cold latency is bounded to **4 parallel RTTs**, storage overhead is `~1%` (`40.4 GB`), and probing `500` leaf clusters (`50,000` vectors = `0.005%` of the corpus) cuts reads per query from `4 TB` to `444 MB` (`9,000x` less).

## Case 3: Hierarchical ANN from Object Storage

Traverse all four levels directly on object storage with parallel `400 KB` ranged GETs and no cache.

Four sequential RTTs (`100 ms` each) plus `444 MB` of transfer at `2 GB/s` take `~700 ms` p50 and `~1.3 s` p99 (500-way tail amplification).
One node sustains `2,000 MB/s / 444 MB ≈ 4.5 QPS`.

Idle storage is `$81/mo`.
Each query costs `$0.00044` in GETs (`1,101` GETs) plus `$0.00016` in compute (`~$0.0006/query`, `2,800x` cheaper than Case 1).
That yields `~$1.6K/mo` at `1 QPS`, but explodes to **`~$158K/mo`** at `100 QPS` (`$114K/mo` in GET fees alone plus 23 nodes).

Hierarchical clustering solves cold and low-QPS search, leaving GET fees and `100 ms` RTTs as the bottleneck.

## Case 4: Hierarchical ANN with Tiered Caching

Pin all upper centroids (`40.4 GB`, L1–L3) in DRAM and cache all `4 TB` of raw leaves on Local NVMe inside one storage-dense node, keeping object storage (`$81/mo`) as the source of truth.

Warm queries scan `244 MB` of centroids in DRAM (`~1.2 ms`) and read `200 MB` of leaf clusters from NVMe (`40 ms` at `5 GB/s`, `25 QPS` max per node; `50 QPS` at `10 GB/s`).
Warm latency drops to `~35 ms` p50 and `~75 ms` p99.

One node (`~$1.6K/mo` + `$81/mo` storage) serves `1` to `25–50 QPS` for **`~$1.7K/mo`**.
Serving `100 QPS` requires `2–4` full `4 TB` NVMe replicas (`~$3.2K–$6.4K/mo`), `25–50x` cheaper than Case 3.

The remaining bottleneck is NVMe read bandwidth: every query drags `200 MB` of full `f32` vectors off disk just to keep 10 winners and discard 49,990 losers.

## Case 5: Hierarchical ANN + 1-Bit Quantization from Object Storage

1-bit [RaBitQ](https://arxiv.org/abs/2405.12497) compresses each `4 KiB` vector to `~150 B` (`128 B` binary code + metadata, `~27x` smaller) with a confidence bound so [Dynamic Vector Rescoring](https://turbopuffer.com/blog/dynamic-vector-rescoring) fetches full `4 KiB` vectors for only `~100` survivors (`< 0.2%`).
Total quantized size across L1–L4 is `152 GB` (`150 KB`, `15 MB`, `1.5 GB`, `150 GB`), stored alongside the `4 TB` raw vectors (`$83/mo`).

On uncached object storage, bytes read per query drop **`26x`** (`444 MB -> 17 MB`), raising bandwidth capacity to `~100 QPS/node`.
Yet this case is a second dead end at high QPS.
Latency barely moves (`~550 ms` p50, `~1.1 s` p99) because 5 sequential `100 ms` RTTs dominate small transfers, and `~1,201` GETs/query still cost **`$125K/mo`** in GET fees at `100 QPS` (`~$130K/mo` total; `~$1.65K/mo` at `1 QPS`).

Quantization cannot beat per-GET fees or network RTTs alone; it pays off only when paired with tiered caching.

## Case 6: Hierarchical ANN + 1-Bit Quantization + Tiered Caching

Now every level fits its ideal hardware tier on **one** storage-dense node (`32 vCPU`, `256 GiB` RAM, `>= 5 TB` NVMe):

```
L3 Cache (~200 MiB) : L1 (150 KB) + L2 (15 MB)            -> 600 GB/s
DRAM     (152 GB)   : L3 (1.5 GB) + ALL 1B RaBitQ codes   -> 200 GB/s
NVMe SSD (4 TB)     : ALL 1B raw 4 KiB vectors            -> 5+ GB/s, 100 4K IOs/query
Object Storage      : 4.15 TB source of truth ($83/mo)    -> 0 GETs warm eventual
```

Warm queries scan `16.5 MB` of quantized codes in DRAM (`~12,000 QPS` memory ceiling; `~0.2 ms` CPU with AVX-512 `VPOPCNTDQ`) and fetch `~100` surviving `4 KiB` raw vectors (`400 KB`, **`500x` less NVMe traffic** than Case 4) in `~1 ms` (`> 1,500 QPS` on NVMe).
Warm eventual latency is **`~3–5 ms` p50 and `< 15 ms` p99**; warm strong adds one object-storage `HEAD` RTT (`~30 ms` p50).
Cold namespaces fall back to Case 5 (`~550 ms` p50) and warm in the background.

Idle storage costs **`$83/mo`**.
One warm node costs **`~$2,500/mo`** (`~$1,700/mo` 1-year commitment) and serves `1`, `100`, or `1,000 QPS` flat (`$0.00001/query` at `100 QPS`, `$0.000001/query` at `1,000 QPS`).

## Summary (1B × 1024-d f32, 90–95%+ Recall@10)

| Case | Architecture | Data / Query | Latency (p50) | Max QPS / Node | Cost @ 1 QPS | Cost @ 100 QPS | Bottleneck |
|---|---|---|---|---|---|---|---|
| 1 | Exact, object storage | 4 TB (500K GETs) | ~33 min | 0.0005 | ~$4.4M/mo | ~$440M/mo | Scan volume & blob BW |
| 2 | Exact + cache | 4 TB (0% reuse) | ~13 min (NVMe) / ~1 s (21 RAM) | 0.001 / 1 | ~$25K/mo | ~$2.5M/mo | Zero working-set cut |
| 3 | Hierarchical ANN, object storage | 444 MB (1.1K GETs) | ~700 ms | ~4.5 | ~$1.6K/mo | ~$158K/mo | GET fees & 4 RTTs |
| 4 | Hierarchical ANN + cache | 244 MB RAM + 200 MB NVMe | ~35 ms | ~25–50 | ~$1.7K/mo | ~$3.2K–$6.4K/mo | NVMe read BW |
| 5 | Hier. ANN + 1-bit, object storage | 17 MB (1.2K GETs) | ~550 ms | ~100 | ~$1.65K/mo | ~$130K/mo | GET fees & 5 RTTs |
| 6 | Hier. ANN + 1-bit + cache | 16.5 MB RAM + 400 KB NVMe | ~4 ms warm (~30 ms strong) | >1,000 | ~$2.5K/mo ($83 idle) | ~$2.5K/mo (1 node) | Balanced (>1K QPS) |

Hierarchical clustering bounds cold RTTs and cuts scanned vectors `20,000x`.
Tiered caching eliminates per-GET fees and network RTTs.
1-bit quantization with dynamic rescoring fits all 1B codes in DRAM and cuts NVMe traffic `500x`, turning a multi-node SSD-bound design into a single-node `> 1,000 QPS` engine.

## References

- [napkin-math](https://github.com/sirupsen/napkin-math) — hardware latency, throughput, and cloud cost tables.
- [ANN v3](https://turbopuffer.com/blog/ann-v3) — roofline framing, hierarchical SPFresh clustering, 1-bit quantization, and `VPOPCNTDQ`.
- [Dynamic Vector Rescoring](https://turbopuffer.com/blog/dynamic-vector-rescoring) — confidence-bounded reranking over `< 1%` of candidates.
- [turbopuffer Architecture](https://turbopuffer.com/docs/architecture) — object-storage-native cold/warm caching.
- [RaBitQ](https://arxiv.org/abs/2405.12497) — 1-bit quantization with unbiased estimator and error bound.
- [SPFresh](https://arxiv.org/abs/2410.14452) — incremental balanced clustering for billion-scale search.
