# Serving 1 Billion f32 Vectors: First-Principles Napkin Math

## Problem Statement

The problem is serving Approximate Nearest Neighbor search over 1 billion (`10^9`) 1024-dimensional `f32` vectors at 90–95%+ `recall@10`.
Each raw vector occupies `1,024 × 4 = 4,096` bytes (`4 KiB`), which happens to equal one NVMe SSD page.
The full raw corpus therefore occupies `10^9 × 4 KiB ≈ 4.096 TB` (roughly `4 TB` in round numbers).

Before choosing file formats, concurrency protocols, or index algorithms, we walk through six progressively more capable architectures from first principles.
Each step is motivated by the exact performance or cost wall left unsolved by the previous step.
Two of the six cases (Case 2 and Case 5) turn out to be architectural dead ends, and quantifying why they fail is what makes the final design inevitable.

## Napkin Math Reference Numbers

Every latency, bandwidth, and cost estimate below uses the rounded cloud hardware numbers from Simon Eskildsen's `napkin-math` repository (`https://github.com/sirupsen/napkin-math`, measured October–November 2026 across GCP C4 and AWS m8i/m8g 48-vCPU instances and regional object storage), cross-checked against turbopuffer's memory-hierarchy analysis in ANN v3 (`https://turbopuffer.com/blog/ann-v3`) and Dynamic Vector Rescoring (`https://turbopuffer.com/blog/dynamic-vector-rescoring`).
Following `napkin-math`, the goal is getting the order of magnitude right (`c × 10^e`) with explicit units rather than faux precision, using `1 month ≈ 2.6 × 10^6 seconds`.

```
Tier / Resource                 Latency (p99)     Throughput              Storage Cost        Read Cost
------------------------------  ----------------  ----------------------  ------------------  ------------------
L3 Cache (shared, ~100-500 MiB) 50 ns (1T)        40 GiB/s (1T), 600 GB/s included with CPU   ~free
DRAM (Memory)                   5 ns seq / 150 ns 30 GiB/s (1T)           $2.50 / GB / mo     $0.004 / TiB
                                random            200 GiB/s (all cores)   ($2,500 / TB / mo)
Local NVMe SSD (O_DIRECT)       150-200 us (8K)   5 GiB/s (striped)       $0.05 / GB / mo*    $0.20 / TiB
                                (73-238 us on c4d up to 10-30 GB/s on     ($50 / TB / mo*)
                                4K at QD=16)      storage-dense nodes
Regional Object Storage         100 ms (128 KiB)  100 MiB/s (1 conn)      $0.02 / GB / mo     $0.30 / TiB (8 MiB)
(GCS / S3, same-region)                           2 GiB/s (parallel)      ($20 / TB / mo)     $4.00 / TiB (128 K)
                                                                          + $0.40 / 1M GETs   $0 / GB transfer
```

The asterisk marks storage-optimized local SSD shapes (`SSD, High` in `napkin-math`: 1 vCPU, 8 GiB RAM, and 600 GB local NVMe SSD for `$100/mo/vCPU`; general SSD costs `$0.15/GB/mo`).
A standard 48-vCPU `General` compute node (192 GiB RAM) costs `48 × $40 = $1,920/mo` (`$0.00074/s`).
A storage-dense 32-vCPU node (`256 GiB RAM`, `>= 5 TB` NVMe, e.g. GCP `z3-highmem-32-highlssd`) lists around `$2,400–$3,200/mo` on-demand (`~$1,600/mo` on a 1-year commitment).

Vector distance computation has very low arithmetic intensity (`https://turbopuffer.com/blog/ann-v3`).
A single 1024-d `f32` dot product executes `2,048` floating-point operations over `4,096` bytes, giving `0.5 FLOPs/byte`, far below a modern CPU's compute-to-bandwidth ridge point (`~10–40 FLOPs/byte`).
Uncompressed vector search is therefore strictly bandwidth-bound at every tier of the storage hierarchy.

To compare economics cleanly across both spiky and steady workloads, every case reports per-query cost plus monthly cost at two operating points: low traffic (`1 QPS ≈ 2.6M queries/month`) and steady production traffic (`100 QPS ≈ 260M queries/month`).

## Case 1: Exact Search Directly from Object Storage

The simplest architecture stores the `4 TB` of raw `f32` vectors as large immutable objects in GCS or S3 with no index and no cache.
Every query streams all `4 TB` through stateless compute nodes in `8 MiB` ranged GETs (`500,000` GET requests per query), computing exact distances for 100% recall.

On one 48-vCPU compute node reading regional object storage at `2 GB/s`, scanning `4,000 GB` takes `2,000 seconds` (33 minutes) per query, yielding `0.0005 QPS`.
Fanning out horizontally across 200 stateless 48-vCPU nodes cuts per-query latency to `~10 seconds`, which is still unusable for interactive search and requires `9,600 vCPUs` (`$384,000/mo` in compute rent).

Idle storage is cheap: `4,000 GB × $0.02/GB = $80/month`.
Query cost is catastrophic: `500,000 GETs × $0.40/1M = $0.20` in request fees plus `2,000 s × $0.00074/s = $1.48` in compute time gives `~$1.70 per query` (matching `napkin-math`'s `$0.30/TiB × 4 TB = $1.20` read floor plus compute).
At `1 QPS` (`2.6M` queries/month), Case 1 costs `~$4.4M/month`; at `100 QPS`, it costs `~$440M/month`.
Object storage solves idle storage cost, but it cannot absorb a `4 TB` scan per query.

## Case 2: Exact Search with Tiered Caching (RAM, NVMe SSD, Object Storage)

An intuitive next step is keeping object storage as the durable source of truth (`$80/mo`) and adding local NVMe SSD and DRAM caches in front of it.
This case turns out to be a dead end, and seeing why is essential.

Because exact search reads 100% of the `4 TB` corpus on every query, there is no hot working set smaller than `4 TB`.
Any cache smaller than `4 TB` suffers a 0% steady-state hit rate under sequential scans because each query evicts the start of the dataset before the next query begins.
Therefore, a warm cache must hold the entire `4 TB` corpus.

Holding `4 TB` on a single local NVMe node (`8–16 vCPU`, `64–128 GiB RAM`, `4.8–9.6 TB NVMe`, `$800–$1,600/mo`) eliminates object-storage GETs, but NVMe read bandwidth caps single-node latency at `4,000 GB / 5 GB/s = 800 seconds` (13 minutes) per query (`0.00125 QPS`).
Even a wide `30 GB/s` multi-SSD machine takes `133 seconds` per query.
At `$0.20/TiB` read cost, scanning `4 TB` on NVMe still costs `~$0.80/query` (`~$2M/month` at `1 QPS`, requiring hundreds of replicas).

Holding all `4 TB` in DRAM requires roughly `21` nodes of `192 GiB` RAM each (`~$25,000/month` minimum rent, even at zero traffic).
Scanning `4 TB` across `21` nodes at `200 GB/s` DRAM each achieves `~4 TB/s` aggregate bandwidth, bringing latency down to `~1 second` at `~1 QPS`.
Reaching `100 QPS` with sub-second latency would require `~2,000` RAM nodes (`~$2.5M/month`).

Caching without an index fails completely because exact search has zero spatial locality and zero working-set reduction.
To drop cost and latency by four orders of magnitude, we must avoid reading 99.99%+ of the vectors on each query.

## Why Vector Indexes — and Why Hierarchical Clustering Fits Object Storage

Approximate Nearest Neighbor (ANN) indexes trade 5–10% recall (from 100% down to 90–95%+) to inspect a tiny fraction of the dataset.
Three major index families exist, and they interact very differently with object storage.

Locality-Sensitive Hashing (LSH) requires many independent hash tables to reach 90%+ recall in 1024 dimensions, creating high storage and read amplification.
Graph indexes such as HNSW and DiskANN/Vamana excel in DRAM (`150 ns` random reads) and on local NVMe (`200 us` random reads), where following neighbor pointers is cheap.
On object storage, however, graph traversal is a poor fit: navigating a 1-billion-node graph takes `~30–100` sequential dependent hops where each hop's address depends on the previous node's neighbor list.
At `100 ms` per object-storage round trip, 50 sequential hops impose `~5 seconds` of unavoidable network latency before tail variance.

Cluster-based (centroid) indexes such as IVF, SPANN, and SPFresh partition the corpus into balanced leaf clusters of `~100–200` spatially close vectors (`https://turbopuffer.com/blog/ann-v3`).
Spatial locality means vectors needed together sit contiguously in one `400 KB` byte range, eliminating small-read amplification.
For `10^9` vectors at `100` vectors per leaf cluster, there are `10^7` (10 million) leaf clusters.
Scanning `10^7` flat centroids (`40 GB` in `f32`) on every query would still take `20 seconds` on object storage or `8 seconds` on NVMe.

Hierarchical clustering solves this by recursively clustering centroids with a `~100x` branching factor (`https://turbopuffer.com/blog/ann-v3`):

```
Level 1 (Root)           1,000 centroids     (4 MB,   1 object)        probe all 1,000 ->  4 MB (  1 GET)
                           |  100x fanout
Level 2                100,000 centroids     (400 MB, 1,000 clusters)  probe 100       -> 40 MB (100 GETs)
                           |  100x fanout
Level 3 (Leaf centr.)   10,000,000 centroids (40 GB,  100K clusters)   probe 500       ->200 MB (500 GETs)
                           |  100x leaf size
Level 4 (Data leaves) 1,000,000,000 vectors  (4 TB,   10M clusters)    probe 500       ->200 MB (500 GETs)
```

This four-level tree has two decisive properties for object storage.
First, it bounds the number of sequential object-storage round trips on a completely cold query to the height of the tree (**4 RTTs**), with all reads within each level issued in parallel.
Second, probing `500` leaf clusters (`50,000` vectors = `0.005%` of the corpus, matching turbopuffer's empirical probe count for >90% recall in `https://turbopuffer.com/blog/ann-v3`; pushing to 95%+ on harder distributions may double probes to `1,000`) cuts the data read per query from `4 TB` down to **`444 MB`** — a **9,000x reduction** — while adding only `~1%` storage overhead (`40.4 GB` of centroids on top of `4 TB`).

## Case 3: Hierarchical ANN Directly from Object Storage

With no local cache and no quantization, a stateless node traverses the four-level tree directly against regional object storage using parallel `400 KB` ranged GETs.

```
RTT 1: GET Level 1 (4 MB,   1 GET)    -> ~100 ms
RTT 2: GET Level 2 (40 MB,  100 GETs) -> ~120 ms  (100 ms RTT + 20 ms transfer @ 2 GB/s)
RTT 3: GET Level 3 (200 MB, 500 GETs) -> ~200 ms  (100 ms RTT + 100 ms transfer @ 2 GB/s)
RTT 4: GET Level 4 (200 MB, 500 GETs) -> ~200 ms  (100 ms RTT + 100 ms transfer @ 2 GB/s)
Total: 444 MB across 1,101 GETs       -> ~620-800 ms p50, ~1.0-1.5 s p99 (500-way tail amplification)
```

One 48-vCPU node reading blob storage at `2 GB/s` sustains `2,000 MB/s / 444 MB ≈ 4.5 QPS`.
Total storage on GCS/S3 is `4.04 TB` (`$81/month`).
Per-query variable cost drops to `1,101 GETs × $0.40/1M = $0.00044` in GET fees plus `0.22 s × $0.00074/s = $0.00016` in compute, or **`~$0.0006/query`** — **2,800x cheaper per query** than Case 1.

At idle or very low traffic, Case 3 is transformative: idle storage costs `$81/month`, and `1 QPS` (`2.6M` queries/month) costs `$81` storage + `$1,144` GET fees + one modest stateless node (`~$400/mo`) ≈ **`~$1,625/month`**.
At `100 QPS` (`260M` queries/month), however, Case 3 collapses economically: GET fees alone explode to **`$114,400/month`**, and `23` 48-vCPU nodes add `$44,000/month`, totaling **`~$158,000/month`** while still delivering `~1 second` tail latency.
Hierarchical clustering solved the scan-volume wall, leaving object-storage GET fees and 100 ms RTTs as the next bottleneck.

## Case 4: Hierarchical ANN with Tiered Caching (RAM, NVMe SSD, Object Storage)

Adding tiered caching to the hierarchical tree unlocks temporal locality.
Because upper levels of the tree are visited by almost every query and the `100x` branching factor matches the DRAM-to-SSD capacity ratio (`https://turbopuffer.com/blog/ann-v3`), the tree maps naturally onto one storage-dense node.
DRAM (`40.4 GB` used inside a `64–128 GiB` RAM node) pins all three upper centroid levels (L1 `4 MB`, L2 `400 MB`, and L3 `40 GB`).
Local NVMe SSD (`4 TB` used inside a `4.8–9.6 TB` LSSD node) caches all `10^9` raw `f32` leaf vectors.
Object storage (`4.04 TB`) remains the durable source of truth (`$81/mo`), serving zero GETs on warm eventual queries and one `HEAD` RTT on warm strong queries.

On a warm query, scanning `244 MB` of L1–L3 centroids in DRAM (`200 GB/s` all cores) takes **`~1.2 ms`** (an `~800 QPS` DRAM ceiling).
Reading `200 MB` of L4 leaf clusters (`500 × 400 KB` contiguous reads) from striped Local NVMe at `5 GB/s` takes **`40 ms`**, capping one node at **`25 QPS`** (or `20 ms` / **`50 QPS`** on a `10 GB/s` SSD node, matching the `100 QPS` `f16` ceiling derived in `https://turbopuffer.com/blog/ann-v3` once doubled for `f32`).
Warm eventual latency lands around **`30–40 ms` p50 and `60–80 ms` p99**, a ~20x improvement over Case 3.

Cost drops dramatically at steady QPS.
At `1 QPS` (and all the way up to `25–50 QPS`), one storage-dense node (`8–16 vCPU`, `64–128 GiB RAM`, `4.8–9.6 TB` NVMe) costs `$800–$1,600/month` plus `$81/month` object storage ≈ **`~$900–$1,700/month`**.
At `100 QPS`, we must replicate the full `4 TB` NVMe node `2–4` times purely to multiply NVMe read bandwidth, costing **`~$3,200–$6,400/month`** — **25–50x cheaper** than Case 3.

Yet Case 4 still wastes `99.9%` of its disk bandwidth.
To find the top `10` vectors, each query drags `200 MB` of full-precision floats (`50,000 × 4 KiB`) off NVMe, even though `49,990` of those vectors are losers.
That waste is what motivates vector quantization.

## Case 5: Hierarchical ANN + 1-Bit Quantization Directly from Object Storage

Binary quantization (specifically 1-bit RaBitQ, `arXiv:2405.12497`) compresses each 1024-d `f32` vector (`4,096 B`) into a `128 B` binary code plus `~22 B` of norm, inner-product, and ID metadata (`~150 B` total, a **`~27x` compression**).
Critically, RaBitQ provides an unbiased distance estimator with an analytical confidence bound so dynamic vector rescoring (`https://turbopuffer.com/blog/dynamic-vector-rescoring`) prunes `>99.8%` of candidates using only quantized codes and fetches full-precision `4 KiB` raw vectors for only **`~50–100` surviving candidates** to recover `90–95%+` recall.

Quantization shrinks the entire 1-billion-vector index dramatically while keeping raw `4 TB` vectors intact for reranking:

```
Level 1 (Root, 1,000 quantized)          150 KB  (  1 GET)
Level 2 (10^5 quantized centroids)        15 MB  (100 GETs x 15 KB = 1.5 MB)
Level 3 (10^7 quantized leaf centroids)  1.5 GB  (500 GETs x 15 KB = 7.5 MB)
Level 4 (10^9 quantized RaBitQ codes)    150 GB  (500 GETs x 15 KB = 7.5 MB)
Rerank  (~100 surviving raw f32 vectors)   4 TB  (100 GETs x  4 KB = 0.4 MB)
Total cold transfer per query:          ~17 MB across ~1,201 GETs and 5 RTTs
```

Running Case 5 directly on object storage with **no cache** exposes a crucial surprise.
Total bytes read per query plummet **26x** (from `444 MB` in Case 3 down to `17 MB`), raising one 48-vCPU VM's bandwidth ceiling to `~115 QPS`.
Yet **cold latency barely improves**: `~550–700 ms` p50 and `~900–1,400 ms` p99, because each level is now dominated by the `100 ms` object-storage RTT rather than transfer time, and exact reranking adds a fifth sequential RTT.
Worse, **cost at 100 QPS barely improves either**: `1,201` small GETs per query cost `$0.00048/query`, which at `100 QPS` (`260M` queries/month) is still **`$125,000/month` in GET fees alone**!

Like Case 2, Case 5 is a vital negative proof.
Quantization without caching slashes bytes transferred, but it cannot defeat object-storage per-request fees or 100 ms network RTTs.
Its true payoff appears only when paired with tiered caching, because `152 GB` of quantized codes suddenly fits in DRAM.

## Case 6: Hierarchical ANN + 1-Bit Quantization + Tiered Caching

Combining all three mechanisms snaps every level of the search onto the hardware tier built for its size and access pattern:

```
+-----------------------------------------------------------------------------+
| Single Storage-Dense Node (e.g., 32 vCPU, 256 GiB RAM, >= 5 TB Local NVMe)  |
|                                                                             |
|  L3 Cache (~100-500 MiB) : L1 (150 KB) + L2 (15 MB)         -> 600 GB/s     |
|  DRAM     (~152 GB used) : L3 (1.5 GB) + ALL 1B L4 RaBitQ   -> 200 GB/s     |
|                            codes (150 GB)                                   |
|  NVMe SSD (~4 TB used)   : ALL 1B raw 4 KiB f32 vectors     -> 5-10 GB/s    |
|                            (read ONLY ~100 survivors/query)   166K-1M IOPS  |
+--------------------------------------|--------------------------------------+
                                       | 0 GETs (warm eventual)
                                       | 1 HEAD (warm strong)
                                       v
+-----------------------------------------------------------------------------+
| Regional Object Storage (4.15 TB total: 4 TB raw + 152 GB codes) = $83/mo   |
+-----------------------------------------------------------------------------+
```

Every physical bottleneck drops by orders of magnitude on a warm query.
Scanning L1–L4 quantized codes touches `16.5 MB/query` in RAM (down `27x` from Case 4), which at `200 GB/s` DRAM bandwidth supports `~12,000 QPS` on one node.
With AVX-512 `VPOPCNTDQ` (`B_q = 4` bit-serial popcount), our measured `c4d-standard-8-lssd` Zen 5 baseline hits `451M` 1024-bit vectors/sec per thread (`2.22 ns/vec`, `15.87x` faster than scalar), so scanning `100,000` quantized entries across L3 and L4 takes `~0.22 ms` on one core (`~4,500 QPS/core`), leaving ample CPU headroom on 32 vCPUs.
Dynamic rescoring fetches only `~100` surviving `4 KiB` raw vectors (`400 KB`) instead of `200 MB`, cutting NVMe read bandwidth by `500x`.
Even on a single 375 GiB Local SSD (our measured `c4d-standard-8-lssd` `O_DIRECT` ceiling is `166.7K IOPS`, `0.073 ms` p50 and `0.238 ms` p99 at QD=16), `100` parallel `4 KiB` reads finish in `~0.6–1.5 ms` and sustain `~1,660 QPS`; across a multi-partition `>= 5 TB` NVMe node (`400K–1M IOPS`), NVMe supports `4,000–10,000 QPS`.

End-to-end warm eventual latency (0 object-storage RTTs) lands at **`~2–5 ms` p50 and `< 15 ms` p99** at `90–95%+ recall@10`.
Warm strong latency without a routing/lease layer adds 1 GCS `HEAD` RTT (measured `28.5 ms` p50 / `51.3 ms` p99 on `c4d-standard-8-lssd`), landing at **`~30–35 ms` p50 and `~55–65 ms` p99**.
Cold namespaces with no warm cache fall back cleanly to Case 5 (`~550–700 ms` p50) and warm asynchronously.

Cost collapses across every traffic regime.
Idle storage on object storage is **`$83/month`** (with stateless compute scaled down or shared across many cold namespaces).
A single warm pinned node (`32 vCPU`, `256 GiB RAM`, `>= 5 TB` Local NVMe, e.g., `z3-highmem-32-highlssd`) costs **`~$2,400/month` on-demand** (`~$1,600/mo` 1-year CUD), plus `$83/mo` storage ≈ **`~$2,500/month`** total.
Because that single node handles **`> 1,000 QPS`**, the monthly cost is **flat at `~$2,500/month`** from `1 QPS` all the way to `100 QPS` (`$0.00001/query`) and `1,000 QPS` (`$0.000001/query` — one millionth of a dollar per query over 1 billion `f32` vectors).

## Side-by-Side Summary (1B × 1024-d f32, 90–95%+ Recall@10)

```
Case  Architecture                         Data / Query       Latency (p50/p99)  Max QPS/Node  Cost @ 1 QPS     Cost @ 100 QPS   Bottleneck
----  -----------------------------------  -----------------  -----------------  ------------  ---------------  ---------------  -------------------------
1     Exact scan, object storage only      4 TB (500K GETs)   ~33 min (1 VM)     0.0005        ~$4.4M / mo      ~$440M / mo      Scan volume & blob BW
2     Exact scan + RAM/NVMe cache          4 TB (no reuse)    ~13 min (NVMe)     0.001 (NVMe)  ~$25K / mo       ~$2.5M / mo      Zero working-set cut
                                                              ~1 s (21 RAM VMs)  1 (21 VMs)    (21 RAM VMs)
3     Hierarchical ANN, object storage     444 MB (1.1K GETs) ~700 ms / 1.3 s    ~4.5          ~$1.6K / mo      ~$158K / mo      Blob GET fees & 4 RTTs
4     Hierarchical ANN + RAM/NVMe cache    244M RAM+200M NVMe ~35 ms / 75 ms     ~25-50        ~$1.7K / mo      ~$3.2K-6.4K / mo NVMe read BW (200 MB/q)
5     Hier. ANN + 1-bit quant, obj store   17 MB (1.2K GETs)  ~550 ms / 1.1 s    ~100 (req)    ~$1.65K / mo     ~$130K / mo      Blob GET fees & 5 RTTs
6     Hier. ANN + 1-bit quant + cache      16.5M RAM+400K SSD ~3-5 ms / <15 ms*  >1,000        ~$2.5K/mo warm   ~$2.5K / mo      Balanced (NVMe IOPS/CPU
                                           (100 x 4K IOs)     (~32 ms strong)                  ($83/mo idle)    (1 node!)        only above >1K QPS)
```

The asterisk denotes warm eventual latency; cold queries fall back to Case 5 (`~550–700 ms` p50).

Three conclusions drop straight out of this table.
First, **hierarchical clustering** is what makes object storage viable at all: it bounds cold RTTs to tree height (4–5 RTTs) and cuts scanned vectors by `20,000x`, keeping idle storage at `$83/mo`.
Second, **tiered caching** is what kills per-request object-storage GET fees (`$114K–$125K/mo` at `100 QPS`) and 100 ms network RTTs.
Third, **1-bit quantization with dynamic rescoring** is the force multiplier that collapses all `1B` search codes into `152 GB` of DRAM and cuts NVMe rerank reads by `500x` (`200 MB` to `400 KB`), turning a multi-node `25–50 QPS` SSD-bound design into a **`> 1,000 QPS`, `< 15 ms` single-node architecture** costing `$2,500/month`.

## Primary Sources and Further Reading

- Simon Eskildsen, *Napkin Math* (`https://github.com/sirupsen/napkin-math`): hardware latency, throughput, cloud instance shapes, and `$/TiB read` tables used throughout Cases 1–6.
- Nathan VanBenschoten (turbopuffer), *ANN v3: 200ms p99 query latency over 100 billion vectors* (`https://turbopuffer.com/blog/ann-v3`): roofline / arithmetic-intensity framing, hierarchical SPFresh clustering (`100x` branching), 1-bit binary quantization, and AVX-512 `VPOPCNTDQ` compute-vs-bandwidth balancing.
- turbopuffer, *Dynamic vector rescoring* (`https://turbopuffer.com/blog/dynamic-vector-rescoring`): confidence-bounded reranking that cuts NVMe full-precision reads to `< 1%` (~37–100 vectors) at >90% recall.
- turbopuffer, *Architecture* (`https://turbopuffer.com/docs/architecture`): object-storage-native cold vs. warm caching model.
- Jianyang Gao and Cheng Long, *RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search* (`arXiv:2405.12497`).
- Yuming Xu et al., *SPFresh: Incremental In-Place Update for Billion-Scale Vector Search* (`arXiv:2410.14452`).
