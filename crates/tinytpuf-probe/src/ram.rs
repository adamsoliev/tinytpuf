//! True DRAM bandwidth probe (buffer larger than L3 cache, single-thread and multi-thread).

#![allow(clippy::disallowed_methods)] // Hardware timing probe at OS edge.

use std::hint::black_box;
use std::time::Instant;

use serde::Serialize;

/// DRAM bandwidth measurements in GB/s (decimal 1e9 bytes/s).
#[derive(Debug, Clone, Serialize)]
pub(crate) struct RamReport {
    /// Total buffer bytes allocated (exceeds L3 cache).
    pub buffer_bytes: u64,
    /// Single-thread sequential read bandwidth (GB/s).
    pub single_thread_read_gbps: f64,
    /// Multi-thread sequential read bandwidth (GB/s).
    pub multi_thread_read_gbps: f64,
    /// Multi-thread sequential write bandwidth (GB/s).
    pub multi_thread_write_gbps: f64,
    /// Multi-thread memory copy bandwidth (GB/s; counted as read + write bytes).
    pub multi_thread_copy_gbps: f64,
    /// Threads used for multi-thread sweeps.
    pub threads: usize,
}

/// Measure sequential DRAM read, write, and copy ceilings.
pub(crate) fn run_ram_probe(buffer_mib: usize, passes: usize) -> RamReport {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let elem_count = (buffer_mib * 1024 * 1024) / std::mem::size_of::<u64>();
    let buffer_bytes = (elem_count * std::mem::size_of::<u64>()) as u64;

    // Touch every page once so OS faults pages in before timing.
    let mut src = vec![0x5a5a_a5a5_1234_5678_u64; elem_count];
    let mut dst = vec![0_u64; elem_count];

    // 1. Single-thread sequential read.
    let t0 = Instant::now();
    let mut acc = 0_u64;
    for _ in 0..passes {
        acc = acc.wrapping_add(sum_u64_slice(&src));
    }
    black_box(acc);
    let single_read_s = t0.elapsed().as_secs_f64().max(1e-9);
    let single_thread_read_gbps = ((buffer_bytes as f64) * (passes as f64)) / single_read_s / 1e9;

    // 2. Multi-thread sequential read.
    let chunk_len = elem_count.div_ceil(threads);
    let t1 = Instant::now();
    let mut total_acc = 0_u64;
    for _ in 0..passes {
        let partial_sum: u64 = std::thread::scope(|s| {
            let handles: Vec<_> = src
                .chunks(chunk_len)
                .map(|chunk| s.spawn(move || sum_u64_slice(chunk)))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or(0))
                .fold(0_u64, u64::wrapping_add)
        });
        total_acc = total_acc.wrapping_add(partial_sum);
    }
    black_box(total_acc);
    let multi_read_s = t1.elapsed().as_secs_f64().max(1e-9);
    let multi_thread_read_gbps = ((buffer_bytes as f64) * (passes as f64)) / multi_read_s / 1e9;

    // 3. Multi-thread sequential write.
    let t2 = Instant::now();
    for pass in 0..passes {
        let fill_val = 0xdead_beef_0000_0000_u64 ^ (pass as u64);
        std::thread::scope(|s| {
            for chunk in dst.chunks_mut(chunk_len) {
                s.spawn(move || {
                    chunk.fill(fill_val);
                });
            }
        });
    }
    black_box(&dst[0]);
    let multi_write_s = t2.elapsed().as_secs_f64().max(1e-9);
    let multi_thread_write_gbps = ((buffer_bytes as f64) * (passes as f64)) / multi_write_s / 1e9;

    // 4. Multi-thread copy (counts both read and write DRAM traffic = 2 * buffer_bytes).
    let t3 = Instant::now();
    for _ in 0..passes {
        std::thread::scope(|s| {
            for (src_chunk, dst_chunk) in src.chunks(chunk_len).zip(dst.chunks_mut(chunk_len)) {
                s.spawn(move || {
                    dst_chunk.copy_from_slice(src_chunk);
                });
            }
        });
    }
    black_box(dst[elem_count - 1]);
    let multi_copy_s = t3.elapsed().as_secs_f64().max(1e-9);
    let multi_thread_copy_gbps =
        (2.0 * (buffer_bytes as f64) * (passes as f64)) / multi_copy_s / 1e9;

    // Touch src to keep compiler honest.
    src[0] = black_box(dst[0]);

    RamReport {
        buffer_bytes: buffer_bytes * 2,
        single_thread_read_gbps,
        multi_thread_read_gbps,
        multi_thread_write_gbps,
        multi_thread_copy_gbps,
        threads,
    }
}

#[inline(never)]
fn sum_u64_slice(slice: &[u64]) -> u64 {
    let mut a0 = 0_u64;
    let mut a1 = 0_u64;
    let mut a2 = 0_u64;
    let mut a3 = 0_u64;
    let chunks = slice.chunks_exact(4);
    let rem = chunks.remainder();
    for c in chunks {
        a0 = a0.wrapping_add(c[0]);
        a1 = a1.wrapping_add(c[1]);
        a2 = a2.wrapping_add(c[2]);
        a3 = a3.wrapping_add(c[3]);
    }
    for &x in rem {
        a0 = a0.wrapping_add(x);
    }
    a0.wrapping_add(a1).wrapping_add(a2).wrapping_add(a3)
}
