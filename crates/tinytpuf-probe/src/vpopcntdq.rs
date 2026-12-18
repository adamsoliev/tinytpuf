//! 1-bit RaBitQ (`D = 1024`, `B_q = 4` bit-planes) `VPOPCNTDQ` vs scalar probe.
//!
//! Verifies bit-exact parity between runtime-dispatched AVX-512 `VPOPCNTDQ`
//! and the portable scalar reference before measuring throughput.

#![allow(clippy::disallowed_methods)] // Hardware timing probe at OS edge.

use std::hint::black_box;
use std::time::Instant;

use serde::Serialize;

/// 1024 bits = 16 x `u64` = 2 x 512-bit AVX-512 ZMM registers.
const WORDS_PER_CODE: usize = 16;

/// Packed 1024-bit RaBitQ binary code aligned to 64 bytes (cache line / ZMM width).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Code1024 {
    /// 1024 bits stored as 16 little-endian `u64` words.
    pub words: [u64; WORDS_PER_CODE],
}

/// 4-bit bit-serial query representation (`q_bar_u^{(0..3)}`) for RaBitQ Eq. 18.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueryPlanes4 {
    /// Bit-planes `j = 0..4`, each 1024 bits.
    pub planes: [[u64; WORDS_PER_CODE]; 4],
}

/// Output metrics of the RaBitQ bit-serial popcount probe.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct VpopcntdqReport {
    /// Number of 1024-bit codes scanned per pass.
    pub num_vectors: usize,
    /// Number of passes timed.
    pub passes: usize,
    /// Whether runtime detected `avx512f` + `avx512vpopcntdq`.
    pub avx512_vpopcntdq_available: bool,
    /// Number of scalar-vs-SIMD mismatches (must be 0).
    pub parity_mismatches: u64,
    /// Single-thread scalar throughput (million vectors/sec).
    pub scalar_mvecs_per_sec: f64,
    /// Single-thread scalar latency per 1024-bit vector (ns).
    pub scalar_ns_per_vec: f64,
    /// Single-thread AVX-512 `VPOPCNTDQ` throughput (million vectors/sec), if supported.
    pub avx512_mvecs_per_sec: Option<f64>,
    /// Single-thread AVX-512 latency per 1024-bit vector (ns), if supported.
    pub avx512_ns_per_vec: Option<f64>,
    /// Multi-thread best-kernel throughput across all logical CPUs (million vectors/sec).
    pub multi_thread_mvecs_per_sec: f64,
    /// Speedup of AVX-512 over scalar (`None` when AVX-512 unavailable).
    pub speedup_vs_scalar: Option<f64>,
}

/// Runtime detection of AVX-512 `VPOPCNTDQ`.
pub(crate) fn has_avx512_vpopcntdq() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vpopcntdq")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Portable scalar reference computing `<x_bar_b, q_bar_u> = sum_{j=0..3} 2^j popcount(x & q^{(j)})`.
#[inline]
pub(crate) fn dot_bq4_scalar(code: &Code1024, query: &QueryPlanes4) -> u32 {
    let mut p0 = 0_u32;
    let mut p1 = 0_u32;
    let mut p2 = 0_u32;
    let mut p3 = 0_u32;
    let mut i = 0;
    while i < WORDS_PER_CODE {
        let w = code.words[i];
        p0 += (w & query.planes[0][i]).count_ones();
        p1 += (w & query.planes[1][i]).count_ones();
        p2 += (w & query.planes[2][i]).count_ones();
        p3 += (w & query.planes[3][i]).count_ones();
        i += 1;
    }
    p0 + (p1 << 1) + (p2 << 2) + (p3 << 3)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
unsafe fn dot_bq4_avx512(code: &Code1024, query: &QueryPlanes4) -> u32 {
    use std::arch::x86_64::{
        _mm512_add_epi64, _mm512_and_si512, _mm512_load_si512, _mm512_popcnt_epi64,
        _mm512_reduce_add_epi64, _mm512_slli_epi64,
    };

    // SAFETY: `Code1024` and `QueryPlanes4` are `#[repr(C, align(64))]` with 16 `u64` words (128 bytes).
    unsafe {
        let c_lo = _mm512_load_si512(code.words.as_ptr().cast());
        let c_hi = _mm512_load_si512(code.words.as_ptr().add(8).cast());

        let q0_lo = _mm512_load_si512(query.planes[0].as_ptr().cast());
        let q0_hi = _mm512_load_si512(query.planes[0].as_ptr().add(8).cast());
        let s0 = _mm512_add_epi64(
            _mm512_popcnt_epi64(_mm512_and_si512(c_lo, q0_lo)),
            _mm512_popcnt_epi64(_mm512_and_si512(c_hi, q0_hi)),
        );

        let q1_lo = _mm512_load_si512(query.planes[1].as_ptr().cast());
        let q1_hi = _mm512_load_si512(query.planes[1].as_ptr().add(8).cast());
        let s1 = _mm512_add_epi64(
            _mm512_popcnt_epi64(_mm512_and_si512(c_lo, q1_lo)),
            _mm512_popcnt_epi64(_mm512_and_si512(c_hi, q1_hi)),
        );

        let q2_lo = _mm512_load_si512(query.planes[2].as_ptr().cast());
        let q2_hi = _mm512_load_si512(query.planes[2].as_ptr().add(8).cast());
        let s2 = _mm512_add_epi64(
            _mm512_popcnt_epi64(_mm512_and_si512(c_lo, q2_lo)),
            _mm512_popcnt_epi64(_mm512_and_si512(c_hi, q2_hi)),
        );

        let q3_lo = _mm512_load_si512(query.planes[3].as_ptr().cast());
        let q3_hi = _mm512_load_si512(query.planes[3].as_ptr().add(8).cast());
        let s3 = _mm512_add_epi64(
            _mm512_popcnt_epi64(_mm512_and_si512(c_lo, q3_lo)),
            _mm512_popcnt_epi64(_mm512_and_si512(c_hi, q3_hi)),
        );

        let weighted = _mm512_add_epi64(
            _mm512_add_epi64(s0, _mm512_slli_epi64(s1, 1)),
            _mm512_add_epi64(_mm512_slli_epi64(s2, 2), _mm512_slli_epi64(s3, 3)),
        );
        _mm512_reduce_add_epi64(weighted) as u32
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Run the RaBitQ bit-serial popcount probe with bit-exact SIMD parity check.
pub(crate) fn run_vpopcntdq_probe(num_vectors: usize, passes: usize) -> VpopcntdqReport {
    let mut rng_state = 0x1024_5eed_cafe_beef_u64;
    let mut codes = Vec::with_capacity(num_vectors);
    for _ in 0..num_vectors {
        let mut words = [0_u64; WORDS_PER_CODE];
        for w in &mut words {
            *w = splitmix64(&mut rng_state);
        }
        codes.push(Code1024 { words });
    }

    let mut planes = [[0_u64; WORDS_PER_CODE]; 4];
    for plane in &mut planes {
        for w in plane {
            *w = splitmix64(&mut rng_state);
        }
    }
    let query = QueryPlanes4 { planes };

    let avx512_available = has_avx512_vpopcntdq();
    #[allow(unused_mut)]
    let mut parity_mismatches = 0_u64;

    #[cfg(target_arch = "x86_64")]
    if avx512_available {
        for code in &codes {
            let scalar = dot_bq4_scalar(code, &query);
            // SAFETY: gated by `has_avx512_vpopcntdq()`.
            let simd = unsafe { dot_bq4_avx512(code, &query) };
            if scalar != simd {
                parity_mismatches += 1;
            }
        }
    }

    let total_vecs = (num_vectors as f64) * (passes as f64);

    // 1. Single-thread scalar timing.
    let t0 = Instant::now();
    let mut scalar_acc = 0_u64;
    for _ in 0..passes {
        for code in &codes {
            scalar_acc = scalar_acc.wrapping_add(u64::from(dot_bq4_scalar(code, &query)));
        }
    }
    black_box(scalar_acc);
    let scalar_s = t0.elapsed().as_secs_f64().max(1e-9);
    let scalar_mvecs_per_sec = total_vecs / scalar_s / 1e6;
    let scalar_ns_per_vec = (scalar_s * 1e9) / total_vecs;

    // 2. Single-thread AVX-512 timing (when supported).
    #[cfg(target_arch = "x86_64")]
    let (avx512_mvecs_per_sec, avx512_ns_per_vec, speedup_vs_scalar) = if avx512_available {
        let t1 = Instant::now();
        let mut simd_acc = 0_u64;
        for _ in 0..passes {
            for code in &codes {
                // SAFETY: gated by `has_avx512_vpopcntdq()`.
                let val = unsafe { dot_bq4_avx512(code, &query) };
                simd_acc = simd_acc.wrapping_add(u64::from(val));
            }
        }
        black_box(simd_acc);
        let simd_s = t1.elapsed().as_secs_f64().max(1e-9);
        let mvecs = total_vecs / simd_s / 1e6;
        let ns = (simd_s * 1e9) / total_vecs;
        (Some(mvecs), Some(ns), Some(mvecs / scalar_mvecs_per_sec))
    } else {
        (None, None, None)
    };

    #[cfg(not(target_arch = "x86_64"))]
    let (avx512_mvecs_per_sec, avx512_ns_per_vec, speedup_vs_scalar) = (None, None, None);

    // 3. Multi-thread best-kernel timing.
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let chunk_len = num_vectors.div_ceil(threads);
    let t2 = Instant::now();
    let mut mt_acc = 0_u64;
    for _ in 0..passes {
        let partial: u64 = std::thread::scope(|s| {
            let handles: Vec<_> = codes
                .chunks(chunk_len)
                .map(|chunk| {
                    s.spawn(move || {
                        let mut local = 0_u64;
                        #[cfg(target_arch = "x86_64")]
                        if avx512_available {
                            for c in chunk {
                                // SAFETY: gated by `has_avx512_vpopcntdq()`.
                                local = local
                                    .wrapping_add(u64::from(unsafe { dot_bq4_avx512(c, &query) }));
                            }
                            return local;
                        }
                        for c in chunk {
                            local = local.wrapping_add(u64::from(dot_bq4_scalar(c, &query)));
                        }
                        local
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or(0))
                .fold(0_u64, u64::wrapping_add)
        });
        mt_acc = mt_acc.wrapping_add(partial);
    }
    black_box(mt_acc);
    let mt_s = t2.elapsed().as_secs_f64().max(1e-9);
    let multi_thread_mvecs_per_sec = total_vecs / mt_s / 1e6;

    VpopcntdqReport {
        num_vectors,
        passes,
        avx512_vpopcntdq_available: avx512_available,
        parity_mismatches,
        scalar_mvecs_per_sec,
        scalar_ns_per_vec,
        avx512_mvecs_per_sec,
        avx512_ns_per_vec,
        multi_thread_mvecs_per_sec,
        speedup_vs_scalar,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vpopcntdq_probe_zero_mismatches() {
        let report = run_vpopcntdq_probe(1024, 2);
        assert_eq!(report.parity_mismatches, 0);
        assert!(report.scalar_mvecs_per_sec > 0.0);
    }
}
