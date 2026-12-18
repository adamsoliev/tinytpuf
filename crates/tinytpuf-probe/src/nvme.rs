//! `O_DIRECT` + `pread`/`pwrite` NVMe probe (Linux `O_DIRECT`, macOS `F_NOCACHE` fallback).
//!
//! Measures 4 KiB random reads across queue depths (modeling RaBitQ dynamic rescoring),
//! 128 KiB sequential reads and writes, and an 80/20 mixed read/write workload.

#![allow(clippy::disallowed_methods)] // Hardware timing probe at OS edge.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::FileExt;
#[cfg(target_os = "macos")]
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde::Serialize;

use crate::stats::{LatencySummaryMs, summarize_us};

const PAGE_ALIGN: usize = 4096;
const SEQ_BLOCK_BYTES: usize = 128 * 1024;

/// 4 KiB random-read metrics at a specific concurrency (worker count / effective QD).
#[derive(Debug, Clone, Serialize)]
pub(crate) struct NvmeRandReadPoint {
    /// Concurrent `pread` worker threads (effective queue depth).
    pub concurrency: usize,
    /// Achieved random 4 KiB IOPS.
    pub iops: f64,
    /// Achieved bandwidth (MB/s).
    pub mb_per_sec: f64,
    /// Per-I/O latency summary (ms).
    pub latency: LatencySummaryMs,
}

/// Complete direct-NVMe characterization output.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct NvmeReport {
    /// Directory tested (e.g. `/mnt/lssd`).
    pub mount_dir: String,
    /// Direct I/O mode used (`O_DIRECT` on Linux, `F_NOCACHE` on macOS).
    pub direct_io_mode: String,
    /// Probe file size in bytes.
    pub probe_file_bytes: u64,
    /// Total NVMe I/Os issued during this probe.
    pub total_ios: u64,
    /// 128 KiB sequential write ceiling (MB/s).
    pub seq_write_128k_mbps: f64,
    /// 128 KiB sequential read ceiling (MB/s).
    pub seq_read_128k_mbps: f64,
    /// 4 KiB random read sweep across concurrencies.
    pub rand_read_4k: Vec<NvmeRandReadPoint>,
    /// Mixed 80% 4 KiB random read / 20% 128 KiB sequential write: achieved 4 KiB read IOPS.
    pub mixed_rand_read_iops: f64,
    /// Mixed 80/20: achieved 128 KiB write bandwidth (MB/s).
    pub mixed_seq_write_mbps: f64,
    /// Mixed 80/20: 4 KiB random read latency under concurrent write pressure.
    pub mixed_rand_read_latency: LatencySummaryMs,
}

struct AlignedBuf {
    ptr: *mut u8,
    layout: Layout,
}

// SAFETY: `AlignedBuf` owns an exclusively allocated heap block.
unsafe impl Send for AlignedBuf {}

impl AlignedBuf {
    fn new(size_bytes: usize) -> io::Result<Self> {
        let aligned_size = size_bytes.div_ceil(PAGE_ALIGN) * PAGE_ALIGN;
        let layout = Layout::from_size_align(aligned_size, PAGE_ALIGN)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, err.to_string()))?;
        // SAFETY: `layout.size() > 0` and alignment is a power of two (4096).
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(io::Error::new(
                io::ErrorKind::OutOfMemory,
                "aligned allocation failed",
            ));
        }
        Ok(Self { ptr, layout })
    }

    fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` is valid for `layout.size()` bytes for the lifetime of `self`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.layout.size()) }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `ptr` is uniquely owned and valid for `layout.size()` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.layout.size()) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        // SAFETY: allocated with the exact same `layout`.
        unsafe { dealloc(self.ptr, self.layout) };
    }
}

fn open_direct_rw(path: &Path, create: bool) -> io::Result<(File, &'static str)> {
    let mut opts = OpenOptions::new();
    opts.read(true).write(true);
    if create {
        opts.create(true).truncate(true);
    }

    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_DIRECT);
        let file = opts.open(path)?;
        Ok((file, "O_DIRECT"))
    }

    #[cfg(target_os = "macos")]
    {
        let file = opts.open(path)?;
        // Disable unified buffer cache on macOS to approximate direct I/O behavior.
        // SAFETY: `fcntl(fd, F_NOCACHE, 1)` is valid on an open regular file descriptor.
        let rc = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok((file, "F_NOCACHE"))
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let file = opts.open(path)?;
        Ok((file, "buffered"))
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Run the direct NVMe characterization suite inside `mount_dir` and clean up afterward.
pub(crate) fn run_nvme_probe(
    mount_dir: &Path,
    file_mib: usize,
    phase_secs: u64,
) -> io::Result<NvmeReport> {
    std::fs::create_dir_all(mount_dir)?;
    let probe_path = mount_dir.join("tinytpuf_nvme_probe.dat");
    let total_bytes = (file_mib as u64) * 1024 * 1024;
    let total_blocks = (total_bytes as usize) / SEQ_BLOCK_BYTES;
    let total_4k_pages = total_bytes / (PAGE_ALIGN as u64);

    let (file, mode) = open_direct_rw(&probe_path, true)?;
    let file = Arc::new(file);
    let total_ios = Arc::new(AtomicU64::new(0));

    // 1. 128 KiB sequential write (also populates the probe file cleanly without sparse holes).
    let mut write_buf = AlignedBuf::new(SEQ_BLOCK_BYTES)?;
    for (idx, byte) in write_buf.as_mut_slice().iter_mut().enumerate() {
        *byte = (idx.wrapping_mul(31) & 0xff) as u8;
    }

    let t_write = Instant::now();
    for block_idx in 0..total_blocks {
        let offset = (block_idx * SEQ_BLOCK_BYTES) as u64;
        file.write_all_at(write_buf.as_slice(), offset)?;
        total_ios.fetch_add(1, Ordering::Relaxed);
    }
    file.sync_all()?;
    let write_s = t_write.elapsed().as_secs_f64().max(1e-9);
    let seq_write_128k_mbps = (total_bytes as f64) / write_s / 1e6;

    // 2. 128 KiB sequential read.
    let mut read_buf = AlignedBuf::new(SEQ_BLOCK_BYTES)?;
    let t_read = Instant::now();
    for block_idx in 0..total_blocks {
        let offset = (block_idx * SEQ_BLOCK_BYTES) as u64;
        file.read_exact_at(read_buf.as_mut_slice(), offset)?;
        total_ios.fetch_add(1, Ordering::Relaxed);
    }
    let read_s = t_read.elapsed().as_secs_f64().max(1e-9);
    let seq_read_128k_mbps = (total_bytes as f64) / read_s / 1e6;

    // 3. 4 KiB random reads across concurrencies (QD = 1, 8, 16, 32, 64).
    let concurrencies = [1_usize, 8, 16, 32, 64];
    let mut rand_read_4k = Vec::with_capacity(concurrencies.len());
    let phase_dur = Duration::from_secs(phase_secs.max(1));

    for &conc in &concurrencies {
        let deadline = Instant::now() + phase_dur;
        let t_start = Instant::now();
        let all_latencies: Vec<u64> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..conc)
                .map(|worker_id| {
                    let file_ref = Arc::clone(&file);
                    let ios_ref = Arc::clone(&total_ios);
                    s.spawn(move || -> io::Result<Vec<u64>> {
                        let mut page_buf = AlignedBuf::new(PAGE_ALIGN)?;
                        let mut rng = 0x4242_0000_u64 ^ (worker_id as u64) ^ ((conc as u64) << 16);
                        let mut samples = Vec::with_capacity(4096);
                        while Instant::now() < deadline {
                            let page_idx = splitmix64(&mut rng) % total_4k_pages;
                            let offset = page_idx * (PAGE_ALIGN as u64);
                            let io_t0 = Instant::now();
                            file_ref.read_exact_at(page_buf.as_mut_slice(), offset)?;
                            let elapsed_us =
                                u64::try_from(io_t0.elapsed().as_micros()).unwrap_or(u64::MAX);
                            samples.push(elapsed_us);
                            ios_ref.fetch_add(1, Ordering::Relaxed);
                        }
                        Ok(samples)
                    })
                })
                .collect();

            let mut merged = Vec::new();
            for handle in handles {
                if let Ok(Ok(mut v)) = handle.join() {
                    merged.append(&mut v);
                }
            }
            merged
        });

        let elapsed_s = t_start.elapsed().as_secs_f64().max(1e-9);
        let ops = all_latencies.len() as f64;
        let iops = ops / elapsed_s;
        let mb_per_sec = (ops * (PAGE_ALIGN as f64)) / elapsed_s / 1e6;
        let mut lat_mut = all_latencies;
        let latency = summarize_us(&mut lat_mut);
        rand_read_4k.push(NvmeRandReadPoint {
            concurrency: conc,
            iops,
            mb_per_sec,
            latency,
        });
    }

    // 4. Mixed 80% 4 KiB random reads (16 reader threads) + 20% 128 KiB sequential writes (2 writer threads).
    let mixed_deadline = Instant::now() + phase_dur;
    let mixed_start = Instant::now();
    let mixed_write_bytes = Arc::new(AtomicU64::new(0));
    let mut mixed_read_latencies: Vec<u64> = std::thread::scope(|s| {
        let mut reader_handles = Vec::new();
        for worker_id in 0..16_usize {
            let file_ref = Arc::clone(&file);
            let ios_ref = Arc::clone(&total_ios);
            reader_handles.push(s.spawn(move || -> io::Result<Vec<u64>> {
                let mut page_buf = AlignedBuf::new(PAGE_ALIGN)?;
                let mut rng = 0x9999_0000_u64 ^ (worker_id as u64);
                let mut samples = Vec::with_capacity(4096);
                while Instant::now() < mixed_deadline {
                    let page_idx = splitmix64(&mut rng) % (total_4k_pages / 2).max(1);
                    let offset = page_idx * (PAGE_ALIGN as u64);
                    let io_t0 = Instant::now();
                    file_ref.read_exact_at(page_buf.as_mut_slice(), offset)?;
                    samples.push(u64::try_from(io_t0.elapsed().as_micros()).unwrap_or(u64::MAX));
                    ios_ref.fetch_add(1, Ordering::Relaxed);
                }
                Ok(samples)
            }));
        }

        let mut writer_handles = Vec::new();
        let half_blocks = (total_blocks / 2).max(1);
        for writer_id in 0..2_usize {
            let file_ref = Arc::clone(&file);
            let ios_ref = Arc::clone(&total_ios);
            let bytes_ref = Arc::clone(&mixed_write_bytes);
            writer_handles.push(s.spawn(move || -> io::Result<()> {
                let mut wbuf = AlignedBuf::new(SEQ_BLOCK_BYTES)?;
                wbuf.as_mut_slice().fill((writer_id as u8).wrapping_add(7));
                let mut idx = 0_usize;
                while Instant::now() < mixed_deadline {
                    let block_idx = half_blocks + (idx % half_blocks);
                    let offset = (block_idx * SEQ_BLOCK_BYTES) as u64;
                    file_ref.write_all_at(wbuf.as_slice(), offset)?;
                    bytes_ref.fetch_add(SEQ_BLOCK_BYTES as u64, Ordering::Relaxed);
                    ios_ref.fetch_add(1, Ordering::Relaxed);
                    idx += 1;
                }
                Ok(())
            }));
        }

        let mut merged = Vec::new();
        for h in reader_handles {
            if let Ok(Ok(mut v)) = h.join() {
                merged.append(&mut v);
            }
        }
        for h in writer_handles {
            let _ = h.join();
        }
        merged
    });

    let mixed_s = mixed_start.elapsed().as_secs_f64().max(1e-9);
    let mixed_rand_read_iops = (mixed_read_latencies.len() as f64) / mixed_s;
    let mixed_seq_write_mbps = (mixed_write_bytes.load(Ordering::Relaxed) as f64) / mixed_s / 1e6;
    let mixed_rand_read_latency = summarize_us(&mut mixed_read_latencies);

    drop(file);
    let _ = std::fs::remove_file(&probe_path);

    Ok(NvmeReport {
        mount_dir: mount_dir.display().to_string(),
        direct_io_mode: mode.to_owned(),
        probe_file_bytes: total_bytes,
        total_ios: total_ios.load(Ordering::Relaxed),
        seq_write_128k_mbps,
        seq_read_128k_mbps,
        rand_read_4k,
        mixed_rand_read_iops,
        mixed_seq_write_mbps,
        mixed_rand_read_latency,
    })
}
