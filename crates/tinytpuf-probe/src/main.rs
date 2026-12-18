//! `tinytpuf-probe`: targeted hardware characterization CLI and lightweight JSONL runner.
//!
//! Subcommands:
//!   ram        - DRAM read/write/copy bandwidth (buffer > L3 cache)
//!   vpopcntdq  - 1-bit RaBitQ (`B_q = 4`) scalar vs AVX-512 `VPOPCNTDQ` throughput + parity
//!   nvme       - `O_DIRECT` + `pread`/`pwrite` NVMe ceilings (4 KiB rand, 128 KiB seq, mixed)
//!   gcs        - GCS HTTP/1.1 ranged-GET latency/concurrency/throughput + HEAD + CAS
//!   all        - Run all probes and emit a compact JSONL verification record

mod gcs;
mod nvme;
mod ram;
mod stats;
mod vpopcntdq;

use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;

use stats::{CorrectnessCounters, PhysicalCounters, VerifyRecord};

#[derive(Debug)]
struct CliArgs {
    command: String,
    nvme_dir: PathBuf,
    bench_bucket: String,
    dataset_key: String,
    e2e_bucket: String,
    git_sha: String,
    machine_type: String,
    jsonl_out: Option<PathBuf>,
    quick: bool,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut args = std::env::args().skip(1);
    let command = args.next().unwrap_or_else(|| "all".to_owned());
    let mut cli = CliArgs {
        command,
        nvme_dir: PathBuf::from("/mnt/lssd"),
        bench_bucket: "mintpuf-bench-data".to_owned(),
        dataset_key: "datasets/cohere-wiki-en-10m/vectors.f32".to_owned(),
        e2e_bucket: "mintpuf-e2e-test".to_owned(),
        git_sha: std::env::var("TINYTPUF_GIT_SHA").unwrap_or_else(|_| "unknown".to_owned()),
        machine_type: std::env::var("TINYTPUF_MACHINE_TYPE")
            .unwrap_or_else(|_| default_machine_label()),
        jsonl_out: None,
        quick: false,
    };

    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--nvme-dir" => {
                cli.nvme_dir = PathBuf::from(args.next().ok_or("missing value for --nvme-dir")?);
            }
            "--bench-bucket" => {
                cli.bench_bucket = args.next().ok_or("missing value for --bench-bucket")?;
            }
            "--dataset-key" => {
                cli.dataset_key = args.next().ok_or("missing value for --dataset-key")?;
            }
            "--e2e-bucket" => {
                cli.e2e_bucket = args.next().ok_or("missing value for --e2e-bucket")?;
            }
            "--git-sha" => {
                cli.git_sha = args.next().ok_or("missing value for --git-sha")?;
            }
            "--machine-type" => {
                cli.machine_type = args.next().ok_or("missing value for --machine-type")?;
            }
            "--jsonl-out" => {
                cli.jsonl_out = Some(PathBuf::from(
                    args.next().ok_or("missing value for --jsonl-out")?,
                ));
            }
            "--quick" => {
                cli.quick = true;
            }
            "-h" | "--help" => {
                return Err(
                    "usage: tinytpuf-probe [ram|vpopcntdq|nvme|gcs|all] [--nvme-dir PATH] \
                     [--bench-bucket BUCKET] [--dataset-key KEY] [--e2e-bucket BUCKET] \
                     [--git-sha SHA] [--machine-type NAME] [--jsonl-out PATH] [--quick]"
                        .to_owned(),
                );
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(cli)
}

fn default_machine_label() -> String {
    format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS)
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = match parse_args() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(2);
        }
    };

    let logical_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    let mut counters = PhysicalCounters::default();
    let mut correctness = CorrectnessCounters::default();
    let mut ram_report = None;
    let mut vpop_report = None;
    let mut nvme_report = None;
    let mut gcs_report = None;
    let mut headline_p50_ms = 0.0;
    let mut headline_p99_ms = 0.0;

    let run_ram = matches!(cli.command.as_str(), "ram" | "all");
    let run_vpop = matches!(cli.command.as_str(), "vpopcntdq" | "all");
    let run_nvme = matches!(cli.command.as_str(), "nvme" | "all");
    let run_gcs = matches!(cli.command.as_str(), "gcs" | "all");

    if !run_ram && !run_vpop && !run_nvme && !run_gcs {
        eprintln!(
            "unknown subcommand '{}' (expected: ram, vpopcntdq, nvme, gcs, all)",
            cli.command
        );
        return ExitCode::from(2);
    }

    if run_ram {
        let buffer_mib = if cli.quick { 64 } else { 256 };
        let passes = if cli.quick { 2 } else { 4 };
        let r = ram::run_ram_probe(buffer_mib, passes);
        counters.ram_bytes = counters.ram_bytes.max(r.buffer_bytes);
        ram_report = Some(r);
    }

    if run_vpop {
        let num_vectors = if cli.quick { 16_384 } else { 65_536 };
        let passes = if cli.quick { 10 } else { 40 };
        let r = vpopcntdq::run_vpopcntdq_probe(num_vectors, passes);
        correctness.oracle_mismatches += r.parity_mismatches;
        counters.ram_bytes = counters
            .ram_bytes
            .max((num_vectors * std::mem::size_of::<vpopcntdq::Code1024>()) as u64);
        vpop_report = Some(r);
    }

    if run_nvme {
        let file_mib = if cli.quick { 128 } else { 1024 };
        let phase_secs = if cli.quick { 1 } else { 3 };
        match nvme::run_nvme_probe(&cli.nvme_dir, file_mib, phase_secs) {
            Ok(r) => {
                counters.nvme_ios += r.total_ios;
                counters.nvme_bytes = r.probe_file_bytes;
                if let Some(qd1) = r.rand_read_4k.first() {
                    headline_p50_ms = qd1.latency.p50_ms;
                    headline_p99_ms = qd1.latency.p99_ms;
                }
                nvme_report = Some(r);
            }
            Err(err) => {
                eprintln!("nvme probe failed on {}: {err}", cli.nvme_dir.display());
                return ExitCode::FAILURE;
            }
        }
    }

    if run_gcs {
        match gcs::run_gcs_probe(
            &cli.bench_bucket,
            &cli.dataset_key,
            &cli.e2e_bucket,
            cli.quick,
        )
        .await
        {
            Ok(r) => {
                counters.gcs_requests += r.total_requests;
                headline_p50_ms = r.head_latency.p50_ms;
                headline_p99_ms = r.head_latency.p99_ms;
                gcs_report = Some(r);
            }
            Err(err) => {
                eprintln!("gcs probe failed: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    let record = VerifyRecord {
        git_sha: cli.git_sha,
        machine_type: cli.machine_type,
        target: format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS),
        logical_cpus,
        avx512_vpopcntdq: vpopcntdq::has_avx512_vpopcntdq(),
        correctness,
        p50_ms: headline_p50_ms,
        p99_ms: headline_p99_ms,
        counters,
        ram: ram_report,
        vpopcntdq: vpop_report,
        nvme: nvme_report,
        gcs: gcs_report,
    };

    let compact_json = match serde_json::to_string(&record) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("failed to serialize probe record: {err}");
            return ExitCode::FAILURE;
        }
    };
    let pretty_json =
        serde_json::to_string_pretty(&record).unwrap_or_else(|_| compact_json.clone());
    println!("{pretty_json}");

    if let Some(jsonl_path) = &cli.jsonl_out {
        if let Some(parent) = jsonl_path.parent()
            && !parent.as_os_str().is_empty()
            && let Err(err) = std::fs::create_dir_all(parent)
        {
            eprintln!("failed to create {}: {err}", parent.display());
            return ExitCode::FAILURE;
        }
        match OpenOptions::new()
            .create(true)
            .append(true)
            .open(jsonl_path)
        {
            Ok(mut f) => {
                if let Err(err) = writeln!(f, "{compact_json}") {
                    eprintln!("failed to append jsonl: {err}");
                    return ExitCode::FAILURE;
                }
            }
            Err(err) => {
                eprintln!("failed to open {}: {err}", jsonl_path.display());
                return ExitCode::FAILURE;
            }
        }
    }

    if record.correctness.oracle_mismatches > 0 {
        eprintln!(
            "ERROR: {} oracle/SIMD parity mismatches detected",
            record.correctness.oracle_mismatches
        );
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}
