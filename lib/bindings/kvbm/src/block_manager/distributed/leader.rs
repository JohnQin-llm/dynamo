// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

use derive_getters::Dissolve;
use llm_rs::block_manager::distributed::{
    KvbmLeader as KvbmLeaderImpl, KvbmLeaderConfig, KvbmLeaderNumBlocksConfig,
};
use llm_rs::block_manager::metrics_kvbm::{
    KvbmMetrics, kvbm_metrics_endpoint_enabled, parse_kvbm_metrics_port, spawn_kvbm_metrics_once,
};
use pyo3::wrap_pyfunction;
use utils::{get_leader_zmq_ack_url, get_leader_zmq_pub_url};

use dynamo_runtime::config::environment_names::kvbm::cpu_cache as env_cpu_cache;
use dynamo_runtime::config::environment_names::kvbm::disk_cache as env_disk_cache;
use dynamo_runtime::config::environment_names::kvbm::leader as env_kvbm_leader;

const DEFAULT_INIT_TIMEOUT_SECS: u64 = 1800;

fn read_env_usize(key: &str) -> Option<usize> {
    std::env::var(key).ok()?.trim().parse::<usize>().ok()
}

fn read_cache_size_float(key: &str) -> f64 {
    std::env::var(key)
        .unwrap_or_default()
        .parse::<f64>()
        .unwrap_or(0.0)
}

fn get_blocks_config(cache_size_key: &str, override_key: &str) -> KvbmLeaderNumBlocksConfig {
    if let Some(nblocks) = read_env_usize(override_key) {
        // Optional: still read cache size for observability, but override takes precedence.
        let cache_gb: f64 = read_cache_size_float(cache_size_key);
        return KvbmLeaderNumBlocksConfig {
            cache_size_in_gb: cache_gb,
            num_blocks_overriden: nblocks,
        };
    }

    // No override -> compute from cache size (in GB)
    let cache_gb: f64 = read_cache_size_float(cache_size_key);
    KvbmLeaderNumBlocksConfig {
        cache_size_in_gb: cache_gb,
        num_blocks_overriden: 0,
    }
}

fn get_leader_init_timeout_secs(override_key: &str) -> u64 {
    std::env::var(override_key)
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(DEFAULT_INIT_TIMEOUT_SECS)
}

#[pyclass]
#[derive(Clone, Dissolve)]
pub struct KvbmLeader {
    leader: Arc<KvbmLeaderImpl>,
    drt: Option<Arc<rs::DistributedRuntime>>,
    /// Kept alive for the leader's lifetime so the `/metrics` axum task
    /// tracked via `shutdown_notify` stays up. Shared with any vLLM
    /// connector running in the same process via `spawn_kvbm_metrics_once`.
    _metrics: Option<KvbmMetrics>,
}

impl KvbmLeader {
    pub fn get_inner(&self) -> Arc<KvbmLeaderImpl> {
        self.leader.clone()
    }
}

#[pymethods]
impl KvbmLeader {
    #[new]
    #[pyo3(signature = (world_size, drt=None))]
    fn new(world_size: usize, drt: Option<PyObject>) -> PyResult<Self> {
        let drt: Option<Arc<rs::DistributedRuntime>> = Python::with_gil(|py| {
            if let Some(obj) = drt {
                extract_distributed_runtime_from_obj(py, obj)
            } else {
                Ok(None)
            }
        })?;

        let leader_init_timeout_sec: u64 =
            get_leader_init_timeout_secs(env_kvbm_leader::DYN_KVBM_LEADER_WORKER_INIT_TIMEOUT_SECS);

        let config = KvbmLeaderConfig::builder()
            .world_size(world_size)
            .leader_init_timeout_secs(leader_init_timeout_sec)
            .host_blocks_config(get_blocks_config(
                env_cpu_cache::DYN_KVBM_CPU_CACHE_GB,
                env_cpu_cache::DYN_KVBM_CPU_CACHE_OVERRIDE_NUM_BLOCKS,
            ))
            .disk_blocks_config(get_blocks_config(
                env_disk_cache::DYN_KVBM_DISK_CACHE_GB,
                env_disk_cache::DYN_KVBM_DISK_CACHE_OVERRIDE_NUM_BLOCKS,
            ))
            .leader_pub_url(get_leader_zmq_pub_url())
            .leader_ack_url(get_leader_zmq_ack_url())
            .build()
            .map_err(to_pyerr)?;

        config.sanity_check().map_err(to_pyerr)?;

        let rt = get_current_tokio_handle();

        let leader =
            rt.block_on(async move { KvbmLeaderImpl::new(config).await.map_err(to_pyerr) })?;

        // Boot the Prometheus endpoint when DYN_KVBM_METRICS is set. Idempotent
        // across callers thanks to the OnceLock in `spawn_kvbm_metrics_once`, so
        // this is safe when a vLLM KvConnectorLeader is also running in-proc.
        let metrics = if kvbm_metrics_endpoint_enabled() {
            let m = spawn_kvbm_metrics_once();
            tracing::info!(
                "[kvbm] metrics endpoint enabled on :{} (sglang distributed leader)",
                parse_kvbm_metrics_port()
            );
            Some(m)
        } else {
            None
        };

        Ok(Self {
            leader: Arc::new(leader),
            drt,
            _metrics: metrics,
        })
    }
}

// ---------------------------------------------------------------------------
// Observer-mode Python helpers
//
// The sglang integration runs KVBM as an observer: sglang's HiRadixCache
// owns the actual bytes, and our Python `_patched_load` / `_patched_backup`
// wrappers see the transfers after the fact. Expose thin pyfunctions that
// increment the process-wide KVBM Prometheus counters so the /metrics
// endpoint reflects real sglang HiCache activity instead of staying at 0.
//
// Each helper is a no-op when DYN_KVBM_METRICS is not set (the global
// metrics registry was created with `create_endpoint=false`, so counters
// exist but the axum server doesn't — incrementing them is harmless).
// ---------------------------------------------------------------------------

/// Record `n` blocks moved device → host (sglang `backup_from_device_all_layer`).
#[pyfunction]
fn kvbm_record_offload_d2h(n: u64) {
    spawn_kvbm_metrics_once().offload_blocks_d2h.inc_by(n);
}

/// Record `n` blocks moved host → device (sglang `load_to_device_per_layer`).
/// Callers should bump this only once per unique block (not per layer).
#[pyfunction]
fn kvbm_record_onboard_h2d(n: u64) {
    spawn_kvbm_metrics_once().onboard_blocks_h2d.inc_by(n);
}

/// Record `n` blocks moved disk → device.
#[pyfunction]
fn kvbm_record_onboard_d2d(n: u64) {
    spawn_kvbm_metrics_once().onboard_blocks_d2d.inc_by(n);
}

/// Record `n` prefix tokens matched against the host pool.
#[pyfunction]
fn kvbm_record_matched_tokens(n: u64) {
    spawn_kvbm_metrics_once().matched_tokens.inc_by(n);
}

/// Set the host-cache hit-rate gauge (0.0 – 1.0).
#[pyfunction]
fn kvbm_record_host_hit_rate(rate: f64) {
    spawn_kvbm_metrics_once().host_cache_hit_rate.set(rate);
}

/// Set the disk-cache hit-rate gauge (0.0 – 1.0).
#[pyfunction]
fn kvbm_record_disk_hit_rate(rate: f64) {
    spawn_kvbm_metrics_once().disk_cache_hit_rate.set(rate);
}

/// Register the `kvbm_record_*` helpers on a pyo3 module.
pub fn register_metrics_pyfunctions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(kvbm_record_offload_d2h, m)?)?;
    m.add_function(wrap_pyfunction!(kvbm_record_onboard_h2d, m)?)?;
    m.add_function(wrap_pyfunction!(kvbm_record_onboard_d2d, m)?)?;
    m.add_function(wrap_pyfunction!(kvbm_record_matched_tokens, m)?)?;
    m.add_function(wrap_pyfunction!(kvbm_record_host_hit_rate, m)?)?;
    m.add_function(wrap_pyfunction!(kvbm_record_disk_hit_rate, m)?)?;
    Ok(())
}
