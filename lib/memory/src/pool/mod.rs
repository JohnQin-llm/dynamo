// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Memory pool for efficient device memory allocation in hot paths.

#[cfg(feature = "cuda")]
pub mod cuda;

#[cfg(feature = "rocm")]
pub mod hip;

#[cfg(feature = "cuda")]
pub use cuda::{CudaMemPool, CudaMemPoolBuilder};

#[cfg(feature = "rocm")]
pub use hip::{HipMemPool, HipMemPoolBuilder};
