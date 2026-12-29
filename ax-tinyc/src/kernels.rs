//! Kernels in the kernel language. Compile them with `compile::Source`.

/// A matmul with FP4 weights and an FP8 scale for each 16 weights.
pub const MATMUL_NVFP4: &str = include_str!("../kernels/matmul_nvfp4.axk");
/// The sum of gated experts for one token.
pub const EXPERTS_NVFP4: &str = include_str!("../kernels/experts_nvfp4.axk");
/// The down and up projections of a low-rank mix of streams, with the gate and the mean.
pub const HYPER_MIX_NVFP4: &str = include_str!("../kernels/hyper_mix_nvfp4.axk");
/// Copies data on four cores each time that the host changes a counter.
pub const ECHO: &str = include_str!("../kernels/echo.axk");
