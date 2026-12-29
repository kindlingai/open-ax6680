//! Kernels in the kernel language. Compile them with `compile::Source`.

/// Files that the kernels here include.
pub const LIBRARY: &[(&str, &str)] = &[
    ("nvfp4.axk", include_str!("../kernels/nvfp4.axk")),
    ("hyper_mix.axk", include_str!("../kernels/hyper_mix.axk")),
    ("hyper_step.axk", include_str!("../kernels/hyper_step.axk")),
    ("gated_ffn.axk", include_str!("../kernels/gated_ffn.axk")),
    ("experts.axk", include_str!("../kernels/experts.axk")),
];

/// A matmul with FP4 weights and an FP8 scale for each 16 weights.
pub const MATMUL_NVFP4: &str = include_str!("../kernels/matmul_nvfp4.axk");
/// The sum of gated experts for one token.
pub const EXPERTS_NVFP4: &str = include_str!("../kernels/experts_nvfp4.axk");
/// The down and up projections of a low-rank mix of streams, with the gate and the mean.
pub const HYPER_MIX_NVFP4: &str = include_str!("../kernels/hyper_mix_nvfp4.axk");
/// Copies data on four cores each time that the host changes a counter.
pub const ECHO: &str = include_str!("../kernels/echo.axk");
/// The products of a Qwen4 step, for commands from the host.
pub const QWEN4_RESIDENT: &str = include_str!("../kernels/qwen4_resident.axk");
