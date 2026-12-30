//! Kernels in the kernel language. Compile them with `compile::Source`.

/// Files that a kernel can include or use for a command.
pub const LIBRARY: &[(&str, &str)] = &[
    ("nvfp4.axk", include_str!("../kernels/nvfp4.axk")),
    ("hyper_mix.axk", include_str!("../kernels/hyper_mix.axk")),
    ("experts.axk", include_str!("../kernels/experts.axk")),
    ("matmul_nvfp4.axk", MATMUL_NVFP4),
    ("product_nvfp4.axk", PRODUCT_NVFP4),
    ("recurrent_state_bf16.axk", RECURRENT_STATE_BF16),
    ("causal_conv_heads_bf16.axk", CAUSAL_CONV_HEADS_BF16),
    ("recurrent_solve_bf16.axk", RECURRENT_SOLVE_BF16),
    ("full_attention_bf16.axk", FULL_ATTENTION_BF16),
    ("experts_nvfp4.axk", EXPERTS_NVFP4),
    ("expert_slots_nvfp4.axk", EXPERT_SLOTS_NVFP4),
    ("expert_slots_vq4.axk", EXPERT_SLOTS_VQ4),
    ("hyper_mix_nvfp4.axk", HYPER_MIX_NVFP4),
    ("hyper_step_nvfp4.axk", HYPER_STEP_NVFP4),
    ("gated_block_nvfp4.axk", GATED_BLOCK_NVFP4),
];

/// A matmul with FP4 weights and an FP8 scale for each 16 weights.
pub const MATMUL_NVFP4: &str = include_str!("../kernels/matmul_nvfp4.axk");
/// The same product for 8 rows or fewer, with a factor for each output.
pub const PRODUCT_NVFP4: &str = include_str!("../kernels/product_nvfp4.axk");
/// Products with the recurrent state of linear attention, and the update of the state.
pub const RECURRENT_STATE_BF16: &str = include_str!("../kernels/recurrent_state_bf16.axk");
/// The results of linear attention for a batch of rows, from the products with the state.
pub const RECURRENT_SOLVE_BF16: &str = include_str!("../kernels/recurrent_solve_bf16.axk");
/// Causal attention with a cache of keys and values. It must be in a resident block.
pub const FULL_ATTENTION_BF16: &str = include_str!("../kernels/full_attention_bf16.axk");
/// The convolution, SiLU and norm of the inputs of linear attention.
pub const CAUSAL_CONV_HEADS_BF16: &str = include_str!("../kernels/causal_conv_heads_bf16.axk");
/// The sums of gated experts, with different experts for each row. It must be in a resident block.
pub const EXPERT_SLOTS_VQ4: &str = include_str!("../kernels/expert_slots_vq4.axk");
pub const EXPERT_SLOTS_NVFP4: &str = include_str!("../kernels/expert_slots_nvfp4.axk");
/// A gated block with its three products.
pub const GATED_BLOCK_NVFP4: &str = include_str!("../kernels/gated_block_nvfp4.axk");
/// A step of hyper-connections: the sum, the normalization and the mix.
pub const HYPER_STEP_NVFP4: &str = include_str!("../kernels/hyper_step_nvfp4.axk");
/// The sum of gated experts for one token.
pub const EXPERTS_NVFP4: &str = include_str!("../kernels/experts_nvfp4.axk");
/// The down and up projections of a low-rank mix of streams, with the gate and the mean.
pub const HYPER_MIX_NVFP4: &str = include_str!("../kernels/hyper_mix_nvfp4.axk");
/// Copies data on four cores each time that the host changes a counter.
pub const ECHO: &str = include_str!("../kernels/echo.axk");
/// The kernels of a Qwen4 step, in a resident block.
pub const QWEN4_RESIDENT: &str = include_str!("../kernels/qwen4_resident.axk");
