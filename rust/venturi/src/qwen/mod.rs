//! Qwen3.5 text: role admission, RoPE tables and the native runtime binding.

pub mod model;
pub mod rope;
pub mod source;
pub mod weights;

pub use model::{
    Activation, Generated, LoadOptions, NativeQwenModel, NativeQwenSession, SessionInfo,
    WeightMode,
};
pub use weights::QwenWeights;
