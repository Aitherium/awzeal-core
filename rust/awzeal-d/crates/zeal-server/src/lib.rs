#![recursion_limit = "256"]
//! `zeal-server` — AitherOS Plane 1 native Rust continuous-batching inference daemon library.

pub mod audio;
pub mod backend;
pub mod config;
pub mod ephemeral_recall;
pub mod flux;
pub mod http;
pub mod loop_steer;
pub mod lora_manager;
pub mod nvml;
pub mod prefix_kv;
pub mod priority;
pub mod real_engine;
pub mod reflex_vision;
pub mod scheduler;
pub mod speculative;
pub mod stillness;
pub mod stream_parser;
pub mod train_plane;
pub mod vision;
pub mod worldmodel;
