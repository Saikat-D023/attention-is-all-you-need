use ndarray::Array2;
use std::collections::HashMap;
use std::sync::{atomic::AtomicU64, Arc};

// Tradeoff: We use hardcoded constants for D_MODEL (embedding dimension) and D_K (key/query dimension).
// In a real production system, these would be loaded from a config or model metadata file.
// We hardcode them here to keep the matrix math explicit and easy to follow.
pub const D_MODEL: usize = 50;
pub const D_K: usize = 16;

/// `AppState` represents the global state of our application shared across all connections.
/// 
/// Tradeoff: `#[derive(Clone)]` allows us to cheaply clone the state for every new WebSocket connection.
/// Notice that the fields are wrapped in `Arc` (Atomic Reference Counted).
/// Why `Arc`? 
/// 1. We could clone the `HashMap` and `Array2` for every user, but that wastes immense RAM.
/// 2. We could use a standard reference `&`, but managing lifetimes across async `tokio` tasks is extremely difficult.
/// 3. We use `Arc` to share a single copy of the embeddings in the heap. The CPU just increments a thread-safe counter when a new user connects. Zero data copying!
#[derive(Clone)]
pub struct AppState {
    pub vocab: Arc<HashMap<String, usize>>,
    pub embeddings: Arc<Array2<f32>>,
    
    // Tradeoff: `AtomicU64` vs `Mutex<u64>`
    // We need a way to track the "active" calculation so we can cancel old loops when the user types a new letter.
    // A `Mutex` would lock the thread and block other operations just to read a number.
    // `AtomicU64` uses hardware-level CPU instructions to read/write the number instantly without locking the thread.
    // This is perfect for high-frequency cancellation checks.
    pub active_seq_id: Arc<AtomicU64>,
}
