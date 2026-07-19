use crate::state::{AppState, D_K, D_MODEL};
use byteorder::{LittleEndian, WriteBytesExt};
use ndarray::Array2;
use std::sync::atomic::Ordering;
use tokio::sync::mpsc;

/// Packs a 2D float matrix into a highly optimized binary buffer.
/// 
/// Tradeoff: Binary vs JSON.
/// JSON `[0.1, 0.2, ...]` is massive in string size and causes huge garbage collection lag in V8 (JavaScript) when parsed.
/// By packing raw memory bytes, the browser can map this directly into a `Float32Array` instantly.
/// 
/// Tradeoff: `LittleEndian` vs `BigEndian`.
/// We explicitly write `LittleEndian` because 99% of modern consumer CPUs (Intel, AMD, Apple Silicon M1/M2) use Little Endian.
/// The browser's native `DataView` reading will be significantly faster if the byte order matches the physical CPU hardware.
pub fn pack_matrix(msg_type: u8, seq_id: u64, matrix: &Array2<f32>) -> Vec<u8> {
    let rows = matrix.nrows() as u32;
    let cols = matrix.ncols() as u32;

    // Pre-allocate the exact memory size needed to prevent expensive reallocation during pushing.
    // 1 byte (msg_type) + 8 bytes (seq_id) + 4 bytes (rows) + 4 bytes (cols) = 17 byte header.
    // Each f32 is 4 bytes, so data size is (rows * cols * 4).
    let mut buf = Vec::with_capacity(17 + (rows * cols * 4) as usize);
    buf.write_u8(msg_type).unwrap();
    buf.write_u64::<LittleEndian>(seq_id).unwrap();
    buf.write_u32::<LittleEndian>(rows).unwrap();
    buf.write_u32::<LittleEndian>(cols).unwrap();

    // Loop through the matrix and write the raw IEEE 754 float bytes.
    for val in matrix.iter() {
        buf.write_f32::<LittleEndian>(*val).unwrap();
    }
    buf
}

/// The core Math Engine that calculates the Attention Mechanism.
/// 
/// Tradeoff: `mpsc::Sender` vs `Mutex` shared buffer.
/// We use a Multi-Producer Single-Consumer (`mpsc`) channel to stream frames back to the WebSocket.
/// This allows the math engine to just "fire and forget" the bytes into a pipe, rather than locking the WebSocket directly.
pub async fn run_calculation(
    sentence: String,
    seq_id: u64,
    state: AppState,
    tx: mpsc::Sender<Vec<u8>>,
) {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let seq_len = words.len();
    if seq_len == 0 {
        return;
    }

    // Allocate the input matrix (N x D_MODEL). 
    let mut x = Array2::<f32>::zeros((seq_len, D_MODEL));
    let unk_idx = state.vocab["<unk>"];

    for (i, word) in words.iter().enumerate() {
        let idx = *state.vocab.get(*word).unwrap_or(&unk_idx);
        x.row_mut(i).assign(&state.embeddings.row(idx));
    }

    // In a real model, these would be loaded from disk (the trained weights).
    let w_q = Array2::<f32>::ones((D_MODEL, D_K)) * 0.1;
    let w_k = Array2::<f32>::ones((D_MODEL, D_K)) * 0.1;
    let w_v = Array2::<f32>::ones((D_MODEL, D_K)) * 0.1;

    let q = x.dot(&w_q);
    let k = x.dot(&w_k);
    let v = x.dot(&w_v);

    // Closure to check if the user typed a new letter. 
    // `Ordering::SeqCst` ensures memory consistency across CPU cores.
    let check_cancel = || -> bool { state.active_seq_id.load(Ordering::SeqCst) != seq_id };

    // Step 0: Stream Q
    if check_cancel() { return; }
    let _ = tx.send(pack_matrix(0, seq_id, &q)).await;
    tokio::time::sleep(std::time::Duration::from_millis(150)).await;

    // Step 1: Stream K
    if check_cancel() { return; }
    let _ = tx.send(pack_matrix(1, seq_id, &k)).await;
    tokio::time::sleep(std::time::Duration::from_millis(150)).await;

    // Step 2: Stream V
    if check_cancel() { return; }
    let _ = tx.send(pack_matrix(2, seq_id, &v)).await;
    tokio::time::sleep(std::time::Duration::from_millis(150)).await;

    // Step 3: Stream Raw Scores (Q * K^T) / sqrt(d_k)
    if check_cancel() { return; }
    let mut scores = q.dot(&k.t());
    let scale = (D_K as f32).sqrt();
    scores.mapv_inplace(|val| val / scale); // Divide every element in-place to save memory allocations.
    let _ = tx.send(pack_matrix(3, seq_id, &scores)).await;
    tokio::time::sleep(std::time::Duration::from_millis(150)).await;

    // Step 4: Stream Masked Scores
    if check_cancel() { return; }
    for i in 0..seq_len {
        for j in (i + 1)..seq_len {
            scores[[i, j]] = f32::NEG_INFINITY; // Causal mask
        }
    }
    let _ = tx.send(pack_matrix(4, seq_id, &scores)).await;
    tokio::time::sleep(std::time::Duration::from_millis(150)).await;

    // Step 5: Stream Softmax Attention Weights
    if check_cancel() { return; }
    let mut attention_weights = Array2::<f32>::zeros((seq_len, seq_len));
    for i in 0..seq_len {
        let row = scores.row(i);
        
        // Numerically stable softmax: subtract the max value from everything to prevent `NaN` or `Infinity` overflows.
        let max_val = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        let mut sum_exp = 0.0;
        for j in 0..seq_len {
            let val = row[j];
            let exp_val = if val == f32::NEG_INFINITY {
                0.0
            } else {
                (val - max_val).exp()
            };
            attention_weights[[i, j]] = exp_val;
            sum_exp += exp_val;
        }
        for j in 0..seq_len {
            attention_weights[[i, j]] /= sum_exp; // Normalize to percentages between 0.0 and 1.0
        }
    }
    let _ = tx.send(pack_matrix(5, seq_id, &attention_weights)).await;
}
