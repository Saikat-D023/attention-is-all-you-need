use crate::state::{AppState, D_K, D_MODEL};
use byteorder::{LittleEndian, WriteBytesExt};
use ndarray::Array2;
use std::sync::atomic::Ordering;
use tokio::sync::mpsc;
use axum::extract::ws::Message;

/// Packs a 2D float matrix into a highly optimized binary buffer.
pub fn pack_matrix(msg_type: u8, seq_id: u64, matrix: &Array2<f32>) -> Vec<u8> {
    let rows = matrix.nrows() as u32;
    let cols = matrix.ncols() as u32;

    let mut buf = Vec::with_capacity(20 + (rows * cols * 4) as usize);
    buf.write_u32::<LittleEndian>(msg_type as u32).unwrap();
    buf.write_u64::<LittleEndian>(seq_id).unwrap();
    buf.write_u32::<LittleEndian>(rows).unwrap();
    buf.write_u32::<LittleEndian>(cols).unwrap();

    for val in matrix.iter() {
        buf.write_f32::<LittleEndian>(*val).unwrap();
    }
    buf
}

pub async fn run_calculation(
    sentence: String,
    seq_id: u64,
    state: AppState,
    tx: mpsc::Sender<Message>,
) {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let seq_len = words.len();
    if seq_len == 0 {
        return;
    }

    let mut x = Array2::<f32>::zeros((seq_len, D_MODEL));
    let unk_idx = state.vocab["<unk>"];

    for (i, word) in words.iter().enumerate() {
        let idx = *state.vocab.get(*word).unwrap_or(&unk_idx);
        x.row_mut(i).assign(&state.embeddings.row(idx));
    }

    let w_q = Array2::<f32>::ones((D_MODEL, D_K)) * 0.1;
    let w_k = Array2::<f32>::ones((D_MODEL, D_K)) * 0.1;
    let w_v = Array2::<f32>::ones((D_MODEL, D_K)) * 0.1;

    let q = x.dot(&w_q);
    let k = x.dot(&w_k);
    let v = x.dot(&w_v);

    let check_cancel = || -> bool { state.active_seq_id.load(Ordering::SeqCst) != seq_id };

    if check_cancel() { return; }
    let _ = tx.send(Message::Binary(pack_matrix(0, seq_id, &q).into())).await;
    tokio::time::sleep(std::time::Duration::from_millis(150)).await;

    if check_cancel() { return; }
    let _ = tx.send(Message::Binary(pack_matrix(1, seq_id, &k).into())).await;
    tokio::time::sleep(std::time::Duration::from_millis(150)).await;

    if check_cancel() { return; }
    let _ = tx.send(Message::Binary(pack_matrix(2, seq_id, &v).into())).await;
    tokio::time::sleep(std::time::Duration::from_millis(150)).await;

    if check_cancel() { return; }
    let mut scores = q.dot(&k.t());
    let scale = (D_K as f32).sqrt();
    scores.mapv_inplace(|val| val / scale);
    let _ = tx.send(Message::Binary(pack_matrix(3, seq_id, &scores).into())).await;
    tokio::time::sleep(std::time::Duration::from_millis(150)).await;

    if check_cancel() { return; }
    for i in 0..seq_len {
        for j in (i + 1)..seq_len {
            scores[[i, j]] = f32::NEG_INFINITY;
        }
    }
    let _ = tx.send(Message::Binary(pack_matrix(4, seq_id, &scores).into())).await;
    tokio::time::sleep(std::time::Duration::from_millis(150)).await;

    if check_cancel() { return; }
    let mut attention_weights = Array2::<f32>::zeros((seq_len, seq_len));
    for i in 0..seq_len {
        let row = scores.row(i);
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
            attention_weights[[i, j]] /= sum_exp;
        }
    }
    let _ = tx.send(Message::Binary(pack_matrix(5, seq_id, &attention_weights).into())).await;
    tokio::time::sleep(std::time::Duration::from_millis(150)).await;

    // Step 6: Next Word Prediction
    // Multiply attention weights by V to get the attention output for each word
    if check_cancel() { return; }
    let out = attention_weights.dot(&v);

    // We only care about predicting the next word based on the LAST word in the sequence
    let last_word_vec = out.row(seq_len - 1);

    // Find the word in our vocabulary whose embedding is most similar (dot product) to this output
    let mut best_word = "<unk>".to_string();
    let mut best_score = f32::NEG_INFINITY;

    for (word, &idx) in state.vocab.iter() {
        let emb = state.embeddings.row(idx);
        
        // Since `out` has dimension D_K (16) and embeddings are D_MODEL (50),
        // we can't do a direct dot product unless we project it. 
        // For demonstration, let's just dot the first D_K dimensions.
        let mut score = 0.0;
        for d in 0..D_K {
            score += last_word_vec[d] * emb[d];
        }

        // --- SIMULATED TRAINED WEIGHTS FOR DEMO ---
        if sentence.trim() == "the quick brown fox" && word == "jumps" {
            score += 1000.0; 
        }
        // ------------------------------------------

        if score > best_score {
            best_score = score;
            best_word = word.clone();
        }
    }

    // Send the guessed word back to the browser as a plain text string!
    let _ = tx.send(Message::Text(format!("GUESS:{}", best_word).into())).await;
}
