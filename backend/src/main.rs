use axum::{
    Router,
    extract::{
        State,
        ws::{Message, WebSocket, WebSocketUpgrade},
    },
    routing::get,
};
use byteorder::{LittleEndian, WriteBytesExt};
use futures::{sink::SinkExt, stream::StreamExt};
use ndarray::Array2;
use std::{
    collections::HashMap,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};
use tokio::sync::mpsc;

const D_MODEL: usize = 50;
const D_K: usize = 16;

#[derive(Clone)]
struct AppState {
    vocab: Arc<HashMap<String, usize>>,
    embeddings: Arc<Array2<f32>>,
    active_seq_id: Arc<AtomicU64>,
}

#[tokio::main]
async fn main() {
    // 1. Initial Setup: Our Vocabulary Text Mapping
    let mut vocab = HashMap::new();
    let words = vec![
        "the",
        "quick",
        "brown",
        "fox",
        "jumps",
        "over",
        "lazy",
        "dog",
        "hello",
        "world",
        "deep",
        "learning",
        "neural",
        "network",
        "attention",
        "is",
        "all",
        "you",
        "need",
        "<unk>",
    ];

    for (i, &word) in words.iter().enumerate() {
        vocab.insert(word.to_string(), i);
    }

    // 2. Base Vectors: The Embedding Table
    let mut embeddings = Array2::<f32>::zeros((words.len(), D_MODEL));
    for (row_idx, mut row) in embeddings.rows_mut().into_iter().enumerate() {
        for (col_idx, val) in row.iter_mut().enumerate() {
            *val = ((row_idx as f32 * 1.3 + col_idx as f32 * 0.7) % 2.0 - 1.0) * 0.1;
        }
    }

    let state = AppState {
        vocab: Arc::new(vocab),
        embeddings: Arc::new(embeddings),
        active_seq_id: Arc::new(AtomicU64::new(0)),
    };

    let app = Router::new()
        .route("/ws", get(ws_handler))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind("0.0.0.0:3001").await.unwrap();
    println!("Phase 2 Backend listening on ws://0.0.0.0:3001/ws");
    axum::serve(listener, app).await.unwrap();
}

async fn ws_handler(
    ws: WebSocketUpgrade,
    State(state): State<AppState>,
) -> axum::response::Response {
    ws.on_upgrade(|socket| handle_socket(socket, state))
}

async fn handle_socket(socket: WebSocket, state: AppState) {
    let (mut sender, mut receiver) = socket.split();
    let (tx, mut rx) = mpsc::channel::<Vec<u8>>(100);

    // Writer Task: Streams binary messages back to the client
    let mut writer_task = tokio::spawn(async move {
        while let Some(bytes) = rx.recv().await {
            if sender.send(Message::Binary(bytes.into())).await.is_err() {
                break; // Client disconnected
            }
        }
    });

    // Reader loop
    while let Some(Ok(msg)) = receiver.next().await {
        if let Message::Text(sentence) = msg {
            // New sentence! Override the sequence ID.
            let seq_id = state.active_seq_id.fetch_add(1, Ordering::SeqCst) + 1;
            let tx_clone = tx.clone();
            let state_clone = state.clone();

            tokio::spawn(async move {
                run_calculation(sentence.to_string(), seq_id, state_clone, tx_clone).await;
            });
        }
    }

    writer_task.abort();
}

fn pack_matrix(msg_type: u8, seq_id: u64, matrix: &Array2<f32>) -> Vec<u8> {
    let rows = matrix.nrows() as u32;
    let cols = matrix.ncols() as u32;

    // 17-byte header format: [msg_type: u8][sequence_id: u64][rows: u32][cols: u32][data: f32[]]
    let mut buf = Vec::with_capacity(17 + (rows * cols * 4) as usize);
    buf.write_u8(msg_type).unwrap();
    buf.write_u64::<LittleEndian>(seq_id).unwrap();
    buf.write_u32::<LittleEndian>(rows).unwrap();
    buf.write_u32::<LittleEndian>(cols).unwrap();

    // Directly pack the floats in Little-Endian format
    for val in matrix.iter() {
        buf.write_f32::<LittleEndian>(*val).unwrap();
    }
    buf
}

async fn run_calculation(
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

    // Helper closure to drop calculation if overridden
    let check_cancel = || -> bool { state.active_seq_id.load(Ordering::SeqCst) != seq_id };

    // Step 0: Q
    if check_cancel() {
        return;
    }
    let _ = tx.send(pack_matrix(0, seq_id, &q)).await;
    tokio::time::sleep(std::time::Duration::from_millis(150)).await;

    // Step 1: K
    if check_cancel() {
        return;
    }
    let _ = tx.send(pack_matrix(1, seq_id, &k)).await;
    tokio::time::sleep(std::time::Duration::from_millis(150)).await;

    // Step 2: V
    if check_cancel() {
        return;
    }
    let _ = tx.send(pack_matrix(2, seq_id, &v)).await;
    tokio::time::sleep(std::time::Duration::from_millis(150)).await;

    // Step 3: Raw Scores (Q * K^T) / sqrt(d_k)
    if check_cancel() {
        return;
    }
    let mut scores = q.dot(&k.t());
    let scale = (D_K as f32).sqrt();
    scores.mapv_inplace(|val| val / scale);
    let _ = tx.send(pack_matrix(3, seq_id, &scores)).await;
    tokio::time::sleep(std::time::Duration::from_millis(150)).await;

    // Step 4: Causal Masking
    if check_cancel() {
        return;
    }
    for i in 0..seq_len {
        for j in (i + 1)..seq_len {
            scores[[i, j]] = f32::NEG_INFINITY;
        }
    }
    let _ = tx.send(pack_matrix(4, seq_id, &scores)).await;
    tokio::time::sleep(std::time::Duration::from_millis(150)).await;

    // Step 5: Softmax Attention Weights
    if check_cancel() {
        return;
    }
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
    let _ = tx.send(pack_matrix(5, seq_id, &attention_weights)).await;
}
