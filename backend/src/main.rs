mod engine;
mod state;

use axum::{
    Router,
    extract::{
        State,
        ws::{Message, WebSocket, WebSocketUpgrade},
    },
    routing::get,
};
use engine::run_calculation;
use futures::{sink::SinkExt, stream::StreamExt};
use ndarray::Array2;
use state::{AppState, D_MODEL};
use std::{
    collections::HashMap,
    sync::{Arc, atomic::AtomicU64},
};
use tokio::sync::mpsc;

/// Entry point of the application.
///
/// Tradeoff: We use `axum` (built by the Tokio team) over `actix-web` or `warp`.
/// `axum` integrates flawlessly with Tokio's ecosystem and leverages the `tower` middleware stack.
/// It is currently the industry standard for production async Rust web servers.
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

    // The Router is thread-safe and passed to the Axum server.
    let app = Router::new()
        .route("/ws", get(ws_handler))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind("0.0.0.0:3001").await.unwrap();
    println!("Backend listening on ws://0.0.0.0:3001/ws");
    axum::serve(listener, app).await.unwrap();
}

/// Upgrades the standard HTTP GET request into a persistent WebSocket connection.
async fn ws_handler(
    ws: WebSocketUpgrade,
    State(state): State<AppState>,
) -> axum::response::Response {
    ws.on_upgrade(|socket| handle_socket(socket, state))
}

/// Manages the lifecycle of a single user's WebSocket connection.
async fn handle_socket(socket: WebSocket, state: AppState) {
    // Tradeoff: `socket.split()`
    // A WebSocket is bidirectional. If we didn't split it, we couldn't send data and receive data at the same time.
    // Splitting gives us a `sender` (to write bytes to the browser) and a `receiver` (to read incoming chat messages).
    let (mut sender, mut receiver) = socket.split();

    // We create a channel (`tx`, `rx`) to safely pipe bytes from the Math Engine into the WebSocket sender.
    let (tx, mut rx) = mpsc::channel::<Vec<u8>>(100);

    // Writer Task: Listens to the `rx` pipe and streams binary messages back to the client.
    // Tradeoff: `tokio::spawn` creates a lightweight "green thread". This runs infinitely in the background
    // independently of the reader loop below, ensuring our writes never block our reads.
    let writer_task = tokio::spawn(async move {
        while let Some(bytes) = rx.recv().await {
            if sender.send(Message::Binary(bytes.into())).await.is_err() {
                break; // Stop if the client closes the browser tab
            }
        }
    });

    // Reader loop: Listens for text typed by the user in the browser.
    while let Some(Ok(msg)) = receiver.next().await {
        if let Message::Text(sentence) = msg {
            // New sentence received! Bump the atomic ID.
            // Any old math loops checking `active_seq_id` will instantly see the mismatch and kill themselves.
            let seq_id = state
                .active_seq_id
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
                + 1;

            // We must clone the Arcs to pass them into the new background thread
            let tx_clone = tx.clone();
            let state_clone = state.clone();

            // Spawn the heavy math calculation in the background so the reader loop is instantly ready for the next letter typed.
            tokio::spawn(async move {
                run_calculation(sentence.to_string(), seq_id, state_clone, tx_clone).await;
            });
        }
    }

    // If the reader loop exits (e.g. user closed browser), kill the writer task to prevent memory leaks.
    writer_task.abort();
}
