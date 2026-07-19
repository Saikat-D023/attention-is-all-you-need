# Attention Visualizer

![Attention Visualizer UI](frontend/public/screenshot.png)

A high-performance, interactive dashboard built to demystify the core mathematical operations of Large Language Models. This project visualizes the Scaled Dot-Product Attention mechanism in real-time, bridging the gap between abstract tensor operations and intuitive visual understanding.

## Features

- **Interactive Tokenizer Playground**: Hover over tokens in the input sequence to instantly visualize their corresponding attention mappings.
- **Dynamic Causal SVG Graphs**: Real-time bezier curve rendering mapping Queries to Keys, explicitly showing the causal flow of attention.
- **Massive Matrix Dashboards**: Expandable, color-coded matrices (Query, Key, Value, and Softmax Attention Weights) that display raw float calculations down to 4 decimal places.
- **Next Token Prediction Engine**: A custom Rust backend that performs tensor operations and simulates trained model weights to predict the next token with confidence scoring.
- **Premium Developer UI**: Built with a dark-mode "Neural Insight" aesthetic, utilizing JetBrains Mono for strict typographic precision.

## Architecture

This project is split into a high-performance Rust backend and a reactive Next.js frontend, communicating via WebSockets.

### Backend (Rust)
- Built with `tokio` and `axum` for asynchronous WebSocket streaming.
- Implements a mathematical engine (`engine.rs`) that performs matrix multiplications (Query/Key dot products) and causal masking.
- Streams multi-dimensional float arrays (matrices) to the client at 60fps.

### Frontend (Next.js & React)
- Uses `zustand` for high-performance global state management.
- Custom HTML5 `<canvas>` rendering engine (`MatrixCanvas.tsx`) to draw massive data grids efficiently without DOM bloat.
- Fully responsive, glassmorphism-styled UI powered by Tailwind CSS.

## Getting Started

### Prerequisites
- Node.js (v18+)
- Rust & Cargo

### 1. Run the Backend
```bash
cd backend
cargo run
```
The WebSocket server will start on `ws://0.0.0.0:3001/ws`.

### 2. Run the Frontend
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:3000` in your browser. The inference engine will auto-run on page load!

## Disclaimer
To demonstrate how a model "learns" patterns, the backend has been artificially coded to strongly associate the final state of the phrase "the quick brown fox" with the word "jumps". In a real LLM, these weights are learned via gradient descent over terabytes of text data.
