import { create } from 'zustand';

interface MatrixFrame {
  rows: number;
  cols: number;
  data: Float32Array;
}

interface AttentionState {
  sequenceId: number;
  // We map the msg_type (0-5) to the respective matrix frame.
  // 0: Q, 1: K, 2: V, 3: Raw Scores, 4: Masked Scores, 5: Softmax Attention
  frames: Record<number, MatrixFrame>;
  guessedWord: string | null;
  hoveredQueryIndex: number | null;
  hoveredKeyIndex: number | null;
  setHoverIndices: (queryIdx: number | null, keyIdx: number | null) => void;
  connect: () => void;
  sendWord: (word: string) => void;
  ws: WebSocket | null;
}

export const useAttentionStore = create<AttentionState>((set, get) => ({
  sequenceId: 0,
  frames: {},
  guessedWord: null,
  hoveredQueryIndex: null,
  hoveredKeyIndex: null,
  ws: null,

  setHoverIndices: (queryIdx, keyIdx) => set({ hoveredQueryIndex: queryIdx, hoveredKeyIndex: keyIdx }),
  
  sendWord: (sentence: string) => {
    const { ws } = get();
    if (ws && ws.readyState === WebSocket.OPEN) {
      set({ frames: {}, guessedWord: null });
      ws.send(sentence);
    }
  },

  connect: () => {
    const ws = new WebSocket('ws://localhost:3001/ws');
    
    // CRITICAL: Tell the browser to give us raw binary ArrayBuffers, not Blobs.
    // If it's a Blob, we'd have to use FileReader (which is async and slow).
    ws.binaryType = 'arraybuffer';

    ws.onmessage = (event) => {
      if (typeof event.data === 'string') {
        // This is a text message (e.g., the guessed word)
        if (event.data.startsWith('GUESS:')) {
          set({ guessedWord: event.data.substring(6) });
        }
        return;
      }

      // 1. Get the ArrayBuffer from the WebSocket
      const buffer = event.data as ArrayBuffer;
      
      // 2. Wrap it in a DataView to parse our 17-byte Rust header
      const view = new DataView(buffer);
      
      // Byte 0-3: msg_type (u32)
      const msgType = view.getUint32(0, true);
      
      // Byte 4-11: sequence_id (u64) - explicitly reading as Little-Endian (true)
      const seqId = Number(view.getBigUint64(4, true));
      
      // Byte 12-15: rows (u32)
      const rows = view.getUint32(12, true);
      
      // Byte 16-19: cols (u32)
      const cols = view.getUint32(16, true);

      // Fast path rejection: if this frame belongs to a cancelled typing sequence, drop it.
      if (seqId < get().sequenceId) return;

      // 3. ZERO-COPY MAGIC!
      // We start reading exactly at byte offset 20.
      // We pass the SAME underlying buffer memory directly into a Float32Array. 
      // V8 does not copy or allocate new memory here; it just slaps a float-shaped lens over the raw bytes!
      const dataOffset = 20;
      const floatArray = new Float32Array(buffer, dataOffset, rows * cols);

      set((state) => ({
        sequenceId: seqId,
        frames: {
          ...state.frames,
          [msgType]: { rows, cols, data: floatArray },
        },
      }));
    };
    
    set({ ws });
  },
}));
