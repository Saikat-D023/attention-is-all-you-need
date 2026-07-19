'use client';

import React from 'react';
import { useAttentionStore } from '../store/useAttentionStore';
import MatrixCanvas from './MatrixCanvas';

export default function AttentionVisualizer({ words }: { words: string[] }) {
  const frames = useAttentionStore((state) => state.frames);

  // Map of message types to human-readable labels
  const labelMap: Record<number, string> = {
    0: 'Query Matrix (Q)',
    1: 'Key Matrix (K)',
    2: 'Value Matrix (V)',
    3: 'Raw Scores (Q × K^T)',
    4: 'Masked Scores',
    5: 'Softmax Attention Weights',
  };

  const subtitleMap: Record<number, string> = {
    0: 'What each word is looking for',
    1: 'What each word contains (its identity)',
    2: 'The actual meaning the word will pass on',
    3: 'How strongly the words want to connect',
    4: "Hiding future words so the model can't cheat",
    5: 'The final percentages: where each word is focusing',
  };

  const getFrameData = (msgType: number) => frames[msgType];

  return (
    <div className="w-full max-w-6xl mx-auto flex flex-col gap-12 mt-12 px-4">
      {Object.keys(frames).length === 0 ? (
        <div className="flex items-center justify-center h-64 border border-dashed border-zinc-800 rounded-2xl bg-zinc-950/30">
          <p className="text-zinc-500 font-medium tracking-wide">Type a sentence to visualize attention...</p>
        </div>
      ) : (
        <>
          {/* Projections Row (Q, K, V) */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            {[0, 1, 2].map((type) => {
              const frame = getFrameData(type);
              if (!frame) return <div key={type} className="h-48 rounded-xl border border-dashed border-zinc-800/50 bg-zinc-900/10" />;
              return (
                <MatrixCanvas
                  key={type}
                  label={labelMap[type]}
                  subtitle={subtitleMap[type]}
                  rows={frame.rows}
                  cols={frame.cols}
                  data={frame.data}
                  cellSize={8}
                  words={words}
                  isNxN={false}
                />
              );
            })}
          </div>

          {/* Attention Mechanism Row */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            {[3, 4, 5].map((type) => {
              const frame = getFrameData(type);
              if (!frame) return <div key={type} className="h-48 rounded-xl border border-dashed border-zinc-800/50 bg-zinc-900/10" />;
              return (
                <MatrixCanvas
                  key={type}
                  label={labelMap[type]}
                  subtitle={subtitleMap[type]}
                  rows={frame.rows}
                  cols={frame.cols}
                  data={frame.data}
                  cellSize={48} // Larger cells for N x N score matrices
                  words={words}
                  isNxN={true}
                />
              );
            })}
          </div>
        </>
      )}
    </div>
  );
}
