'use client';

import React, { useEffect, useState } from 'react';
import { useAttentionStore } from '@/store/useAttentionStore';
import MatrixCanvas from '@/components/MatrixCanvas';

const SENTENCE = "the quick brown fox";
const WORDS = SENTENCE.split(" ");

export default function NeuralInsight() {
  const { connect, sendWord, frames, guessedWord, hoveredQueryIndex, hoveredKeyIndex, setHoverIndices } = useAttentionStore();

  useEffect(() => {
    connect();
    // Auto-run inference after a short delay to ensure WebSocket is connected
    const t = setTimeout(() => {
      sendWord(SENTENCE);
    }, 500);
    return () => clearTimeout(t);
  }, [connect, sendWord]);

  const qFrame = frames[0] || { rows: 0, cols: 0, data: new Float32Array() };
  const kFrame = frames[1] || { rows: 0, cols: 0, data: new Float32Array() };
  const vFrame = frames[2] || { rows: 0, cols: 0, data: new Float32Array() };
  const attentionFrame = frames[5] || { rows: 0, cols: 0, data: new Float32Array() };

  return (
    <div className="min-h-screen w-full bg-[#161618] text-[#e0e0e0] font-mono flex flex-col items-center">
      
      {/* MAIN CONTENT */}
      <main className="w-full max-w-[120rem] p-10 flex flex-col gap-10 min-h-max pb-32">
        
        {/* HEADER */}
        <div className="flex justify-between items-start">
          <div>
            <h2 className="text-3xl font-bold text-white mb-2">Attention Visualizer</h2>
            <p className="text-gray-400 text-sm">Inspecting Query-Key dot products and normalized softmax distributions for "{SENTENCE}".</p>
          </div>
        </div>

        {/* INPUT SEQUENCE */}
        <div className="bg-[#1a1a1c] border border-white/5 rounded-xl p-8 relative">
          <div className="text-[10px] font-bold text-gray-500 uppercase tracking-widest mb-6">Input Sequence</div>
          <div className="flex flex-wrap gap-4">
            {WORDS.map((word, idx) => {
              const isQuery = hoveredQueryIndex === idx;
              const isKey = hoveredKeyIndex === idx;
              
              let borderClass = "border-white/10 text-gray-300 bg-black/40";
              if (isQuery && isKey) borderClass = "border-gradient-to-r from-[#00f2fe] to-[#a855f7] shadow-[0_0_15px_rgba(0,242,254,0.3)] text-white";
              else if (isQuery) borderClass = "border-[#00f2fe] shadow-[0_0_15px_rgba(0,242,254,0.3)] text-[#00f2fe]";
              else if (isKey) borderClass = "border-[#a855f7] shadow-[0_0_15px_rgba(168,85,247,0.3)] text-[#a855f7]";

              return (
                <div 
                  key={idx}
                  onMouseEnter={() => setHoverIndices(idx, null)}
                  onMouseLeave={() => setHoverIndices(null, null)}
                  className={`px-5 py-2.5 rounded-full border transition-all cursor-pointer text-sm ${borderClass}`}
                >
                  {word}
                </div>
              );
            })}
          </div>
          
          <div className="absolute bottom-6 right-8 flex gap-6 text-xs text-gray-500">
            <div className="flex items-center gap-2"><div className="w-3 h-3 rounded-full border border-[#00f2fe]"></div> Query (Current)</div>
            <div className="flex items-center gap-2"><div className="w-3 h-3 rounded-full border border-[#a855f7]"></div> Key (Attended)</div>
          </div>
        </div>

        {/* ATTENTION FLOW */}
        <div className="bg-[#1a1a1c] border border-white/5 rounded-xl p-8 relative h-[300px] flex justify-between overflow-hidden">
          <div className="w-32 flex flex-col justify-between relative z-10 py-4">
            <div className="text-[10px] text-center font-bold text-gray-500 uppercase tracking-widest absolute -top-4 w-full">Queries</div>
            {WORDS.map((w, i) => (
              <div key={`q-${i}`} className={`text-center py-2 border rounded-sm text-xs transition-colors z-10 bg-[#1a1a1c] ${hoveredQueryIndex === i ? 'border-[#00f2fe] text-[#00f2fe]' : 'border-white/5 text-gray-500 bg-black/20'}`}>
                {w}
              </div>
            ))}
          </div>

          {/* The SVG Connection Area */}
          <div className="absolute inset-0 pointer-events-none z-0" style={{ left: '160px', right: '160px' }}>
            <svg width="100%" height="100%" viewBox="0 0 1000 300" preserveAspectRatio="none">
              <defs>
                <linearGradient id="gradient" x1="0%" y1="0%" x2="100%" y2="0%">
                  <stop offset="0%" stopColor="#00f2fe" />
                  <stop offset="100%" stopColor="#a855f7" />
                </linearGradient>
                {/* Arrowhead marker */}
                <marker id="arrowhead" markerWidth="10" markerHeight="7" refX="9" refY="3.5" orient="auto">
                  <polygon points="0 0, 10 3.5, 0 7" fill="#a855f7" />
                </marker>
                <marker id="arrowhead-faint" markerWidth="10" markerHeight="7" refX="9" refY="3.5" orient="auto">
                  <polygon points="0 0, 10 3.5, 0 7" fill="rgba(255,255,255,0.15)" />
                </marker>
              </defs>

              {/* Background generic lines (causal only) */}
              {WORDS.map((_, qIdx) => 
                WORDS.map((_, kIdx) => {
                  const y1 = 44 + (qIdx * 62); 
                  const y2 = 44 + (kIdx * 62);
                  const isActive = hoveredQueryIndex === qIdx && hoveredKeyIndex === kIdx;
                  // Only draw causal lines (query can only attend to itself and previous words)
                  if (!isActive && qIdx >= kIdx) {
                    return (
                      <path 
                        key={`${qIdx}-${kIdx}`}
                        d={`M 0 ${y1} C 300 ${y1}, 700 ${y2}, 1000 ${y2}`}
                        fill="none"
                        stroke="rgba(255,255,255,0.15)"
                        strokeWidth="1.5"
                        markerEnd="url(#arrowhead-faint)"
                      />
                    );
                  }
                  return null;
                })
              )}

              {/* Active Highlighted Line */}
              {hoveredQueryIndex !== null && hoveredKeyIndex !== null && (
                <path 
                  d={`M 0 ${44 + (hoveredQueryIndex * 62)} C 300 ${44 + (hoveredQueryIndex * 62)}, 700 ${44 + (hoveredKeyIndex * 62)}, 1000 ${44 + (hoveredKeyIndex * 62)}`}
                  fill="none"
                  stroke="url(#gradient)"
                  strokeWidth="4"
                  markerEnd="url(#arrowhead)"
                  className="drop-shadow-[0_0_8px_rgba(0,242,254,0.8)]"
                />
              )}
            </svg>
          </div>

          <div className="w-32 flex flex-col justify-between relative z-10 py-4">
            <div className="text-[10px] text-center font-bold text-gray-500 uppercase tracking-widest absolute -top-4 w-full">Keys</div>
            {WORDS.map((w, i) => (
              <div key={`k-${i}`} className={`text-center py-2 border rounded-sm text-xs transition-colors z-10 bg-[#1a1a1c] ${hoveredKeyIndex === i ? 'border-[#a855f7] text-[#a855f7]' : 'border-white/5 text-gray-500 bg-black/20'}`}>
                {w}
              </div>
            ))}
          </div>
        </div>

        {/* MATRICES */}
        <div className="grid grid-cols-2 gap-10">
          <MatrixCanvas 
            label="Attention Weights (Softmax)"
            rows={attentionFrame.rows} 
            cols={attentionFrame.cols} 
            data={attentionFrame.data} 
            cellSize={40} 
            words={WORDS}
            isNxN={true}
            colorTheme="cyan"
            infoText="This matrix represents the final softmax attention distribution. The active column shows the percentage of attention the current Query word pays to every Key word. Notice it forms a causal triangle!"
          />
          <MatrixCanvas 
            label="Value Vectors (V)"
            rows={vFrame.rows} 
            cols={vFrame.cols} 
            data={vFrame.data} 
            cellSize={40}
            words={WORDS}
            colorTheme="purple"
            infoText="These are the actual embedding values that will be passed forward in the network, weighted by the attention percentages."
          />
        </div>
        
      </main>

      {/* FLOATING PREDICTION CARD */}
      {guessedWord && (
        <div className="fixed bottom-10 right-10 bg-[#121212] border border-[#00f2fe]/30 rounded-xl p-6 shadow-[0_10px_40px_rgba(0,0,0,0.8),0_0_20px_rgba(0,242,254,0.1)] z-50 flex gap-6 items-center w-[400px]">
           <div className="w-12 h-12 rounded-lg bg-[#00f2fe]/10 border border-[#00f2fe]/30 flex items-center justify-center text-[#00f2fe] shrink-0">
             <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><circle cx="12" cy="12" r="3"></circle><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1 0 2.83 2 2 0 0 1-2.83 0l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-2 2 2 2 0 0 1-2-2v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83 0 2 2 0 0 1 0-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1-2-2 2 2 0 0 1 2-2h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 0-2.83 2 2 0 0 1 2.83 0l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 2-2 2 2 0 0 1 2 2v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 0 2 2 0 0 1 0 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 2 2 2 2 0 0 1-2 2h-.09a1.65 1.65 0 0 0-1.51 1z"></path></svg>
           </div>
           <div className="flex-1">
             <div className="text-[10px] font-bold text-gray-500 uppercase tracking-widest mb-1 flex justify-between items-center">
               <span>Next Token Prediction</span>
               <span className="group relative cursor-pointer">
                 <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="16" x2="12" y2="12"></line><line x1="12" y1="8" x2="12.01" y2="8"></line></svg>
                 <div className="hidden group-hover:block absolute bottom-full right-0 mb-2 w-64 bg-zinc-800 text-gray-200 text-xs p-3 rounded shadow-lg border border-zinc-700 normal-case tracking-normal">
                   To demonstrate how a model "learns" patterns, the backend has been artificially coded to strongly associate the final state of the phrase "the quick brown fox" with the word "jumps".
                 </div>
               </span>
             </div>
             <div className="text-2xl font-bold text-white mb-2">"{guessedWord}"</div>
             <div className="w-full bg-white/10 h-1.5 rounded-full overflow-hidden relative">
               <div className="absolute top-0 left-0 bottom-0 w-[98.4%] bg-[#00f2fe] shadow-[0_0_10px_#00f2fe]"></div>
             </div>
             <div className="text-right text-[10px] text-[#00f2fe] font-bold mt-1">98.4% Confidence</div>
           </div>
        </div>
      )}

    </div>
  );
}
