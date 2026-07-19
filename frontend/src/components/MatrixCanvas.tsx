'use client';

import React, { useEffect, useRef, useState } from 'react';
import { useAttentionStore } from '../store/useAttentionStore';

interface MatrixCanvasProps {
  rows: number;
  cols: number;
  data: Float32Array;
  label: string;
  cellSize?: number;
  words?: string[];
  isNxN?: boolean;
  colorTheme?: 'cyan' | 'purple';
  infoText?: string;
}

export default function MatrixCanvas({ 
  rows, cols, data, label, cellSize = 16, words = [], isNxN = false, colorTheme = 'cyan', infoText = ""
}: MatrixCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const { hoveredQueryIndex, hoveredKeyIndex, setHoverIndices } = useAttentionStore();
  const [localHoverValue, setLocalHoverValue] = useState<number | null>(null);
  const [mousePos, setMousePos] = useState<{x: number, y: number} | null>(null);
  const [isExpanded, setIsExpanded] = useState(false);

  // If expanded, use a much larger cell size for the big view
  const currentCellSize = isExpanded ? 80 : cellSize;
  
  const marginLeft = words.length > 0 ? 80 : 0;
  const marginTop = isNxN && words.length > 0 ? 80 : 0;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    canvas.width = (cols * currentCellSize) + marginLeft;
    canvas.height = (rows * currentCellSize) + marginTop;

    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < data.length; i++) {
      if (data[i] > -99999 && data[i] < min) min = data[i];
      if (data[i] > -99999 && data[i] > max) max = data[i];
    }
    const range = max > min ? max - min : 1;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const fontStyle = isExpanded ? '14px monospace' : '10px monospace';

    // Draw Column Headers
    if (isNxN && words.length === cols) {
      ctx.save();
      ctx.font = fontStyle;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      for (let c = 0; c < cols; c++) {
        const isHovered = hoveredKeyIndex === c || (hoveredQueryIndex === c && hoveredKeyIndex === null);
        ctx.fillStyle = isHovered ? '#a855f7' : '#6b7280'; 
        
        const x = marginLeft + (c * currentCellSize) + (currentCellSize / 2);
        const y = marginTop - (isExpanded ? 16 : 8);
        ctx.translate(x, y);
        ctx.rotate(-Math.PI / 2);
        ctx.fillText(words[c], 0, 0);
        ctx.rotate(Math.PI / 2);
        ctx.translate(-x, -y);
      }
      ctx.restore();
    }

    // Draw Row Headers
    if (words.length === rows) {
      ctx.font = fontStyle;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      for (let r = 0; r < rows; r++) {
        const isHovered = hoveredQueryIndex === r;
        ctx.fillStyle = isHovered ? '#00f2fe' : '#6b7280';
        
        const x = marginLeft - (isExpanded ? 16 : 8);
        const y = marginTop + (r * currentCellSize) + (currentCellSize / 2);
        ctx.fillText(words[r], x, y);
      }
    }

    // Draw Matrix Cells
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const val = data[r * cols + c];
        const normalized = (val - min) / range;
        const cx = marginLeft + (c * currentCellSize);
        const cy = marginTop + (r * currentCellSize);
        
        const isRowHovered = hoveredQueryIndex === r;
        const isColHovered = isNxN && hoveredKeyIndex === c;
        const isFullyHovered = isRowHovered && (!isNxN || isColHovered);

        if (val < -99999) {
          ctx.fillStyle = '#0a0a0b'; 
        } else {
          const alpha = Math.max(0.1, normalized);
          if (colorTheme === 'cyan') {
            ctx.fillStyle = isFullyHovered ? '#00f2fe' : `rgba(0, 242, 254, ${alpha})`;
          } else {
            ctx.fillStyle = isFullyHovered ? '#a855f7' : `rgba(168, 85, 247, ${alpha})`;
          }
        }
        ctx.fillRect(cx, cy, currentCellSize, currentCellSize);
        
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.05)';
        ctx.lineWidth = 1;
        ctx.strokeRect(cx, cy, currentCellSize, currentCellSize);

        // Hover highlighting
        if (isRowHovered || isColHovered) {
           ctx.fillStyle = 'rgba(255, 255, 255, 0.05)';
           ctx.fillRect(cx, cy, currentCellSize, currentCellSize);
           
           if (isFullyHovered) {
             ctx.strokeStyle = '#fff';
             ctx.lineWidth = isExpanded ? 2 : 1;
             ctx.strokeRect(cx, cy, currentCellSize, currentCellSize);
           }
        }

        // Text inside cells
        if (currentCellSize >= 30) {
          if (isFullyHovered || (val >= -99999 && normalized > 0.6)) {
             ctx.fillStyle = '#000';
          } else {
             ctx.fillStyle = val < -99999 ? '#333' : '#a1a1aa';
          }
          
          ctx.font = isExpanded ? '18px monospace' : '10px monospace';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          let text = val < -99999 ? '' : val.toFixed(isExpanded ? 4 : 2);
          
          if (!isExpanded && text.startsWith('0.')) text = text.substring(1);
          if (!isExpanded && text.startsWith('-0.')) text = '-' + text.substring(2);

          ctx.fillText(text, cx + currentCellSize / 2, cy + currentCellSize / 2);
        }
      }
    }
  }, [rows, cols, data, currentCellSize, words, isNxN, marginLeft, marginTop, hoveredQueryIndex, hoveredKeyIndex, colorTheme, isExpanded]);

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    const gridX = x - marginLeft;
    const gridY = y - marginTop;

    setMousePos({ x: e.clientX, y: e.clientY });

    if (gridX >= 0 && gridX < cols * currentCellSize && gridY >= 0 && gridY < rows * currentCellSize) {
      const c = Math.floor(gridX / currentCellSize);
      const r = Math.floor(gridY / currentCellSize);
      setLocalHoverValue(data[r * cols + c]);
      if (isNxN) {
        setHoverIndices(r, c);
      } else {
        setHoverIndices(r, null);
      }
    } else {
      setLocalHoverValue(null);
      setHoverIndices(null, null);
    }
  };

  const handleMouseLeave = () => {
    setLocalHoverValue(null);
    setHoverIndices(null, null);
    setMousePos(null);
  };

  const renderContent = () => (
    <>
      <div className="flex items-center justify-between px-6 py-4 border-b border-white/5">
        <h3 className={`font-medium text-white ${isExpanded ? 'text-2xl' : 'text-sm'}`}>{label}</h3>
        <button 
          onClick={() => setIsExpanded(!isExpanded)}
          className={`flex items-center justify-center rounded bg-white/5 text-gray-400 hover:text-white hover:bg-white/10 transition-colors ${isExpanded ? 'w-10 h-10' : 'w-6 h-6'}`}
          title={isExpanded ? "Collapse" : "Expand"}
        >
           {isExpanded ? (
             <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><polyline points="4 14 10 14 10 20"></polyline><polyline points="20 10 14 10 14 4"></polyline><line x1="14" y1="10" x2="21" y2="3"></line><line x1="3" y1="21" x2="10" y2="14"></line></svg>
           ) : (
             <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><polyline points="15 3 21 3 21 9"></polyline><polyline points="9 21 3 21 3 15"></polyline><line x1="21" y1="3" x2="14" y2="10"></line><line x1="3" y1="21" x2="10" y2="14"></line></svg>
           )}
        </button>
      </div>
      
      {isExpanded && infoText && (
        <div className="px-8 py-6 bg-white/5 border-b border-white/5 text-gray-300 text-lg leading-relaxed max-w-4xl">
          {infoText}
        </div>
      )}
      
      <div className={`p-6 overflow-auto scrollbar-thin scrollbar-thumb-white/10 scrollbar-track-transparent flex justify-center ${isExpanded ? 'flex-1 items-center' : ''}`}>
        <canvas 
          ref={canvasRef} 
          className="block cursor-crosshair drop-shadow-2xl" 
          onMouseMove={handleMouseMove}
          onMouseLeave={handleMouseLeave}
        />
      </div>

      {localHoverValue !== null && mousePos && !isExpanded && (
        <div 
          className="fixed pointer-events-none z-[100] bg-[#121212] border border-white/10 text-white text-xs px-3 py-2 rounded shadow-2xl backdrop-blur-md transform -translate-x-1/2 -translate-y-[150%]"
          style={{ left: mousePos.x, top: mousePos.y }}
        >
          {localHoverValue < -99999 ? '-Infinity' : localHoverValue.toFixed(4)}
        </div>
      )}
    </>
  );

  if (isExpanded) {
    return (
      <div className="fixed inset-0 z-[100] bg-[#121212]/95 backdrop-blur-xl flex flex-col">
        {renderContent()}
      </div>
    );
  }

  return (
    <div className="flex flex-col bg-[#1a1a1c] rounded-xl border border-white/5 w-full overflow-hidden">
      {renderContent()}
    </div>
  );
}
