/**
 * 围棋棋盘组件
 */

import React, { useCallback, useMemo } from 'react';
import type { BoardState, Point } from '../types/game';
import './Board.css';

interface BoardProps {
  state: BoardState;
  onCellClick?: (point: Point) => void;
  disabled?: boolean;
  showCoordinates?: boolean;
  highlightLegal?: Point[];
}

// 星位坐标
const STAR_POINTS: Record<number, Point[]> = {
  9: [
    { row: 2, col: 2 }, { row: 2, col: 6 },
    { row: 4, col: 4 },
    { row: 6, col: 2 }, { row: 6, col: 6 },
  ],
  13: [
    { row: 3, col: 3 }, { row: 3, col: 9 },
    { row: 6, col: 6 },
    { row: 9, col: 3 }, { row: 9, col: 9 },
  ],
  19: [
    { row: 3, col: 3 }, { row: 3, col: 9 }, { row: 3, col: 15 },
    { row: 9, col: 3 }, { row: 9, col: 9 }, { row: 9, col: 15 },
    { row: 15, col: 3 }, { row: 15, col: 9 }, { row: 15, col: 15 },
  ],
};

// 列标签 (跳过 I)
const COL_LABELS = 'ABCDEFGHJKLMNOPQRST';

export const Board: React.FC<BoardProps> = ({
  state,
  onCellClick,
  disabled = false,
  showCoordinates = true,
  highlightLegal = [],
}) => {
  const { size, grid, lastMove, koPoint } = state;

  // 计算棋盘尺寸
  const cellSize = useMemo(() => {
    if (size <= 9) return 40;
    if (size <= 13) return 32;
    return 28;
  }, [size]);

  const boardSize = cellSize * (size - 1);
  const padding = cellSize;
  const totalSize = boardSize + padding * 2;

  // 星位
  const starPoints = useMemo(() => STAR_POINTS[size] || [], [size]);

  // 高亮合法点集合
  const legalSet = useMemo(() => {
    return new Set(highlightLegal.map(p => `${p.row},${p.col}`));
  }, [highlightLegal]);

  // 点击处理
  const handleClick = useCallback((row: number, col: number) => {
    if (disabled || !onCellClick) return;
    onCellClick({ row, col });
  }, [disabled, onCellClick]);

  // 渲染棋盘线
  const renderLines = () => {
    const lines = [];

    // 横线
    for (let i = 0; i < size; i++) {
      lines.push(
        <line
          key={`h-${i}`}
          x1={padding}
          y1={padding + i * cellSize}
          x2={padding + boardSize}
          y2={padding + i * cellSize}
          stroke="#8B7355"
          strokeWidth={i === 0 || i === size - 1 ? 2 : 1}
        />
      );
    }

    // 竖线
    for (let i = 0; i < size; i++) {
      lines.push(
        <line
          key={`v-${i}`}
          x1={padding + i * cellSize}
          y1={padding}
          x2={padding + i * cellSize}
          y2={padding + boardSize}
          stroke="#8B7355"
          strokeWidth={i === 0 || i === size - 1 ? 2 : 1}
        />
      );
    }

    return lines;
  };

  // 渲染星位
  const renderStarPoints = () => {
    return starPoints.map(({ row, col }) => (
      <circle
        key={`star-${row}-${col}`}
        cx={padding + col * cellSize}
        cy={padding + (size - 1 - row) * cellSize}
        r={4}
        fill="#8B7355"
      />
    ));
  };

  // 渲染坐标
  const renderCoordinates = () => {
    if (!showCoordinates) return null;

    const coords = [];
    const fontSize = Math.max(10, cellSize * 0.35);

    // 列标签 (上下)
    for (let i = 0; i < size; i++) {
      const label = COL_LABELS[i];
      coords.push(
        <text
          key={`col-top-${i}`}
          x={padding + i * cellSize}
          y={padding / 2}
          textAnchor="middle"
          dominantBaseline="middle"
          fontSize={fontSize}
          fill="#666"
        >
          {label}
        </text>,
        <text
          key={`col-bottom-${i}`}
          x={padding + i * cellSize}
          y={totalSize - padding / 2}
          textAnchor="middle"
          dominantBaseline="middle"
          fontSize={fontSize}
          fill="#666"
        >
          {label}
        </text>
      );
    }

    // 行标签 (左右)
    for (let i = 0; i < size; i++) {
      const label = (i + 1).toString();
      coords.push(
        <text
          key={`row-left-${i}`}
          x={padding / 2}
          y={padding + (size - 1 - i) * cellSize}
          textAnchor="middle"
          dominantBaseline="middle"
          fontSize={fontSize}
          fill="#666"
        >
          {label}
        </text>,
        <text
          key={`row-right-${i}`}
          x={totalSize - padding / 2}
          y={padding + (size - 1 - i) * cellSize}
          textAnchor="middle"
          dominantBaseline="middle"
          fontSize={fontSize}
          fill="#666"
        >
          {label}
        </text>
      );
    }

    return coords;
  };

  // 渲染交叉点（可点击区域）
  const renderIntersections = () => {
    const intersections = [];

    for (let row = 0; row < size; row++) {
      for (let col = 0; col < size; col++) {
        const x = padding + col * cellSize;
        const y = padding + (size - 1 - row) * cellSize;
        const stone = grid[row]?.[col] || 'empty';
        const isLegal = legalSet.has(`${row},${col}`);
        const isLastMove = lastMove?.row === row && lastMove?.col === col;
        const isKo = koPoint?.row === row && koPoint?.col === col;

        intersections.push(
          <g key={`cell-${row}-${col}`}>
            {/* 点击区域 */}
            <rect
              x={x - cellSize / 2}
              y={y - cellSize / 2}
              width={cellSize}
              height={cellSize}
              fill="transparent"
              cursor={!disabled && stone === 'empty' ? 'pointer' : 'default'}
              onClick={() => handleClick(row, col)}
            />

            {/* 合法落子点提示 */}
            {isLegal && stone === 'empty' && (
              <circle
                cx={x}
                cy={y}
                r={cellSize * 0.15}
                fill="rgba(0, 128, 0, 0.3)"
              />
            )}

            {/* 劫提示 */}
            {isKo && (
              <rect
                x={x - cellSize * 0.2}
                y={y - cellSize * 0.2}
                width={cellSize * 0.4}
                height={cellSize * 0.4}
                fill="rgba(255, 0, 0, 0.3)"
              />
            )}

            {/* 棋子 */}
            {stone !== 'empty' && (
              <>
                {/* 棋子阴影 */}
                <circle
                  cx={x + 2}
                  cy={y + 2}
                  r={cellSize * 0.43}
                  fill="rgba(0, 0, 0, 0.3)"
                />
                {/* 棋子主体 */}
                <circle
                  cx={x}
                  cy={y}
                  r={cellSize * 0.43}
                  fill={stone === 'black' ? '#1a1a1a' : '#f5f5f5'}
                  stroke={stone === 'black' ? '#000' : '#ccc'}
                  strokeWidth={1}
                />
                {/* 棋子高光 */}
                <circle
                  cx={x - cellSize * 0.15}
                  cy={y - cellSize * 0.15}
                  r={cellSize * 0.12}
                  fill={stone === 'black' ? 'rgba(255,255,255,0.2)' : 'rgba(255,255,255,0.8)'}
                />
                {/* 最后落子标记 */}
                {isLastMove && (
                  <circle
                    cx={x}
                    cy={y}
                    r={cellSize * 0.15}
                    fill={stone === 'black' ? '#fff' : '#000'}
                  />
                )}
              </>
            )}
          </g>
        );
      }
    }

    return intersections;
  };

  return (
    <div className="board-container">
      <svg
        width={totalSize}
        height={totalSize}
        className="board-svg"
      >
        {/* 棋盘背景 */}
        <rect
          x={0}
          y={0}
          width={totalSize}
          height={totalSize}
          fill="#DEB887"
          rx={4}
        />

        {/* 网格线 */}
        {renderLines()}

        {/* 星位 */}
        {renderStarPoints()}

        {/* 坐标 */}
        {renderCoordinates()}

        {/* 交叉点和棋子 */}
        {renderIntersections()}
      </svg>
    </div>
  );
};

export default Board;
