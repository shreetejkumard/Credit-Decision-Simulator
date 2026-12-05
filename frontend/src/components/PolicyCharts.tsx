"use client";

import React, { useState } from "react";

export interface PolicyRow {
  cutoff: number;
  approved_count: number;
  default_count: number;
  approval_rate: number;
  bad_rate_approved: number;
  profit_per_1000: number;
  missing_income_approval_rate: number;
  passes_guardrails: boolean;
}

interface PolicyChartsProps {
  data: PolicyRow[];
  activeCutoff: number;
  recommendedCutoff: number;
  onSelectCutoff?: (cutoff: number) => void;
}

export function PolicyCharts({
  data,
  activeCutoff,
  recommendedCutoff,
  onSelectCutoff,
}: PolicyChartsProps) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  if (!data.length) return null;

  const w = 540;
  const h = 250;
  const pad = { top: 22, right: 22, bottom: 36, left: 72 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  const minC = data[0].cutoff;
  const maxC = data[data.length - 1].cutoff;
  const xPos = (c: number) =>
    pad.left + ((c - minC) / Math.max(maxC - minC, 0.001)) * plotW;

  const profits = data.map((d) => d.profit_per_1000);
  const minP = Math.min(...profits, 0);
  const maxP = Math.max(...profits, 1);
  const pPad = (maxP - minP) * 0.12 || 1000;
  const yP = (v: number) =>
    pad.top + plotH - ((v - (minP - pPad)) / (maxP - minP + 2 * pPad)) * plotH;

  const profitPath = data
    .map(
      (d, i) =>
        `${i === 0 ? "M" : "L"} ${xPos(d.cutoff).toFixed(1)} ${yP(d.profit_per_1000).toFixed(1)}`
    )
    .join(" ");

  const profitArea = `${profitPath} L ${xPos(maxC).toFixed(1)} ${(pad.top + plotH).toFixed(1)} L ${xPos(minC).toFixed(1)} ${(pad.top + plotH).toFixed(1)} Z`;

  const maxR = Math.max(
    ...data.map((d) => Math.max(d.approval_rate, d.bad_rate_approved)),
    0.2
  );
  const yR = (v: number) => pad.top + plotH - (v / maxR) * plotH;

  const approvalPath = data
    .map(
      (d, i) =>
        `${i === 0 ? "M" : "L"} ${xPos(d.cutoff).toFixed(1)} ${yR(d.approval_rate).toFixed(1)}`
    )
    .join(" ");

  const badRatePath = data
    .map(
      (d, i) =>
        `${i === 0 ? "M" : "L"} ${xPos(d.cutoff).toFixed(1)} ${yR(d.bad_rate_approved).toFixed(1)}`
    )
    .join(" ");

  const hovered = hoverIdx !== null ? data[hoverIdx] : null;

  const formatCompactInr = (val: number) => {
    const abs = Math.abs(val);
    const sign = val < 0 ? "-" : "";
    if (abs >= 100000) return `${sign}₹${(abs / 100000).toFixed(1)}L`;
    return `${sign}₹${Math.round(abs / 1000)}k`;
  };

  return (
    <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
      {/* Profit Curve */}
      <div className="rounded-2xl border border-[#E6E0D4] bg-white p-6 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
          <div>
            <h3 className="text-base font-semibold text-[#1F1D1A]">
              Expected Profit per 1,000 Applicants
            </h3>
            <p className="text-xs text-[#6E675F] mt-0.5">
              Profit climbs with more approvals, then drops when defaults outpace fees
            </p>
          </div>
          {hovered ? (
            <span className="text-xs font-mono px-2.5 py-1 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200 tabular-nums">
              Cut-off {hovered.cutoff.toFixed(2)} → ₹
              {Math.round(hovered.profit_per_1000).toLocaleString("en-IN")}
            </span>
          ) : (
            <span className="text-xs text-[#8C847A]">Hover or click points</span>
          )}
        </div>
        <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto overflow-visible">
          <defs>
            <linearGradient id="profitGradWarm" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#059669" stopOpacity="0.18" />
              <stop offset="100%" stopColor="#059669" stopOpacity="0.0" />
            </linearGradient>
          </defs>
          {[0, 0.25, 0.5, 0.75, 1].map((t) => {
            const val = minP - pPad + t * (maxP - minP + 2 * pPad);
            const y = yP(val);
            return (
              <g key={t}>
                <line
                  x1={pad.left}
                  x2={w - pad.right}
                  y1={y}
                  y2={y}
                  stroke="#EFECE4"
                />
                <text
                  x={pad.left - 8}
                  y={y + 4}
                  textAnchor="end"
                  className="fill-[#7A736A] text-[10px] font-mono"
                >
                  {formatCompactInr(val)}
                </text>
              </g>
            );
          })}

          <path d={profitArea} fill="url(#profitGradWarm)" />
          <path d={profitPath} fill="none" stroke="#059669" strokeWidth="2.5" />

          <line
            x1={xPos(recommendedCutoff)}
            x2={xPos(recommendedCutoff)}
            y1={pad.top}
            y2={pad.top + plotH}
            stroke="#0284C7"
            strokeDasharray="4 4"
            strokeWidth="1.5"
          />
          <line
            x1={xPos(activeCutoff)}
            x2={xPos(activeCutoff)}
            y1={pad.top}
            y2={pad.top + plotH}
            stroke="#D97706"
            strokeWidth="2.2"
          />

          {data.map((d, i) => (
            <circle
              key={d.cutoff}
              cx={xPos(d.cutoff)}
              cy={yP(d.profit_per_1000)}
              r={hoverIdx === i ? 6 : 3.5}
              fill={
                Math.abs(d.cutoff - activeCutoff) < 0.005
                  ? "#D97706"
                  : "#059669"
              }
              stroke="#FFFFFF"
              strokeWidth="1.5"
              className="cursor-pointer transition-all"
              onMouseEnter={() => setHoverIdx(i)}
              onMouseLeave={() => setHoverIdx(null)}
              onClick={() => onSelectCutoff?.(d.cutoff)}
            />
          ))}

          {data
            .filter((_, i) => i % 3 === 0 || i === data.length - 1)
            .map((d) => (
              <text
                key={d.cutoff}
                x={xPos(d.cutoff)}
                y={h - 8}
                textAnchor="middle"
                className="fill-[#7A736A] text-[10px] font-mono"
              >
                {d.cutoff.toFixed(2)}
              </text>
            ))}
        </svg>
        <div className="flex items-center gap-5 mt-3 text-xs text-[#6E675F]">
          <span className="flex items-center gap-1.5">
            <span className="w-3.5 h-0.5 bg-amber-600 inline-block" /> Your Selected Cut-off ({activeCutoff.toFixed(2)})
          </span>
          <span className="flex items-center gap-1.5">
            <span className="w-3.5 h-0.5 border-t-2 border-dashed border-sky-600 inline-block" /> Validation Optimal ({recommendedCutoff.toFixed(2)})
          </span>
        </div>
      </div>

      {/* Approval vs Default Rate Curve */}
      <div className="rounded-2xl border border-[#E6E0D4] bg-white p-6 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
          <div>
            <h3 className="text-base font-semibold text-[#1F1D1A]">
              Growth vs. Risk Trade-off
            </h3>
            <p className="text-xs text-[#6E675F] mt-0.5">
              Higher cut-offs approve more customers, but default rates rise
            </p>
          </div>
          {hovered ? (
            <span className="text-xs font-mono px-2.5 py-1 rounded-full bg-[#F7F4EE] text-[#1F1D1A] border border-[#E6E0D4] tabular-nums">
              Appr {(hovered.approval_rate * 100).toFixed(1)}% · Default {(hovered.bad_rate_approved * 100).toFixed(2)}%
            </span>
          ) : (
            <span className="text-xs text-[#8C847A]">Hover or click points</span>
          )}
        </div>
        <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto overflow-visible">
          {[0, 0.25, 0.5, 0.75, 1].map((t) => {
            const val = t * maxR;
            const y = yR(val);
            return (
              <g key={t}>
                <line
                  x1={pad.left}
                  x2={w - pad.right}
                  y1={y}
                  y2={y}
                  stroke="#EFECE4"
                />
                <text
                  x={pad.left - 8}
                  y={y + 4}
                  textAnchor="end"
                  className="fill-[#7A736A] text-[10px] font-mono"
                >
                  {(val * 100).toFixed(0)}%
                </text>
              </g>
            );
          })}

          <path d={approvalPath} fill="none" stroke="#0284C7" strokeWidth="2.5" />
          <path d={badRatePath} fill="none" stroke="#DC2626" strokeWidth="2.5" />

          <line
            x1={xPos(activeCutoff)}
            x2={xPos(activeCutoff)}
            y1={pad.top}
            y2={pad.top + plotH}
            stroke="#D97706"
            strokeWidth="2.2"
          />

          {data.map((d, i) => (
            <g key={d.cutoff}>
              <circle
                cx={xPos(d.cutoff)}
                cy={yR(d.approval_rate)}
                r={hoverIdx === i ? 5.5 : 3.2}
                fill="#0284C7"
                stroke="#FFFFFF"
                strokeWidth="1.2"
                className="cursor-pointer"
                onMouseEnter={() => setHoverIdx(i)}
                onMouseLeave={() => setHoverIdx(null)}
                onClick={() => onSelectCutoff?.(d.cutoff)}
              />
              <circle
                cx={xPos(d.cutoff)}
                cy={yR(d.bad_rate_approved)}
                r={hoverIdx === i ? 5.5 : 3.2}
                fill="#DC2626"
                stroke="#FFFFFF"
                strokeWidth="1.2"
                className="cursor-pointer"
                onMouseEnter={() => setHoverIdx(i)}
                onMouseLeave={() => setHoverIdx(null)}
                onClick={() => onSelectCutoff?.(d.cutoff)}
              />
            </g>
          ))}

          {data
            .filter((_, i) => i % 3 === 0 || i === data.length - 1)
            .map((d) => (
              <text
                key={d.cutoff}
                x={xPos(d.cutoff)}
                y={h - 8}
                textAnchor="middle"
                className="fill-[#7A736A] text-[10px] font-mono"
              >
                {d.cutoff.toFixed(2)}
              </text>
            ))}
        </svg>
        <div className="flex items-center gap-5 mt-3 text-xs text-[#6E675F]">
          <span className="flex items-center gap-1.5">
            <span className="w-3.5 h-0.5 bg-sky-600 inline-block" /> Approval Rate (%)
          </span>
          <span className="flex items-center gap-1.5">
            <span className="w-3.5 h-0.5 bg-red-600 inline-block" /> Approved Default Rate (%)
          </span>
        </div>
      </div>
    </div>
  );
}
