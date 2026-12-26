import React from "react";
import { Activity, AlertTriangle, CheckCircle2, Cpu, GitBranch, ShieldAlert, Timer, X } from "lucide-react";
import type { TracePayload } from "../types";

interface TraceDrawerProps {
  trace: TracePayload | null;
  onClose: () => void;
}

export const TraceDrawer: React.FC<TraceDrawerProps> = ({ trace, onClose }) => {
  if (!trace) return null;

  const maxStageMs = Math.max(1, ...trace.telemetry.stages.map((s) => s.duration_ms));

  return (
    <aside className="glass-panel flex h-full w-full max-w-lg flex-col rounded-2xl border border-cyan-400/20 overflow-hidden">
      <div className="flex items-center justify-between border-b border-white/10 px-5 py-3.5">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-cyan-500/15 text-cyan-300 border border-cyan-400/30">
            <Activity className="h-4 w-4" />
          </div>
          <div>
            <div className="text-xs font-semibold uppercase tracking-wider text-cyan-300">
              Retrieval Trace Drawer
            </div>
            <div className="text-[11px] font-mono text-slate-400">
              mode={trace.mode} · attempts={trace.attempts} · {trace.telemetry.total_latency_ms.toFixed(1)} ms
            </div>
          </div>
        </div>
        <button
          onClick={onClose}
          className="rounded-lg p-1.5 text-slate-400 transition hover:bg-white/10 hover:text-white"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      <div className="flex-1 overflow-y-auto p-5 space-y-5 text-xs">
        {/* Telemetry Summary Cards */}
        <div className="grid grid-cols-3 gap-2.5">
          <div className="rounded-xl bg-white/[0.04] p-3 border border-white/10">
            <div className="flex items-center gap-1 text-[10px] uppercase text-slate-400">
              <Timer className="h-3 w-3 text-cyan-400" /> Latency
            </div>
            <div className="mt-1 font-mono text-sm font-semibold text-white">
              {trace.telemetry.total_latency_ms.toFixed(1)} ms
            </div>
          </div>
          <div className="rounded-xl bg-white/[0.04] p-3 border border-white/10">
            <div className="flex items-center gap-1 text-[10px] uppercase text-slate-400">
              <Cpu className="h-3 w-3 text-violet-400" /> Tokens / Calls
            </div>
            <div className="mt-1 font-mono text-sm font-semibold text-white">
              {trace.telemetry.total_tokens} <span className="text-slate-400">/ {trace.telemetry.model_calls}</span>
            </div>
          </div>
          <div className="rounded-xl bg-white/[0.04] p-3 border border-white/10">
            <div className="text-[10px] uppercase text-slate-400">Est. Cost</div>
            <div className="mt-1 font-mono text-sm font-semibold text-emerald-300">
              ${trace.telemetry.estimated_cost_usd.toFixed(5)}
            </div>
          </div>
        </div>

        {/* Agent Decision Banner */}
        <div
          className={`rounded-xl p-3.5 border ${
            trace.abstained
              ? "border-amber-400/35 bg-amber-500/10 text-amber-100"
              : "border-emerald-400/30 bg-emerald-500/10 text-emerald-100"
          }`}
        >
          <div className="flex items-center gap-2 font-semibold">
            {trace.abstained ? (
              <ShieldAlert className="h-4 w-4 text-amber-300" />
            ) : (
              <CheckCircle2 className="h-4 w-4 text-emerald-300" />
            )}
            Decision: {trace.abstained ? "Abstain" : "Generate Cited Answer"}
            {trace.error_code && (
              <span className="ml-auto rounded bg-black/35 px-2 py-0.5 font-mono text-[10px]">
                {trace.error_code}
              </span>
            )}
          </div>
          <p className="mt-1 text-[11px] opacity-90">{trace.grade_reason || trace.route_reason}</p>
        </div>

        {/* Rewritten / Decomposed Queries */}
        <div>
          <div className="mb-2 flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-300">
            <GitBranch className="h-3.5 w-3.5 text-violet-400" />
            Queries ({trace.rewritten_queries.length})
            {trace.is_multi_part && (
              <span className="ml-2 rounded-full bg-violet-500/20 px-2 py-0.5 text-[9px] text-violet-200 border border-violet-400/30">
                DECOMPOSED
              </span>
            )}
          </div>
          <div className="space-y-1.5">
            {trace.rewritten_queries.map((q, idx) => (
              <div key={idx} className="rounded-lg bg-white/[0.04] px-3 py-2 font-mono text-[11px] text-slate-200 border border-white/10">
                <span className="mr-2 text-violet-300">Q{idx + 1}:</span>
                {q}
              </div>
            ))}
          </div>
        </div>

        {/* Stage Timing Bars */}
        <div>
          <div className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-300">
            Pipeline Stage Timings
          </div>
          <div className="space-y-2">
            {trace.telemetry.stages.map((s, i) => {
              const pct = Math.max(4, (s.duration_ms / maxStageMs) * 100);
              return (
                <div key={i} className="space-y-1">
                  <div className="flex justify-between font-mono text-[11px]">
                    <span className="text-slate-200">{s.stage}</span>
                    <span className="text-cyan-300">{s.duration_ms.toFixed(2)} ms</span>
                  </div>
                  <div className="h-1.5 w-full rounded-full bg-white/10 overflow-hidden">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-cyan-400 to-violet-400"
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Before vs After Rerank */}
        {trace.retrieval?.after_rerank && trace.retrieval.after_rerank.length > 0 && (
          <div>
            <div className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-300">
              Top Candidates After Rerank (vs RRF / Ranks)
            </div>
            <div className="overflow-hidden rounded-xl border border-white/10">
              <table className="w-full text-left font-mono text-[10px]">
                <thead className="bg-white/[0.06] text-slate-400">
                  <tr>
                    <th className="px-2.5 py-2">Chunk</th>
                    <th className="px-2 py-2 text-right">Dense</th>
                    <th className="px-2 py-2 text-right">BM25</th>
                    <th className="px-2 py-2 text-right">RRF</th>
                    <th className="px-2.5 py-2 text-right text-emerald-300">Rerank</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/5">
                  {trace.retrieval.after_rerank.map((row) => (
                    <tr key={row.id} className="hover:bg-white/[0.03]">
                      <td className="px-2.5 py-1.5 text-slate-200 truncate max-w-[140px]" title={row.id}>
                        {row.id}
                      </td>
                      <td className="px-2 py-1.5 text-right text-cyan-300">{row.dense_rank ? `#${row.dense_rank}` : "—"}</td>
                      <td className="px-2 py-1.5 text-right text-amber-300">{row.bm25_rank ? `#${row.bm25_rank}` : "—"}</td>
                      <td className="px-2 py-1.5 text-right text-violet-300">{row.rrf_score.toFixed(3)}</td>
                      <td className="px-2.5 py-1.5 text-right font-semibold text-emerald-300">
                        {row.rerank_score.toFixed(3)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* Citation Verification Results */}
        {trace.verification.length > 0 && (
          <div>
            <div className="mb-2 flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-slate-300">
              <span>Citation Verification Pass</span>
              <span className="font-mono text-emerald-300">
                Precision: {(trace.citation_precision * 100).toFixed(0)}%
              </span>
            </div>
            <div className="space-y-2">
              {trace.verification.map((v, idx) => (
                <div
                  key={idx}
                  className={`rounded-lg border p-2.5 ${
                    v.supported
                      ? "border-emerald-400/25 bg-emerald-500/[0.06]"
                      : "border-rose-400/30 bg-rose-500/[0.08]"
                  }`}
                >
                  <div className="flex items-center justify-between text-[10px] font-mono">
                    <span className={v.supported ? "text-emerald-300" : "text-rose-300"}>
                      [{v.citation}] {v.supported ? "SUPPORTED" : "FLAGGED"}
                    </span>
                    <span className="text-slate-400">overlap={v.overlap_score.toFixed(2)}</span>
                  </div>
                  <p className="mt-1 text-[11px] text-slate-200 line-clamp-2">{v.sentence}</p>
                </div>
              ))}
            </div>
          </div>
        )}

        {trace.retrieval?.dense_candidates?.length === 0 && trace.retrieval?.bm25_candidates?.length === 0 && (
          <div className="flex items-center gap-2 rounded-lg bg-amber-500/10 p-3 text-amber-200 border border-amber-400/25">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            <span>No candidates matched from either retriever.</span>
          </div>
        )}
      </div>
    </aside>
  );
};
