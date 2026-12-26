import React from "react";
import { AlertCircle, BarChart3, CheckCircle2, Clock, ShieldCheck, Zap } from "lucide-react";
import type { EvalLatestResponse } from "../types";

interface EvalDashboardProps {
  data: EvalLatestResponse | null;
  loading: boolean;
}

const MODE_LABELS: Record<string, string> = {
  dense: "Dense Only",
  bm25: "BM25 Only",
  hybrid: "Hybrid (RRF)",
  hybrid_rerank: "Hybrid + Rerank",
  agent: "Full Agent",
};

export const EvalDashboard: React.FC<EvalDashboardProps> = ({ data, loading }) => {
  if (loading) {
    return (
      <div className="flex h-full items-center justify-center">
        <div className="glass-panel rounded-2xl px-8 py-6 text-sm text-cyan-200 animate-pulse-slow">
          Loading evaluation telemetry...
        </div>
      </div>
    );
  }

  if (!data || !data.available || !data.ablations.length) {
    return (
      <div className="flex h-full items-center justify-center p-6">
        <div className="glass-panel max-w-md rounded-2xl p-6 text-center space-y-3">
          <AlertCircle className="mx-auto h-8 w-8 text-amber-300" />
          <h2 className="text-lg font-semibold text-white">No Evaluation Run Found</h2>
          <p className="text-xs text-slate-300">
            Run <code className="rounded bg-white/10 px-1.5 py-0.5 font-mono text-cyan-300">python -m eval.run --compare</code>{" "}
            to generate the measured ablation table.
          </p>
        </div>
      </div>
    );
  }

  const bestAgent = data.ablations.find((r) => r.mode === "agent") ?? data.ablations[data.ablations.length - 1];
  const denseRow = data.ablations.find((r) => r.mode === "dense");
  const r5Lift = denseRow ? (bestAgent.recall_at_5 - denseRow.recall_at_5) * 100 : 0;

  return (
    <div className="h-full overflow-y-auto px-6 py-6">
      <div className="mx-auto max-w-6xl space-y-6">
        {/* Header */}
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <div className="inline-flex items-center gap-2 rounded-full border border-cyan-400/30 bg-cyan-500/10 px-3 py-1 text-[11px] font-mono text-cyan-200">
              <BarChart3 className="h-3.5 w-3.5" />
              EVALUATION OBSERVATORY · {data.question_count} GOLDEN QUESTIONS
            </div>
            <h1 className="mt-2 text-2xl font-bold tracking-tight text-white">
              Measured Ablation &amp; Quality Gate
            </h1>
            <p className="mt-1 text-xs text-slate-400">
              Split: <span className="font-mono text-slate-200">{data.split}</span> ({data.single_count} single-fact ·{" "}
              {data.multi_count} multi-doc · {data.unanswerable_count} unanswerable) · Backend:{" "}
              <span className="font-mono text-cyan-300">{data.embedder_backend}</span> /{" "}
              <span className="font-mono text-violet-300">{data.reranker_backend}</span>
            </p>
          </div>
          <div className="rounded-xl glass-chip px-3.5 py-2 text-[11px] font-mono text-emerald-300 flex items-center gap-2">
            <ShieldCheck className="h-4 w-4" />
            CI Gate Active (±0.05 tolerance)
          </div>
        </div>

        {/* Hero KPI cards */}
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <KpiCard
            icon={<Zap className="h-4 w-4 text-cyan-300" />}
            label="Agent Recall@5"
            value={`${(bestAgent.recall_at_5 * 100).toFixed(1)}%`}
            sub={`${r5Lift >= 0 ? "+" : ""}${r5Lift.toFixed(1)} pts vs Dense`}
            accent="from-cyan-400/20 to-transparent"
          />
          <KpiCard
            icon={<CheckCircle2 className="h-4 w-4 text-emerald-300" />}
            label="Citation Precision"
            value={`${(bestAgent.citation_precision * 100).toFixed(1)}%`}
            sub={`Faithfulness ${(bestAgent.faithfulness * 100).toFixed(1)}%`}
            accent="from-emerald-400/20 to-transparent"
          />
          <KpiCard
            icon={<ShieldCheck className="h-4 w-4 text-amber-300" />}
            label="Abstention Accuracy"
            value={`${(bestAgent.abstention_accuracy * 100).toFixed(1)}%`}
            sub={`Wrong refusal: ${(bestAgent.wrong_refusal_rate * 100).toFixed(1)}%`}
            accent="from-amber-400/20 to-transparent"
          />
          <KpiCard
            icon={<Clock className="h-4 w-4 text-violet-300" />}
            label="p95 Latency"
            value={`${bestAgent.p95_latency_ms.toFixed(1)} ms`}
            sub={`Cost $${bestAgent.cost_per_1k_usd.toFixed(3)} / 1K queries`}
            accent="from-violet-400/20 to-transparent"
          />
        </div>

        {/* Ablation Table */}
        <div className="glass-panel rounded-2xl overflow-hidden">
          <div className="border-b border-white/10 px-5 py-3.5 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-white">Ablation Matrix (Every Stage Measured)</h2>
            <span className="text-[11px] font-mono text-slate-400">
              {data.timestamp ? new Date(data.timestamp).toLocaleString() : ""}
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left font-mono text-xs">
              <thead className="bg-white/[0.04] text-[10px] uppercase tracking-wider text-slate-400">
                <tr>
                  <th className="px-4 py-3">Mode</th>
                  <th className="px-3 py-3 text-right">Recall@5</th>
                  <th className="px-3 py-3 text-right">Recall@10</th>
                  <th className="px-3 py-3 text-right">MRR</th>
                  <th className="px-3 py-3 text-right">Multi R@5</th>
                  <th className="px-3 py-3 text-right">Faith</th>
                  <th className="px-3 py-3 text-right">CitPrec</th>
                  <th className="px-3 py-3 text-right">AbstAcc</th>
                  <th className="px-3 py-3 text-right">WrongRef</th>
                  <th className="px-4 py-3 text-right">p95 ms</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/5">
                {data.ablations.map((row) => (
                  <tr
                    key={row.mode}
                    className={`transition hover:bg-white/[0.04] ${
                      row.mode === "agent" ? "bg-cyan-500/[0.06]" : ""
                    }`}
                  >
                    <td className="px-4 py-3 font-sans font-semibold text-white">
                      {MODE_LABELS[row.mode] || row.mode}
                    </td>
                    <td className="px-3 py-3 text-right text-cyan-300">{row.recall_at_5.toFixed(3)}</td>
                    <td className="px-3 py-3 text-right text-slate-300">{row.recall_at_10.toFixed(3)}</td>
                    <td className="px-3 py-3 text-right text-violet-300">{row.mrr.toFixed(3)}</td>
                    <td className="px-3 py-3 text-right text-sky-300">{row.multi_recall_at_5.toFixed(3)}</td>
                    <td className="px-3 py-3 text-right text-emerald-300">{row.faithfulness.toFixed(3)}</td>
                    <td className="px-3 py-3 text-right text-emerald-200">{row.citation_precision.toFixed(3)}</td>
                    <td className="px-3 py-3 text-right text-amber-300">{row.abstention_accuracy.toFixed(3)}</td>
                    <td className="px-3 py-3 text-right text-rose-300">{row.wrong_refusal_rate.toFixed(3)}</td>
                    <td className="px-4 py-3 text-right text-slate-300">{row.p95_latency_ms.toFixed(1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Visual Bar Comparison + Failure Analysis */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          <div className="glass-panel rounded-2xl p-5 space-y-4">
            <h3 className="text-sm font-semibold text-white">Recall@5 &amp; Multi-Hop Lift</h3>
            <div className="space-y-3">
              {data.ablations.map((row) => (
                <div key={row.mode} className="space-y-1">
                  <div className="flex justify-between text-[11px] font-mono">
                    <span className="text-slate-200">{MODE_LABELS[row.mode] || row.mode}</span>
                    <span className="text-cyan-300">
                      R@5 {row.recall_at_5.toFixed(3)} · Multi {row.multi_recall_at_5.toFixed(3)}
                    </span>
                  </div>
                  <div className="grid grid-cols-1 gap-1">
                    <div className="h-2 rounded-full bg-white/10 overflow-hidden">
                      <div
                        className="h-full rounded-full bg-gradient-to-r from-cyan-400 to-emerald-400"
                        style={{ width: `${Math.max(4, row.recall_at_5 * 100)}%` }}
                      />
                    </div>
                    <div className="h-1.5 rounded-full bg-white/10 overflow-hidden">
                      <div
                        className="h-full rounded-full bg-gradient-to-r from-violet-400 to-sky-400"
                        style={{ width: `${Math.max(4, row.multi_recall_at_5 * 100)}%` }}
                      />
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="glass-panel rounded-2xl p-5 space-y-4">
            <h3 className="text-sm font-semibold text-white">Failure Taxonomy (Full Agent vs Dense)</h3>
            <div className="grid grid-cols-2 gap-3">
              {(["chunking", "vocabulary_mismatch", "multi_hop", "generation"] as const).map((cat) => {
                const denseF = denseRow?.failures?.[cat] ?? 0;
                const agentF = bestAgent.failures?.[cat] ?? 0;
                return (
                  <div key={cat} className="rounded-xl bg-white/[0.04] p-3.5 border border-white/10">
                    <div className="text-[10px] font-mono uppercase tracking-wider text-slate-400">
                      {cat.replace("_", " ")}
                    </div>
                    <div className="mt-2 flex items-baseline gap-2 font-mono">
                      <span className="text-xl font-bold text-white">{agentF}</span>
                      <span className="text-[11px] text-slate-400">vs {denseF} (dense)</span>
                    </div>
                  </div>
                );
              })}
            </div>
            {data.judge_note && (
              <p className="rounded-xl border border-white/10 bg-white/[0.03] p-3 text-[11px] text-slate-400 leading-relaxed">
                <strong className="text-slate-200">Judge Transparency:</strong> {data.judge_note}
              </p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

const KpiCard: React.FC<{
  icon: React.ReactNode;
  label: string;
  value: string;
  sub: string;
  accent: string;
}> = ({ icon, label, value, sub, accent }) => (
  <div className={`glass-panel relative overflow-hidden rounded-2xl p-4 bg-gradient-to-br ${accent}`}>
    <div className="flex items-center justify-between">
      <span className="text-[11px] font-medium uppercase tracking-wider text-slate-400">{label}</span>
      {icon}
    </div>
    <div className="mt-2 font-mono text-2xl font-bold text-white">{value}</div>
    <div className="mt-1 text-[11px] text-slate-300">{sub}</div>
  </div>
);
