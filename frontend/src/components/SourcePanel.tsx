import React from "react";
import { BookOpen, ExternalLink, FileCode2, Layers, Table2, X } from "lucide-react";
import type { SourcePassage } from "../types";

interface SourcePanelProps {
  source: SourcePassage | null;
  onClose: () => void;
}

export const SourcePanel: React.FC<SourcePanelProps> = ({ source, onClose }) => {
  if (!source) return null;

  return (
    <aside className="glass-panel flex h-full w-full max-w-md flex-col rounded-2xl border border-emerald-400/20 overflow-hidden">
      <div className="flex items-center justify-between border-b border-white/10 px-5 py-3.5">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-emerald-500/15 text-emerald-300 border border-emerald-400/30">
            {source.chunk_type === "table" ? <Table2 className="h-4 w-4" /> : <BookOpen className="h-4 w-4" />}
          </div>
          <div>
            <div className="text-xs font-semibold uppercase tracking-wider text-emerald-300">
              {source.citation_index ? `Citation [${source.citation_index}] · Verified Source` : "Source Passage"}
            </div>
            <div className="text-[11px] font-mono text-slate-400">{source.id}</div>
          </div>
        </div>
        <button
          onClick={onClose}
          className="rounded-lg p-1.5 text-slate-400 transition hover:bg-white/10 hover:text-white"
          title="Close source panel"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      <div className="flex-1 overflow-y-auto p-5 space-y-4">
        <div>
          <h3 className="text-base font-semibold text-white">{source.title}</h3>
          <div className="mt-1.5 flex flex-wrap items-center gap-2 text-[11px] font-mono">
            <span className="rounded-full bg-cyan-500/15 px-2.5 py-0.5 text-cyan-300 border border-cyan-400/25">
              {source.version}
            </span>
            <span className="rounded-full bg-violet-500/15 px-2.5 py-0.5 text-violet-300 border border-violet-400/25 uppercase">
              {source.doc_format}
            </span>
            <span className="rounded-full bg-white/5 px-2.5 py-0.5 text-slate-300 border border-white/10">
              p.{source.page}
            </span>
            {source.date && <span className="text-slate-400">{source.date}</span>}
          </div>
        </div>

        <div className="flex items-start gap-2 rounded-xl bg-white/[0.04] px-3 py-2 text-xs text-slate-300 border border-white/10">
          <Layers className="mt-0.5 h-3.5 w-3.5 shrink-0 text-cyan-400" />
          <span className="font-mono leading-relaxed">{source.heading_path}</span>
        </div>

        {/* Retrieval score breakdown */}
        <div className="grid grid-cols-2 gap-2">
          <ScorePill label="Final Score" value={source.score} accent="text-emerald-300" />
          <ScorePill label="Dense Cosine" value={source.dense_score} rank={source.dense_rank} accent="text-cyan-300" />
          <ScorePill label="BM25 Keyword" value={source.bm25_score} rank={source.bm25_rank} accent="text-amber-300" />
          <ScorePill label="RRF / Rerank" value={source.rerank_score ?? source.rrf_score} accent="text-violet-300" />
        </div>

        {/* Highlighted exact source passage */}
        <div className="rounded-xl border border-emerald-400/30 bg-emerald-500/[0.06] p-4">
          <div className="mb-2 flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-emerald-300">
            <FileCode2 className="h-3.5 w-3.5" />
            Exact Passage Text
          </div>
          <pre className="whitespace-pre-wrap font-sans text-xs leading-relaxed text-slate-100">
            {source.text}
          </pre>
        </div>

        {source.source_url && (
          <a
            href={source.source_url}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 text-xs text-cyan-300 hover:text-cyan-200 transition"
          >
            <ExternalLink className="h-3.5 w-3.5" />
            {source.source_url}
          </a>
        )}
      </div>
    </aside>
  );
};

const ScorePill: React.FC<{ label: string; value: number | null; rank?: number | null; accent: string }> = ({
  label,
  value,
  rank,
  accent,
}) => (
  <div className="rounded-lg bg-white/[0.03] px-3 py-2 border border-white/10">
    <div className="text-[10px] uppercase tracking-wider text-slate-400">{label}</div>
    <div className={`mt-0.5 font-mono text-sm font-semibold ${accent}`}>
      {value !== null && value !== undefined ? value.toFixed(3) : "—"}
      {rank ? <span className="ml-1.5 text-[10px] text-slate-400">#{rank}</span> : null}
    </div>
  </div>
);
