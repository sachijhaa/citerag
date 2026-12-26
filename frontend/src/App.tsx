import React, { Suspense, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  BarChart3,
  Columns2,
  Database,
  Globe,
  MessageSquare,
  Send,
  ShieldAlert,
  Sparkles,
  ThumbsDown,
  ThumbsUp,
} from "lucide-react";
import { fetchChunk, fetchEvalLatest, fetchGraph, fetchHealth, streamAsk, submitFeedback } from "./api";
import { CitedAnswer } from "./components/CitedAnswer";
import { KnowledgeUniverse3D } from "./components/KnowledgeUniverse3D";
import { SourcePanel } from "./components/SourcePanel";
import { TraceDrawer } from "./components/TraceDrawer";
import type {
  ChatTurn,
  EvalLatestResponse,
  GraphNode,
  HealthInfo,
  KnowledgeGraphData,
  RetrievalMode,
  SourcePassage,
  TracePayload,
} from "./types";

// Lazy-load the Eval Dashboard route as recommended in the architecture spec
const LazyEvalDashboard = React.lazy(() =>
  import("./components/EvalDashboard").then((m) => ({ default: m.EvalDashboard }))
);

type ActiveView = "copilot" | "atlas" | "eval";

const MODES: Array<{ value: RetrievalMode; label: string }> = [
  { value: "dense", label: "Dense" },
  { value: "bm25", label: "BM25" },
  { value: "hybrid", label: "Hybrid" },
  { value: "hybrid_rerank", label: "Hybrid+Rerank" },
  { value: "agent", label: "Full Agent" },
];

const SAMPLE_PROMPTS = [
  { label: "Error Code CRAG-212", q: "What does error code CRAG-212 signify and how does v2.0 enforce it?" },
  { label: "Compare v1.0 vs v2.0", q: "Compare chunking strategy, temperature, and retrieval mode between CiteRAG v1.0 and v2.0." },
  { label: "Free-Tier Limits", q: "What are the RAM limits for Hugging Face Spaces and Qdrant Cloud free tier?" },
  { label: "Test Abstention", q: "What is the enterprise SaaS pricing tier per seat for CiteRAG Cloud?" },
];

export function App() {
  const [view, setView] = useState<ActiveView>("copilot");
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [graph, setGraph] = useState<KnowledgeGraphData | null>(null);
  const [evalData, setEvalData] = useState<EvalLatestResponse | null>(null);
  const [evalLoading, setEvalLoading] = useState(false);

  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<RetrievalMode>("agent");
  const [compareMode, setCompareMode] = useState(false);
  const [secondMode, setSecondMode] = useState<RetrievalMode>("dense");
  const [filterDocId, setFilterDocId] = useState<string | null>(null);

  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [compareTurn, setCompareTurn] = useState<ChatTurn | null>(null);
  const [selectedSource, setSelectedSource] = useState<SourcePassage | null>(null);
  const [selectedTrace, setSelectedTrace] = useState<TracePayload | null>(null);
  const [isStreaming, setIsStreaming] = useState(false);

  const chatEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    fetchHealth().then(setHealth).catch(() => setHealth(null));
    fetchGraph().then(setGraph).catch(() => setGraph(null));
  }, []);

  useEffect(() => {
    if (view === "eval" && !evalData && !evalLoading) {
      setEvalLoading(true);
      fetchEvalLatest()
        .then(setEvalData)
        .finally(() => setEvalLoading(false));
    }
  }, [view, evalData, evalLoading]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [turns.length, isStreaming]);

  const latestTurn = turns[turns.length - 1] ?? null;
  const highlightedChunkIds = useMemo(() => {
    if (selectedSource) return [selectedSource.id];
    if (!latestTurn) return [];
    return latestTurn.sources.slice(0, 5).map((s) => s.id);
  }, [latestTurn, selectedSource]);

  const runQuery = async (text: string) => {
    const q = text.trim();
    if (!q || isStreaming) return;
    setQuestion("");
    setSelectedSource(null);
    setSelectedTrace(null);
    setIsStreaming(true);

    const turnId = `t-${Date.now()}`;
    const newTurn: ChatTurn = {
      id: turnId,
      question: q,
      mode,
      answer: "",
      sources: [],
      trace: null,
      statusMessage: "Starting pipeline...",
      streaming: true,
      abstained: false,
      errorCode: null,
    };
    setTurns((prev) => [...prev, newTurn]);

    const updatePrimary = (updater: (t: ChatTurn) => ChatTurn) => {
      setTurns((prev) => prev.map((t) => (t.id === turnId ? updater(t) : t)));
    };

    const tasks: Promise<void>[] = [
      streamAsk(
        q,
        mode,
        {
          onStatus: (_stage, message) => updatePrimary((t) => ({ ...t, statusMessage: message })),
          onSources: (p) =>
            updatePrimary((t) => ({
              ...t,
              id: p.answer_id || t.id,
              sources: p.sources,
              abstained: p.abstained,
              errorCode: p.error_code,
            })),
          onToken: (tok) => updatePrimary((t) => ({ ...t, answer: t.answer + tok })),
          onTrace: (tr) => {
            updatePrimary((t) => ({ ...t, trace: tr }));
            setSelectedTrace(tr);
          },
          onDone: (d) =>
            updatePrimary((t) => ({
              ...t,
              id: d.answer_id || t.id,
              streaming: false,
              statusMessage: "",
              abstained: d.abstained,
              errorCode: d.error_code,
            })),
          onError: (err) =>
            updatePrimary((t) => ({
              ...t,
              streaming: false,
              statusMessage: "",
              answer: t.answer || `Error: ${err}`,
            })),
        },
        { docIds: filterDocId ? [filterDocId] : undefined }
      ),
    ];

    if (compareMode) {
      const cmpId = `cmp-${Date.now()}`;
      setCompareTurn({
        id: cmpId,
        question: q,
        mode: secondMode,
        answer: "",
        sources: [],
        trace: null,
        statusMessage: "Running comparison mode...",
        streaming: true,
        abstained: false,
        errorCode: null,
      });
      tasks.push(
        streamAsk(
          q,
          secondMode,
          {
            onStatus: (_s, m) => setCompareTurn((t) => (t ? { ...t, statusMessage: m } : t)),
            onSources: (p) =>
              setCompareTurn((t) =>
                t ? { ...t, id: p.answer_id || t.id, sources: p.sources, abstained: p.abstained, errorCode: p.error_code } : t
              ),
            onToken: (tok) => setCompareTurn((t) => (t ? { ...t, answer: t.answer + tok } : t)),
            onTrace: (tr) => setCompareTurn((t) => (t ? { ...t, trace: tr } : t)),
            onDone: (d) =>
              setCompareTurn((t) =>
                t ? { ...t, streaming: false, statusMessage: "", abstained: d.abstained, errorCode: d.error_code } : t
              ),
            onError: (err) =>
              setCompareTurn((t) => (t ? { ...t, streaming: false, statusMessage: "", answer: `Error: ${err}` } : t)),
          },
          { docIds: filterDocId ? [filterDocId] : undefined }
        )
      );
    } else {
      setCompareTurn(null);
    }

    await Promise.allSettled(tasks);
    setIsStreaming(false);
  };

  const handleFeedback = async (turnId: string, rating: "up" | "down") => {
    setTurns((prev) => prev.map((t) => (t.id === turnId ? { ...t, feedback: rating } : t)));
    try {
      await submitFeedback(turnId, rating);
    } catch {
      // Non-blocking
    }
  };

  const handleSelect3DNode = async (node: GraphNode) => {
    if (node.type === "chunk") {
      try {
        const full = await fetchChunk(node.id);
        setSelectedSource({
          ...full,
          score: 1.0,
          source: "atlas",
          dense_score: null,
          bm25_score: null,
          rrf_score: null,
          rerank_score: null,
          dense_rank: null,
          bm25_rank: null,
        });
      } catch {
        // Ignore
      }
    } else {
      setFilterDocId((prev) => (prev === node.doc_id ? null : node.doc_id));
    }
  };

  return (
    <div className="relative h-screen w-screen overflow-hidden text-slate-100">
      {/* Live 3D Spatial Knowledge Universe Backdrop */}
      <div className={`absolute inset-0 transition-opacity duration-500 ${view === "atlas" ? "opacity-100" : view === "copilot" ? "opacity-55" : "opacity-25"}`}>
        <KnowledgeUniverse3D
          graph={graph}
          highlightedChunkIds={highlightedChunkIds}
          abstained={Boolean(latestTurn?.abstained)}
          isStreaming={isStreaming}
          filterDocId={filterDocId}
          interactive={view === "atlas"}
          onSelectNode={handleSelect3DNode}
        />
      </div>

      {/* Foreground Glass Chrome */}
      <div className="pointer-events-none relative z-10 flex h-full flex-col">
        {/* Top Navigation Bar */}
        <header className="pointer-events-auto flex items-center justify-between px-5 py-3">
          <div className="flex items-center gap-3 glass-panel rounded-2xl px-4 py-2">
            <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-gradient-to-br from-cyan-400 to-violet-500 text-slate-950 font-bold shadow-lg shadow-cyan-500/25">
              C
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-sm font-bold tracking-tight text-white">CiteRAG</span>
                <span className="rounded-full bg-cyan-500/15 px-2 py-0.5 font-mono text-[9px] text-cyan-300 border border-cyan-400/25">
                  3D OBSERVATORY
                </span>
              </div>
              <div className="text-[10px] font-mono text-slate-400">
                {health ? `${health.document_count} docs · ${health.chunk_count} chunks · ${health.llm_provider}` : "Connecting to API..."}
              </div>
            </div>
          </div>

          <nav className="flex items-center gap-1 glass-panel rounded-2xl p-1">
            <NavTab active={view === "copilot"} onClick={() => setView("copilot")} icon={<MessageSquare className="h-3.5 w-3.5" />} label="Copilot" />
            <NavTab active={view === "atlas"} onClick={() => setView("atlas")} icon={<Globe className="h-3.5 w-3.5" />} label="3D Atlas" />
            <NavTab active={view === "eval"} onClick={() => setView("eval")} icon={<BarChart3 className="h-3.5 w-3.5" />} label="Eval Observatory" />
          </nav>

          <div className="hidden md:flex items-center gap-2 glass-panel rounded-2xl px-3.5 py-2 text-[11px] font-mono text-emerald-300">
            <span className="h-2 w-2 rounded-full bg-emerald-400 animate-pulse" />
            {health?.index_loaded ? "INDEX ONLINE" : "WARMING UP"}
          </div>
        </header>

        {/* Main Workspace */}
        <main className="pointer-events-auto relative flex-1 overflow-hidden px-5 pb-4">
          {view === "copilot" && (
            <div className="flex h-full gap-4">
              {/* Left / Center Chat & Comparison Column */}
              <div className="flex flex-1 flex-col gap-3 min-w-0">
                {/* Mode & Comparison Control Bar */}
                <div className="glass-panel flex flex-wrap items-center justify-between gap-2 rounded-2xl px-4 py-2">
                  <div className="flex flex-wrap items-center gap-1">
                    {MODES.map((m) => (
                      <button
                        key={m.value}
                        onClick={() => setMode(m.value)}
                        className={`rounded-lg px-2.5 py-1 text-[11px] font-medium transition ${
                          mode === m.value
                            ? "bg-cyan-500/25 text-cyan-200 border border-cyan-400/45 glow-cyan"
                            : "text-slate-400 hover:text-white hover:bg-white/5 border border-transparent"
                        }`}
                      >
                        {m.label}
                      </button>
                    ))}
                  </div>
                  <div className="flex items-center gap-2">
                    <button
                      onClick={() => setCompareMode((v) => !v)}
                      className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-[11px] font-medium border transition ${
                        compareMode
                          ? "bg-violet-500/25 text-violet-200 border-violet-400/45"
                          : "text-slate-400 border-white/10 hover:text-white"
                      }`}
                    >
                      <Columns2 className="h-3.5 w-3.5" />
                      Compare Live
                    </button>
                    {compareMode && (
                      <select
                        value={secondMode}
                        onChange={(e) => setSecondMode(e.target.value as RetrievalMode)}
                        className="rounded-lg bg-slate-900/90 border border-violet-400/30 px-2 py-1 text-[11px] font-mono text-violet-200"
                      >
                        {MODES.map((m) => (
                          <option key={m.value} value={m.value}>
                            vs {m.label}
                          </option>
                        ))}
                      </select>
                    )}
                  </div>
                </div>

                {/* Chat Scroll Feed */}
                <div className="flex-1 overflow-y-auto pr-1 space-y-4">
                  {turns.length === 0 && (
                    <div className="flex h-full flex-col items-center justify-center text-center px-4">
                      <div className="glass-panel max-w-xl rounded-3xl p-7 space-y-4">
                        <div className="mx-auto inline-flex items-center gap-2 rounded-full bg-cyan-500/15 px-3 py-1 text-[11px] font-mono text-cyan-200 border border-cyan-400/30">
                          <Sparkles className="h-3.5 w-3.5" />
                          HYBRID · RRF · RERANK · VERIFY · ABSTAIN
                        </div>
                        <h1 className="text-2xl font-bold tracking-tight text-white">
                          Ask the 3D Knowledge Observatory
                        </h1>
                        <p className="text-xs leading-relaxed text-slate-300">
                          Every answer streams with clickable numbered citations, runs a claim verification pass,
                          refuses when evidence is missing, and lights up the exact source nodes inside the 3D universe.
                        </p>
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 pt-2">
                          {SAMPLE_PROMPTS.map((sp) => (
                            <button
                              key={sp.label}
                              onClick={() => runQuery(sp.q)}
                              className="rounded-xl border border-white/10 bg-white/[0.04] px-3.5 py-2.5 text-left transition hover:border-cyan-400/40 hover:bg-cyan-500/10"
                            >
                              <div className="text-[11px] font-semibold text-cyan-200">{sp.label}</div>
                              <div className="mt-0.5 text-[10px] text-slate-400 line-clamp-1">{sp.q}</div>
                            </button>
                          ))}
                        </div>
                      </div>
                    </div>
                  )}

                  {turns.map((t) => (
                    <div key={t.id} className="space-y-2.5">
                      <div className="ml-auto max-w-2xl rounded-2xl bg-gradient-to-r from-cyan-500/20 to-violet-500/20 border border-cyan-400/25 px-4 py-2.5 text-sm text-white">
                        {t.question}
                      </div>

                      <div className={`grid gap-3 ${compareMode && compareTurn && t.id === latestTurn?.id ? "grid-cols-1 lg:grid-cols-2" : "grid-cols-1"}`}>
                        <AnswerCard
                          turn={t}
                          onSelectSource={(s) => {
                            setSelectedTrace(null);
                            setSelectedSource(s);
                          }}
                          onOpenTrace={(tr) => {
                            setSelectedSource(null);
                            setSelectedTrace(tr);
                          }}
                          onFeedback={(r) => handleFeedback(t.id, r)}
                        />
                        {compareMode && compareTurn && t.id === latestTurn?.id && (
                          <AnswerCard
                            turn={compareTurn}
                            onSelectSource={(s) => {
                              setSelectedTrace(null);
                              setSelectedSource(s);
                            }}
                            onOpenTrace={(tr) => {
                              setSelectedSource(null);
                              setSelectedTrace(tr);
                            }}
                          />
                        )}
                      </div>
                    </div>
                  ))}
                  <div ref={chatEndRef} />
                </div>

                {/* Question Composer */}
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    runQuery(question);
                  }}
                  className="glass-panel flex items-center gap-2 rounded-2xl px-4 py-2.5 focus-within:border-cyan-400/50 transition"
                >
                  <input
                    value={question}
                    onChange={(e) => setQuestion(e.target.value)}
                    placeholder="Ask anything about the indexed corpus (or test an unanswerable question)..."
                    className="flex-1 bg-transparent text-sm text-white placeholder:text-slate-500 focus:outline-none"
                    maxLength={600}
                  />
                  <button
                    type="submit"
                    disabled={isStreaming || !question.trim()}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-cyan-400 to-violet-500 px-4 py-2 text-xs font-semibold text-slate-950 transition hover:opacity-90 disabled:opacity-40"
                  >
                    <Send className="h-3.5 w-3.5" />
                    Ask
                  </button>
                </form>
              </div>

              {/* Right Contextual Drawer: Source Passage OR Retrieval Trace */}
              {(selectedSource || selectedTrace) && (
                <div className="hidden md:flex h-full shrink-0">
                  {selectedSource ? (
                    <SourcePanel source={selectedSource} onClose={() => setSelectedSource(null)} />
                  ) : (
                    <TraceDrawer trace={selectedTrace} onClose={() => setSelectedTrace(null)} />
                  )}
                </div>
              )}
            </div>
          )}

          {view === "atlas" && (
            <div className="pointer-events-none flex h-full items-start justify-between gap-4">
              {/* Document Filter Cluster Legend */}
              <div className="pointer-events-auto glass-panel w-72 rounded-2xl p-4 space-y-3">
                <div className="flex items-center gap-2 text-xs font-semibold text-white">
                  <Database className="h-4 w-4 text-cyan-300" />
                  3D Corpus Constellation
                </div>
                <p className="text-[11px] text-slate-400">
                  Drag to orbit, scroll to zoom, and click any glowing chunk sphere (or rotating cube for tables) to read its exact passage.
                </p>
                <div className="space-y-1.5 max-h-[55vh] overflow-y-auto pr-1">
                  <button
                    onClick={() => setFilterDocId(null)}
                    className={`w-full rounded-lg px-2.5 py-1.5 text-left text-[11px] transition ${
                      !filterDocId ? "bg-cyan-500/20 text-cyan-200 border border-cyan-400/35" : "text-slate-300 hover:bg-white/5"
                    }`}
                  >
                    All Documents ({graph?.documents.length ?? 0})
                  </button>
                  {graph?.documents.map((d) => (
                    <button
                      key={d.doc_id}
                      onClick={() => setFilterDocId((prev) => (prev === d.doc_id ? null : d.doc_id))}
                      className={`w-full rounded-lg px-2.5 py-1.5 text-left transition border ${
                        filterDocId === d.doc_id
                          ? "bg-white/10 border-cyan-400/40 text-white"
                          : "border-transparent text-slate-300 hover:bg-white/5"
                      }`}
                    >
                      <div className="text-[11px] font-medium truncate">{d.title}</div>
                      <div className="text-[10px] font-mono text-slate-400">
                        {d.version} · {d.chunk_count} chunks · {d.doc_format.toUpperCase()}
                      </div>
                    </button>
                  ))}
                </div>
              </div>

              {selectedSource && (
                <div className="pointer-events-auto h-full">
                  <SourcePanel source={selectedSource} onClose={() => setSelectedSource(null)} />
                </div>
              )}
            </div>
          )}

          {view === "eval" && (
            <Suspense
              fallback={
                <div className="flex h-full items-center justify-center text-cyan-200 text-sm">
                  Loading Eval Observatory...
                </div>
              }
            >
              <LazyEvalDashboard data={evalData} loading={evalLoading} />
            </Suspense>
          )}
        </main>
      </div>
    </div>
  );
}

const NavTab: React.FC<{ active: boolean; onClick: () => void; icon: React.ReactNode; label: string }> = ({
  active,
  onClick,
  icon,
  label,
}) => (
  <button
    onClick={onClick}
    className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-medium transition ${
      active
        ? "bg-cyan-500/20 text-cyan-200 border border-cyan-400/35"
        : "text-slate-400 hover:text-white border border-transparent"
    }`}
  >
    {icon}
    {label}
  </button>
);

const AnswerCard: React.FC<{
  turn: ChatTurn;
  onSelectSource: (s: SourcePassage) => void;
  onOpenTrace: (tr: TracePayload) => void;
  onFeedback?: (rating: "up" | "down") => void;
}> = ({ turn, onSelectSource, onOpenTrace, onFeedback }) => (
  <div
    className={`glass-panel rounded-2xl p-4 space-y-3 border ${
      turn.abstained ? "border-amber-400/35 glow-amber" : "border-white/10"
    }`}
  >
    <div className="flex flex-wrap items-center justify-between gap-2 text-[10px] font-mono">
      <div className="flex items-center gap-2">
        <span className="rounded-full bg-white/10 px-2 py-0.5 text-cyan-300 uppercase">{turn.mode}</span>
        {turn.abstained && (
          <span className="inline-flex items-center gap-1 rounded-full bg-amber-500/20 px-2 py-0.5 text-amber-200 border border-amber-400/35">
            <ShieldAlert className="h-3 w-3" />
            ABSTAINED {turn.errorCode ? `(${turn.errorCode})` : ""}
          </span>
        )}
        {turn.trace && !turn.abstained && (
          <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 text-emerald-300 border border-emerald-400/25">
            CIT PREC {(turn.trace.citation_precision * 100).toFixed(0)}%
          </span>
        )}
      </div>
      {turn.trace && (
        <span className="text-slate-400">
          {turn.trace.telemetry.total_latency_ms.toFixed(1)} ms · {turn.trace.telemetry.total_tokens} tok
        </span>
      )}
    </div>

    {turn.streaming && !turn.answer && (
      <div className="text-xs font-mono text-cyan-300 animate-pulse">{turn.statusMessage}</div>
    )}

    {turn.answer && (
      <CitedAnswer
        text={turn.answer}
        sources={turn.sources}
        verification={turn.trace?.verification}
        onSelectSource={onSelectSource}
      />
    )}

    <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-white/10">
      <div className="flex flex-wrap items-center gap-1.5">
        {turn.sources.slice(0, 4).map((s, idx) => (
          <button
            key={s.id}
            onClick={() => onSelectSource({ ...s, citation_index: idx + 1 })}
            className="rounded-md bg-white/[0.05] px-2 py-0.5 text-[10px] font-mono text-slate-300 border border-white/10 hover:border-emerald-400/40 hover:text-emerald-200 transition truncate max-w-[160px]"
          >
            [{idx + 1}] {s.version} · {s.title.split(" ").slice(0, 2).join(" ")}
          </button>
        ))}
      </div>
      <div className="flex items-center gap-1">
        {turn.trace && (
          <button
            onClick={() => onOpenTrace(turn.trace!)}
            className="inline-flex items-center gap-1 rounded-lg bg-cyan-500/15 px-2.5 py-1 text-[10px] font-mono text-cyan-200 border border-cyan-400/30 hover:bg-cyan-500/25 transition"
          >
            <Activity className="h-3 w-3" />
            Trace
          </button>
        )}
        {onFeedback && !turn.streaming && (
          <>
            <button
              onClick={() => onFeedback("up")}
              className={`rounded-lg p-1.5 transition ${
                turn.feedback === "up" ? "bg-emerald-500/25 text-emerald-300" : "text-slate-400 hover:text-white"
              }`}
              title="Helpful answer"
            >
              <ThumbsUp className="h-3 w-3" />
            </button>
            <button
              onClick={() => onFeedback("down")}
              className={`rounded-lg p-1.5 transition ${
                turn.feedback === "down" ? "bg-rose-500/25 text-rose-300" : "text-slate-400 hover:text-white"
              }`}
              title="Needs improvement"
            >
              <ThumbsDown className="h-3 w-3" />
            </button>
          </>
        )}
      </div>
    </div>
  </div>
);

export default App;
