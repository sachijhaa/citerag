export type RetrievalMode = "dense" | "bm25" | "hybrid" | "hybrid_rerank" | "agent";

export interface SourcePassage {
  id: string;
  doc_id: string;
  title: string;
  heading_path: string;
  text: string;
  page: number;
  source_url: string;
  version: string;
  date: string;
  doc_format: string;
  chunk_type: "prose" | "table";
  score: number;
  source: string;
  dense_score: number | null;
  bm25_score: number | null;
  rrf_score: number | null;
  rerank_score: number | null;
  dense_rank: number | null;
  bm25_rank: number | null;
  citation_index?: number;
  prev_chunk_id?: string | null;
  next_chunk_id?: string | null;
}

export interface VerificationItem {
  sentence: string;
  citation: number;
  chunk_id?: string;
  supported: boolean;
  overlap_score: number;
  reason: string;
}

export interface StageTiming {
  stage: string;
  duration_ms: number;
  detail: string;
}

export interface TracePayload {
  answer_id: string;
  mode: RetrievalMode;
  route?: string;
  route_reason?: string;
  rewritten_queries: string[];
  is_multi_part: boolean;
  attempts: number;
  grade_decision?: string;
  grade_reason?: string;
  top_evidence_score: number;
  retrieval: {
    mode?: string;
    queries?: string[];
    fused_count?: number;
    dense_candidates?: Array<{ id: string; score: number; rank: number; title: string }>;
    bm25_candidates?: Array<{ id: string; score: number; rank: number; title: string }>;
    before_rerank?: Array<{ id: string; title: string; rrf_score: number; dense_rank: number | null; bm25_rank: number | null }>;
    after_rerank?: Array<{ id: string; title: string; rerank_score: number; rrf_score: number; dense_rank: number | null; bm25_rank: number | null }>;
  };
  steps: Array<Record<string, unknown>>;
  verification: VerificationItem[];
  citation_precision: number;
  abstained: boolean;
  error_code: string | null;
  telemetry: {
    total_latency_ms: number;
    input_tokens: number;
    output_tokens: number;
    total_tokens: number;
    model_calls: number;
    cache_hits: number;
    provider: string;
    estimated_cost_usd: number;
    stages: StageTiming[];
  };
}

export interface ChatTurn {
  id: string;
  question: string;
  mode: RetrievalMode;
  answer: string;
  sources: SourcePassage[];
  trace: TracePayload | null;
  statusMessage: string;
  streaming: boolean;
  abstained: boolean;
  errorCode: string | null;
  feedback?: "up" | "down";
}

export interface GraphNode {
  id: string;
  label: string;
  heading_path?: string;
  type: "document" | "chunk";
  chunk_type?: "prose" | "table";
  doc_id: string;
  version: string;
  format?: string;
  color: string;
  position: [number, number, number];
  size: number;
  chunk_count?: number;
  preview?: string;
}

export interface GraphEdge {
  source: string;
  target: string;
  type: "contains" | "sequence" | "version";
}

export interface DocumentMeta {
  doc_id: string;
  title: string;
  filename: string;
  doc_format: string;
  version: string;
  date: string;
  source_url: string;
  chunk_count: number;
  table_count: number;
  headings: string[];
}

export interface KnowledgeGraphData {
  nodes: GraphNode[];
  edges: GraphEdge[];
  documents: DocumentMeta[];
}

export interface EvalAblationRow {
  mode: RetrievalMode;
  recall_at_5: number;
  recall_at_10: number;
  mrr: number;
  single_recall_at_5: number;
  single_mrr: number;
  multi_recall_at_5: number;
  multi_mrr: number;
  faithfulness: number;
  answer_relevance: number;
  citation_precision: number;
  abstention_accuracy: number;
  wrong_refusal_rate: number;
  unanswerable_count: number;
  answerable_count: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  avg_tokens: number;
  cost_per_1k_usd: number;
  failures: {
    chunking: number;
    vocabulary_mismatch: number;
    multi_hop: number;
    generation: number;
  };
}

export interface EvalLatestResponse {
  available: boolean;
  timestamp?: string;
  split?: string;
  question_count?: number;
  single_count?: number;
  multi_count?: number;
  unanswerable_count?: number;
  embedder_backend?: string;
  vector_backend?: string;
  reranker_backend?: string;
  llm_provider?: string;
  judge_note?: string;
  ablations: EvalAblationRow[];
}

export interface HealthInfo {
  status: string;
  version: string;
  index_loaded: boolean;
  chunk_count: number;
  document_count: number;
  vector_backend: string;
  embedder_backend: string;
  reranker_backend: string;
  llm_provider: string;
}
