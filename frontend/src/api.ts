import type {
  EvalLatestResponse,
  HealthInfo,
  KnowledgeGraphData,
  RetrievalMode,
  SourcePassage,
  TracePayload,
} from "./types";

export async function fetchHealth(): Promise<HealthInfo> {
  const res = await fetch("/health");
  if (!res.ok) throw new Error("Backend unavailable");
  return res.json();
}

export async function fetchGraph(): Promise<KnowledgeGraphData> {
  const res = await fetch("/api/graph");
  if (!res.ok) throw new Error("Failed to load 3D knowledge graph");
  return res.json();
}

export async function fetchChunk(chunkId: string): Promise<SourcePassage & { prev_chunk?: string; next_chunk?: string }> {
  const res = await fetch(`/api/chunks/${encodeURIComponent(chunkId)}`);
  if (!res.ok) throw new Error("Chunk not found");
  return res.json();
}

export async function fetchEvalLatest(): Promise<EvalLatestResponse> {
  const res = await fetch("/api/eval/latest");
  if (!res.ok) throw new Error("Failed to load evaluation results");
  return res.json();
}

export async function submitFeedback(answerId: string, rating: "up" | "down", comment = ""): Promise<void> {
  await fetch("/api/feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ answer_id: answerId, rating, comment }),
  });
}

export interface StreamHandlers {
  onStatus?: (stage: string, message: string) => void;
  onSources?: (payload: { answer_id: string; sources: SourcePassage[]; abstained: boolean; error_code: string | null }) => void;
  onToken?: (text: string) => void;
  onTrace?: (trace: TracePayload) => void;
  onDone?: (payload: { answer_id: string; abstained: boolean; error_code: string | null; citation_precision: number; total_latency_ms: number }) => void;
  onError?: (err: string) => void;
}

/**
 * Consume POST /api/ask SSE stream using fetch + ReadableStream
 * (standard EventSource cannot send POST JSON bodies).
 */
export async function streamAsk(
  question: string,
  mode: RetrievalMode,
  handlers: StreamHandlers,
  options?: { docIds?: string[]; version?: string; signal?: AbortSignal }
): Promise<void> {
  const res = await fetch("/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question,
      mode,
      doc_ids: options?.docIds?.length ? options.docIds : undefined,
      version: options?.version || undefined,
    }),
    signal: options?.signal,
  });

  if (!res.ok) {
    const errText = await res.text();
    handlers.onError?.(errText || `HTTP ${res.status}`);
    return;
  }

  const reader = res.body?.getReader();
  if (!reader) {
    handlers.onError?.("Streaming body unavailable");
    return;
  }

  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const blocks = buffer.split("\n\n");
    buffer = blocks.pop() ?? "";

    for (const block of blocks) {
      if (!block.trim()) continue;
      let eventName = "message";
      let dataRaw = "";

      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataRaw += line.slice(5).trim();
        }
      }

      if (!dataRaw) continue;
      try {
        const parsed = JSON.parse(dataRaw);
        switch (eventName) {
          case "status":
            handlers.onStatus?.(parsed.stage, parsed.message);
            break;
          case "sources":
            handlers.onSources?.(parsed);
            break;
          case "token":
            handlers.onToken?.(parsed.text);
            break;
          case "trace":
            handlers.onTrace?.(parsed);
            break;
          case "done":
            handlers.onDone?.(parsed);
            break;
          case "error":
            handlers.onError?.(parsed.message || "Stream error");
            break;
        }
      } catch {
        // Ignore malformed SSE fragment
      }
    }
  }
}
