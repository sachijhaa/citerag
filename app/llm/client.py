"""Swappable LLMClient wrapper with disk caching, retries, and free-tier support.

Supports:
- Gemini API (free tier) via GEMINI_API_KEY
- Groq API (free tier) via GROQ_API_KEY
- Ollama local server via OLLAMA_BASE_URL
- Built-in deterministic Grounded Extractive Engine (zero cost, zero latency, works offline)
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.retrieval.embedder import tokenize_text
from app.retrieval.types import ScoredChunk

logger = get_logger(__name__)

_STOPWORDS = {
    "the", "is", "are", "was", "were", "a", "an", "and", "or", "of", "to", "in", "for",
    "on", "with", "at", "by", "from", "as", "what", "how", "why", "when", "where", "which",
    "does", "do", "did", "can", "could", "should", "would", "be", "been", "it", "that", "this",
    "than", "then", "not", "no", "into", "about", "its", "their", "they", "them", "between",
    "compare", "difference", "tell", "me", "explain", "list", "give", "who",
}


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cached: bool = False
    citations: list[int] | None = None
    enough_evidence: bool = True


def _est_tokens(text: str) -> int:
    return max(1, int(round(len(text.split()) * 1.3))) if text.strip() else 0


class LLMClient:
    """Provider-agnostic LLM client with prompt-hash disk caching and backoff retries."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.cache_dir: Path = self.settings.llm_cache_dir
        self.cache_enabled = self.settings.llm_cache_enabled
        self.active_provider = self._resolve_provider()

    def _resolve_provider(self) -> str:
        pref = self.settings.llm_provider
        if pref != "auto":
            return pref
        if self.settings.gemini_api_key:
            return "gemini"
        if self.settings.groq_api_key:
            return "groq"
        return "extractive"

    def _cache_path(self, prompt: str, system: str, provider: str) -> Path:
        digest = hashlib.sha256(f"{provider}|{system}|{prompt}".encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / f"{digest}.json"

    def _read_cache(self, path: Path) -> dict[str, Any] | None:
        if not self.cache_enabled or not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _write_cache(self, path: Path, payload: dict[str, Any]) -> None:
        if not self.cache_enabled:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload), encoding="utf-8")
        except Exception:
            pass

    def generate_text(
        self,
        prompt: str,
        system: str = "",
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> LLMResponse:
        provider = self.active_provider
        cpath = self._cache_path(prompt, system, provider)
        cached = self._read_cache(cpath)
        if cached:
            return LLMResponse(
                text=cached["text"],
                provider=cached["provider"],
                model=cached["model"],
                input_tokens=cached["input_tokens"],
                output_tokens=cached["output_tokens"],
                cached=True,
            )

        if provider == "gemini" and self.settings.gemini_api_key:
            resp = self._call_with_retry(lambda: self._call_gemini(prompt, system, temperature, max_tokens))
            if resp:
                self._write_cache(cpath, resp.__dict__)
                return resp
        elif provider == "groq" and self.settings.groq_api_key:
            resp = self._call_with_retry(lambda: self._call_groq(prompt, system, temperature, max_tokens))
            if resp:
                self._write_cache(cpath, resp.__dict__)
                return resp
        elif provider == "ollama":
            resp = self._call_with_retry(lambda: self._call_ollama(prompt, system, temperature))
            if resp:
                self._write_cache(cpath, resp.__dict__)
                return resp

        return LLMResponse(
            text="",
            provider="extractive",
            model="grounded-extractive-v1",
            input_tokens=_est_tokens(prompt),
            output_tokens=0,
            cached=False,
        )

    def _call_with_retry(self, fn, max_attempts: int = 2) -> LLMResponse | None:
        delay = 0.6
        for attempt in range(max_attempts):
            try:
                return fn()
            except Exception as exc:
                logger.warning("LLM call attempt %d failed: %s", attempt + 1, exc)
                if attempt < max_attempts - 1:
                    time.sleep(delay)
                    delay *= 2.0
        return None

    def _call_gemini(
        self, prompt: str, system: str, temperature: float, max_tokens: int
    ) -> LLMResponse:
        model = self.settings.llm_model
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={self.settings.gemini_api_key}"
        )
        body: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        with httpx.Client(timeout=20.0) as client:
            r = client.post(url, json=body)
            r.raise_for_status()
            data = r.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        usage = data.get("usageMetadata", {})
        return LLMResponse(
            text=text.strip(),
            provider="gemini",
            model=model,
            input_tokens=int(usage.get("promptTokenCount", _est_tokens(prompt))),
            output_tokens=int(usage.get("candidatesTokenCount", _est_tokens(text))),
        )

    def _call_groq(
        self, prompt: str, system: str, temperature: float, max_tokens: int
    ) -> LLMResponse:
        model = self.settings.llm_judge_model if "llama" in self.settings.llm_judge_model else "llama-3.3-70b-versatile"
        url = "https://api.groq.com/openai/v1/chat/completions"
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        body = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        headers = {"Authorization": f"Bearer {self.settings.groq_api_key}"}
        with httpx.Client(timeout=20.0) as client:
            r = client.post(url, json=body, headers=headers)
            r.raise_for_status()
            data = r.json()
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return LLMResponse(
            text=text.strip(),
            provider="groq",
            model=model,
            input_tokens=int(usage.get("prompt_tokens", _est_tokens(prompt))),
            output_tokens=int(usage.get("completion_tokens", _est_tokens(text))),
        )

    def _call_ollama(self, prompt: str, system: str, temperature: float) -> LLMResponse:
        url = f"{self.settings.ollama_base_url.rstrip('/')}/api/generate"
        body = {
            "model": self.settings.ollama_model,
            "prompt": f"{system}\n\n{prompt}".strip(),
            "stream": False,
            "options": {"temperature": temperature},
        }
        with httpx.Client(timeout=30.0) as client:
            r = client.post(url, json=body)
            r.raise_for_status()
            data = r.json()
        text = str(data.get("response", "")).strip()
        return LLMResponse(
            text=text,
            provider="ollama",
            model=self.settings.ollama_model,
            input_tokens=int(data.get("prompt_eval_count", _est_tokens(prompt))),
            output_tokens=int(data.get("eval_count", _est_tokens(text))),
        )

    def generate_cited_answer(
        self,
        question: str,
        passages: list[ScoredChunk],
        system_prompt: str,
    ) -> LLMResponse:
        """Generate a grounded answer citing passages as [1], [2], ..."""
        if not passages:
            return LLMResponse(
                text="I do not have sufficient evidence in the indexed documents to answer this question.",
                provider=self.active_provider,
                model="abstention-guard",
                input_tokens=0,
                output_tokens=16,
                citations=[],
                enough_evidence=False,
            )

        context_lines = []
        for idx, sc in enumerate(passages, start=1):
            snippet = sc.chunk.text[:900]
            context_lines.append(
                f"[{idx}] {sc.chunk.title} ({sc.chunk.version}) — {sc.chunk.heading_path}\n{snippet}"
            )
        context_block = "\n\n".join(context_lines)
        user_prompt = (
            f"Question: {question}\n\n"
            f"Passages:\n{context_block}\n\n"
            "Instructions: Answer strictly using ONLY the numbered passages above. "
            "Cite every factual sentence with bracketed numbers like [1] or [2]. "
            "If the passages do not contain the answer, respond with: INSUFFICIENT_EVIDENCE."
        )

        if self.active_provider != "extractive":
            resp = self.generate_text(user_prompt, system=system_prompt, temperature=0.0, max_tokens=500)
            if resp.text:
                if "INSUFFICIENT_EVIDENCE" in resp.text.upper():
                    return LLMResponse(
                        text="I do not have enough supporting evidence in the document corpus to answer this reliably.",
                        provider=resp.provider,
                        model=resp.model,
                        input_tokens=resp.input_tokens,
                        output_tokens=resp.output_tokens,
                        cached=resp.cached,
                        citations=[],
                        enough_evidence=False,
                    )
                cites = sorted({int(m) for m in re.findall(r"\[(\d+)\]", resp.text) if 1 <= int(m) <= len(passages)})
                resp.citations = cites
                resp.enough_evidence = True
                return resp

        # Built-in deterministic Grounded Extractive Engine
        return self._extractive_cited_answer(question, passages, user_prompt)

    def _extractive_cited_answer(
        self,
        question: str,
        passages: list[ScoredChunk],
        prompt_for_tokens: str,
    ) -> LLMResponse:
        q_tokens = {t for t in tokenize_text(question) if t not in _STOPWORDS and len(t) > 1}
        candidates: list[tuple[float, int, str]] = []

        for idx, sc in enumerate(passages[:5], start=1):
            text = sc.chunk.text
            if sc.chunk.chunk_type == "table":
                lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("|---")]
                header = lines[0] if lines else ""
                best_rows: list[tuple[float, str]] = []
                for row in lines[1:]:
                    if set(row.replace("|", "").replace("-", "").replace(" ", "")) == set():
                        continue
                    rt = set(tokenize_text(row))
                    ov = len(q_tokens & rt) / max(1, len(q_tokens))
                    if ov > 0:
                        best_rows.append((ov, row))
                best_rows.sort(key=lambda x: -x[0])
                if best_rows:
                    row_summary = "; ".join(
                        " — ".join(c.strip() for c in r.strip("|").split("|") if c.strip())
                        for _, r in best_rows[:3]
                    )
                    candidates.append((best_rows[0][0] + 0.15, idx, f"From {sc.chunk.title} ({sc.chunk.version}) [{header.strip('|').strip()}]: {row_summary}."))
            else:
                # Split into clean sentences / bullet points
                units = re.split(r"(?<=[.!?])\s+|\n-\s+|\n\d+\.\s+", text)
                for unit in units:
                    sent = " ".join(unit.split()).strip()
                    if len(sent) < 28 or sent.startswith("|"):
                        continue
                    st = set(tokenize_text(sent))
                    overlap = len(q_tokens & st) / max(1, len(q_tokens))
                    if overlap >= 0.18:
                        bonus = 0.08 if re.search(r"\d+|CRAG-|HNSW-|BM25-|RERANK-|v\d\.\d", sent) else 0.0
                        candidates.append((overlap + bonus, idx, sent.rstrip(".") + "."))

        candidates.sort(key=lambda x: -x[0])
        selected: list[tuple[int, str]] = []
        seen_text: set[str] = set()
        used_docs: set[str] = set()

        # Encourage diversity across sources (crucial for multi-doc comparison!)
        for _score, idx, sent in candidates:
            norm = sent.lower()[:80]
            if norm in seen_text:
                continue
            doc_id = passages[idx - 1].chunk.doc_id
            if len(selected) < 2 or doc_id not in used_docs or len(selected) < 4:
                selected.append((idx, sent))
                seen_text.add(norm)
                used_docs.add(doc_id)
            if len(selected) >= 4:
                break

        if not selected:
            # Take concise lead sentence from top passage
            top_p = passages[0]
            lead = " ".join(top_p.chunk.text.split()[:42]).rstrip(".,;:") + "."
            selected = [(1, lead)]

        answer_lines = [f"{sent} [{idx}]" for idx, sent in selected]
        answer_text = " ".join(answer_lines)
        cited_nums = sorted({idx for idx, _ in selected})

        return LLMResponse(
            text=answer_text,
            provider="extractive",
            model="grounded-extractive-v1",
            input_tokens=_est_tokens(prompt_for_tokens),
            output_tokens=_est_tokens(answer_text),
            cached=False,
            citations=cited_nums,
            enough_evidence=True,
        )
