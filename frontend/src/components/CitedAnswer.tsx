import React from "react";
import type { SourcePassage, VerificationItem } from "../types";

interface CitedAnswerProps {
  text: string;
  sources: SourcePassage[];
  verification?: VerificationItem[];
  onSelectSource: (source: SourcePassage) => void;
}

export const CitedAnswer: React.FC<CitedAnswerProps> = ({
  text,
  sources,
  verification = [],
  onSelectSource,
}) => {
  const flaggedSet = new Set(verification.filter((v) => !v.supported).map((v) => v.citation));
  const parts = text.split(/(\[\d+\])/g);

  return (
    <div className="text-sm leading-relaxed text-slate-100 whitespace-pre-wrap">
      {parts.map((part, idx) => {
        const match = part.match(/^\[(\d+)\]$/);
        if (!match) {
          return <React.Fragment key={idx}>{part}</React.Fragment>;
        }
        const citeNum = Number(match[1]);
        const source = sources[citeNum - 1];
        const isFlagged = flaggedSet.has(citeNum);

        return (
          <button
            key={idx}
            type="button"
            onClick={() => source && onSelectSource({ ...source, citation_index: citeNum })}
            className={`mx-0.5 inline-flex items-center rounded-md px-1.5 py-0.5 font-mono text-[11px] font-semibold transition ${
              isFlagged
                ? "bg-rose-500/20 text-rose-200 border border-rose-400/40 hover:bg-rose-500/35"
                : "bg-emerald-500/20 text-emerald-200 border border-emerald-400/40 hover:bg-emerald-500/35 hover:scale-105"
            }`}
            title={
              source
                ? `${source.title} (${source.version}) — ${isFlagged ? "Flagged claim" : "Click to inspect source"}`
                : `Citation ${citeNum}`
            }
          >
            [{citeNum}]
          </button>
        );
      })}
    </div>
  );
};
