import React, { useState } from "react";
import { prettyCategory } from "../api.js";
import Highlight, { queryTerms } from "./Highlight.jsx";

function Passage({ e, terms }) {
  const [full, setFull] = useState(false);
  const long = e.text.length > 320;
  return (
    <blockquote className="passage">
      <p className={long && !full ? "clamped" : undefined}><Highlight text={e.text} terms={terms} /></p>
      <cite>
        {e.section} section
        {long && (
          <button className="toggle" onClick={() => setFull(!full)}>{full ? "Show less" : "Show full passage"}</button>
        )}
      </cite>
    </blockquote>
  );
}

function Row({ r, top, terms, onOpenProfile }) {
  const [open, setOpen] = useState(r.rank === 1);
  const rel = top > 0 ? Math.max(0.04, r.score / top) : 0;
  return (
    <>
      <tr className={open ? "is-open" : undefined}>
        <td className="num rank">{r.rank}</td>
        <td>
          <button className="ref-link" onClick={() => onOpenProfile(r.candidate_id)}>Candidate {r.candidate_id}</button>
        </td>
        <td>{prettyCategory(r.category) || <span className="muted">—</span>}</td>
        <td className="score-cell" title={`Fusion score ${r.score.toFixed(4)}, ${Math.round(rel * 100)}% of the top result`}>
          <span className="score-bar" aria-hidden="true"><span style={{ width: `${rel * 100}%` }} /></span>
          <span className="score-num">{r.score.toFixed(4)}</span>
        </td>
        <td className="num">
          <button className="toggle" aria-expanded={open} onClick={() => setOpen(!open)}>
            {open ? "Hide passages" : `Show ${r.evidence.length} passage${r.evidence.length > 1 ? "s" : ""}`}
          </button>
        </td>
      </tr>
      {open && (
        <tr className="evidence-row">
          <td />
          <td colSpan={4}>{r.evidence.map((e, i) => <Passage key={i} e={e} terms={terms} />)}</td>
        </tr>
      )}
    </>
  );
}

/** Ranked candidates as a numbered table with expandable, highlighted evidence passages. */
export default function ResultsTable({ results, caption, query, onOpenProfile }) {
  if (!results) return null;
  if (results.length === 0) {
    return <p className="empty">No candidate matches. Remove a filter or describe the need in other words.</p>;
  }
  const terms = queryTerms(query);
  const top = results[0]?.score || 0;
  return (
    <div className="table-scroll">
      <table className="table results">
        <caption>{caption} Matching words are highlighted in the passages.</caption>
        <thead>
          <tr><th className="num">Rank</th><th>Candidate</th><th>Category</th><th>Relevance</th><th /></tr>
        </thead>
        <tbody>
          {results.map((r) => <Row key={r.candidate_id} r={r} top={top} terms={terms} onOpenProfile={onOpenProfile} />)}
        </tbody>
      </table>
    </div>
  );
}
