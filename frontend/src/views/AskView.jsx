import React, { useState } from "react";
import { api } from "../api.js";

const SUGGESTIONS = [
  { group: "Skills", items: ["Which candidates have experience with SQL?", "Who has worked with Adobe Photoshop and Illustrator?"] },
  { group: "Experience", items: ["Who can take care of processing employees' pay checks?", "Who has led onboarding programs for new employees?"] },
  { group: "Languages", items: ["Which candidates speak Spanish?", "Who is bilingual in English and French?"] },
  { group: "Grounding check", note: "The CVs contain no pilots, so the expected answer is that nothing was found.",
    items: ["Which candidates are certified commercial airline pilots?"] },
];
const CITE = /\[\s*(\d{5,20})\s*,\s*([^\]]+?)\s*\]/g;
const key = (id, section) => `${id}::${section.trim().toLowerCase()}`;

/** Number citations by first appearance; retrieved-but-uncited evidence goes to a second list. */
function buildReferences(answer, citations) {
  const refs = new Map();
  for (const m of answer.matchAll(CITE)) {
    const k = key(m[1], m[2]);
    if (!refs.has(k)) refs.set(k, { n: refs.size + 1, id: m[1], section: m[2].trim() });
  }
  const seen = new Set();
  const uncited = [];
  for (const c of citations || []) {
    const k = key(c.candidate_id, c.section);
    if (!refs.has(k) && !seen.has(k)) { seen.add(k); uncited.push({ id: c.candidate_id, section: c.section }); }
  }
  return { refs, uncited };
}

function InlineText({ text, refs, onOpenProfile }) {
  const parts = [];
  let last = 0, i = 0;
  for (const m of text.matchAll(CITE)) {
    if (m.index > last) parts.push(text.slice(last, m.index));
    const ref = refs.get(key(m[1], m[2]));
    parts.push(
      <sup key={i++}>
        <button className="cite" onClick={() => onOpenProfile(ref.id)}
                title={`Candidate ${ref.id}, ${ref.section} section`}>[{ref.n}]</button>
      </sup>
    );
    last = m.index + m[0].length;
  }
  if (last < text.length) parts.push(text.slice(last));
  return parts;
}

/** Plain paragraphs and "- " bullet lists; markdown emphasis markers are dropped. */
function AnswerBody({ text, refs, onOpenProfile }) {
  const blocks = [];
  let list = null;
  text.replace(/\*\*|__/g, "").split(/\n+/).map((l) => l.trim()).filter(Boolean).forEach((line, i) => {
    const bullet = line.match(/^(?:[-*•]|\d+[.)])\s+(.*)$/);
    if (bullet) {
      if (!list) { list = []; blocks.push(<ul key={`l${i}`}>{list}</ul>); }
      list.push(<li key={i}><InlineText text={bullet[1]} refs={refs} onOpenProfile={onOpenProfile} /></li>);
    } else {
      list = null;
      blocks.push(<p key={i}><InlineText text={line} refs={refs} onOpenProfile={onOpenProfile} /></p>);
    }
  });
  return <div className="answer-body">{blocks}</div>;
}

function Answer({ entry, onOpenProfile }) {
  if (entry.error) {
    return (
      <article className="answer">
        <h3 className="answer-question">{entry.q}</h3>
        <div className="notice error">The answer could not be generated: {entry.error}</div>
      </article>
    );
  }
  const { refs, uncited } = buildReferences(entry.a, entry.citations);
  return (
    <article className="answer">
      <h3 className="answer-question">{entry.q}</h3>
      <AnswerBody text={entry.a} refs={refs} onOpenProfile={onOpenProfile} />
      {refs.size > 0 && (
        <section className="references">
          <h4>References</h4>
          <ol>
            {[...refs.values()].map((r) => (
              <li key={r.n}>
                <button className="ref-link" onClick={() => onOpenProfile(r.id)}>
                  Candidate {r.id}</button>, <em>{r.section}</em> section.
              </li>
            ))}
          </ol>
        </section>
      )}
      {uncited.length > 0 && (
        <details className="retrieved">
          <summary>{uncited.length} more passage{uncited.length > 1 ? "s" : ""} retrieved but not cited</summary>
          <ul>
            {uncited.map((r) => (
              <li key={key(r.id, r.section)}>
                <button className="ref-link" onClick={() => onOpenProfile(r.id)}>Candidate {r.id}</button>,{" "}
                <em>{r.section}</em> section
              </li>
            ))}
          </ul>
        </details>
      )}
    </article>
  );
}

export default function AskView({ onOpenProfile }) {
  const [question, setQuestion] = useState("");
  const [history, setHistory] = useState([]);
  const [pending, setPending] = useState("");

  const ask = async (q) => {
    const text = (q ?? question).trim();
    if (!text || pending) return;
    setPending(text); setQuestion("");
    try {
      const res = await api.ask(text);
      setHistory((h) => [{ q: text, a: res.answer, citations: res.citations }, ...h]);
    } catch (e) {
      setHistory((h) => [{ q: text, error: e.message }, ...h]);
    } finally {
      setPending("");
    }
  };

  return (
    <section className="view">
      <header className="view-head">
        <h2>Ask a question</h2>
        <p className="lead">
          The answer is written only from retrieved CV passages. Each claim carries a numbered reference;
          select it to open the candidate's profile. If the CVs do not support an answer, it says so.
        </p>
      </header>

      <form className="ask-form" onSubmit={(e) => { e.preventDefault(); ask(); }}>
        <label htmlFor="question" className="visually-hidden">Question</label>
        <textarea id="question" className="input ask-input" rows={2} value={question} maxLength={2000}
                  onChange={(e) => setQuestion(e.target.value)}
                  onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(); } }}
                  placeholder="Who has led onboarding programs for new employees?" />
        <button className="btn primary" disabled={!!pending || !question.trim()}>
          {pending ? "Answering…" : "Ask"}
        </button>
      </form>

      {pending && (
        <article className="answer pending" aria-live="polite" aria-busy="true">
          <div className="progress" aria-hidden="true" />
          <h3 className="answer-question">{pending}</h3>
          <p className="muted">Retrieving the most relevant CV passages, then writing an answer that cites them…</p>
          <div className="skeleton" aria-hidden="true"><span /><span /><span /></div>
        </article>
      )}
      {history.map((h, i) => <Answer key={history.length - i} entry={h} onOpenProfile={onOpenProfile} />)}

      {history.length === 0 && !pending && (
        <section className="suggestions" aria-label="Suggested questions">
          <h3>Suggested questions</h3>
          <div className="suggestion-grid">
            {SUGGESTIONS.map((g) => (
              <div key={g.group} className="suggestion-group">
                <h4>{g.group}</h4>
                <ul>
                  {g.items.map((q) => (
                    <li key={q}><button className="suggestion" onClick={() => ask(q)}>{q}</button></li>
                  ))}
                </ul>
                {g.note && <p className="suggestion-note">{g.note}</p>}
              </div>
            ))}
          </div>
        </section>
      )}
    </section>
  );
}
