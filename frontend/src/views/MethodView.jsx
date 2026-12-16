import React, { useEffect, useState } from "react";
import { api } from "../api.js";

const STAGES = [
  { name: "Parse", text: "Text from PDF and DOCX (PyMuPDF, python-docx)." },
  { name: "Anonymize", text: "Names, e-mails, phones, URLs and addresses removed." },
  { name: "Section", text: "Summary, experience, education, skills… chunks of up to 400 tokens." },
  { name: "Extract metadata", text: "One LLM call per CV: years, skills, degree, languages, titles." },
  { name: "Index", text: "Qdrant: a dense E5 vector and a sparse BM25 vector per chunk." },
  { name: "Retrieve", text: "Dense and BM25 results fused with Reciprocal Rank Fusion (k = 60)." },
  { name: "Answer", text: "An LLM answers from the retrieved passages only, citing each one." },
];

const MODE_LABEL = {
  vector: "Dense (E5)",
  bm25: "Sparse (BM25)",
  hybrid: "Hybrid (RRF)",
  hybrid_rerank: "Hybrid + cross-encoder rerank",
};
const METRICS = [["recall@5", "Recall@5"], ["recall@10", "Recall@10"], ["mrr", "MRR"]];
const TYPE_LABEL = {
  education: "Education",
  experience_filter: "Experience filter",
  job_description_match: "Job description",
  language: "Language",
  paraphrased: "Paraphrased",
  single_candidate_detail: "Single-candidate detail",
  skill_lookup: "Skill lookup",
};
const f3 = (x) => (x == null ? "—" : x.toFixed(3));

/** Figure 2: one small panel per metric, one horizontal bar per retrieval method. */
function RetrievalChart({ rows }) {
  const modes = Object.keys(MODE_LABEL).filter((m) => rows[m]);
  const [tip, setTip] = useState(null);
  return (
    <figure className="chart">
      <div className="chart-panels">
        {METRICS.map(([k, label]) => {
          const best = Math.max(...modes.map((m) => rows[m][k]));
          return (
            <div key={k} className="chart-panel">
              <h4>{label}</h4>
              {modes.map((m) => (
                <div key={m} className={`bar-row${m === "hybrid" ? " is-key" : ""}`}
                     onMouseEnter={() => setTip(`${MODE_LABEL[m]}: ${label} ${f3(rows[m][k])}`)}
                     onMouseLeave={() => setTip(null)}>
                  <span className="bar-label">{MODE_LABEL[m]}</span>
                  <span className="bar-track">
                    <span className="bar" style={{ width: `${rows[m][k] * 80}%` }} />
                    <span className={`bar-value${rows[m][k] === best ? " best" : ""}`}>{f3(rows[m][k])}</span>
                  </span>
                </div>
              ))}
            </div>
          );
        })}
      </div>
      <p className="chart-tip" aria-live="polite">{tip || "\u00a0"}</p>
      <figcaption><span className="label">Figure 2.</span> Retrieval quality by method; bar length is proportional to the score (0 to 1)
        (Table 1 gives the exact values). Hybrid retrieval, highlighted, leads on all three measures.</figcaption>
    </figure>
  );
}

function RetrievalTable({ rows }) {
  const modes = Object.keys(MODE_LABEL).filter((m) => rows[m]);
  const best = Object.fromEntries(METRICS.map(([k]) => [k, Math.max(...modes.map((m) => rows[m][k]))]));
  return (
    <table className="table data">
      <caption><span className="label">Table 1.</span> Candidate-level retrieval on the verified questions.
        Best value per column in bold.</caption>
      <thead><tr><th>Retrieval</th>{METRICS.map(([, l]) => <th key={l} className="num">{l}</th>)}</tr></thead>
      <tbody>
        {modes.map((m) => (
          <tr key={m}>
            <td>{MODE_LABEL[m]}</td>
            {METRICS.map(([k]) => (
              <td key={k} className="num">{rows[m][k] === best[k] ? <strong>{f3(rows[m][k])}</strong> : f3(rows[m][k])}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function FinetuneTable({ base, ft }) {
  return (
    <table className="table data">
      <caption><span className="label">Table 2.</span> Base embedding model against the model fine-tuned on
        2,217 other CVs. Negative Δ means the fine-tuned model is worse.</caption>
      <thead>
        <tr><th>Retrieval</th><th>Metric</th><th className="num">Base</th><th className="num">Fine-tuned</th><th className="num">Δ</th></tr>
      </thead>
      <tbody>
        {["vector", "hybrid"].flatMap((m) => METRICS.map(([k, l], i) => {
          const d = ft[m][k] - base[m][k];
          return (
            <tr key={m + k} className={i === 0 ? "group-start" : undefined}>
              <td>{i === 0 ? MODE_LABEL[m] : ""}</td><td>{l}</td>
              <td className="num">{f3(base[m][k])}</td><td className="num">{f3(ft[m][k])}</td>
              <td className={`num ${d < 0 ? "neg" : "pos"}`}>{(d >= 0 ? "+" : "−") + Math.abs(d).toFixed(3)}</td>
            </tr>
          );
        }))}
      </tbody>
    </table>
  );
}

function TypeTable({ byType }) {
  const modes = ["vector", "bm25", "hybrid"].filter((m) => byType[m]);
  const types = Object.keys(byType.hybrid || {});
  return (
    <table className="table data">
      <caption><span className="label">Table 3.</span> MRR by question type. The best retriever changes with
        the kind of question, which is why the two are fused.</caption>
      <thead><tr><th>Question type</th>{modes.map((m) => <th key={m} className="num">{MODE_LABEL[m]}</th>)}</tr></thead>
      <tbody>
        {types.map((t) => {
          const best = Math.max(...modes.map((m) => byType[m][t]));
          return (
            <tr key={t}>
              <td>{TYPE_LABEL[t] || t}</td>
              {modes.map((m) => (
                <td key={m} className="num">{byType[m][t] === best ? <strong>{f3(byType[m][t])}</strong> : f3(byType[m][t])}</td>
              ))}
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

export default function MethodView() {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  useEffect(() => { api.results().then(setData).catch((e) => setError(e.message)); }, []);
  const meta = data?.meta;

  return (
    <section className="view">
      <header className="view-head">
        <h2>Method and results</h2>
        <p className="lead">
          How a CV becomes searchable evidence, and how well each retrieval strategy finds the right candidates.
          Figures on this page are read from the project's evaluation files.
        </p>
      </header>

      <figure className="pipeline">
        <ol>
          {STAGES.map((s) => (
            <li key={s.name}>
              <span className="stage-name">{s.name}</span>
              <span className="stage-text">{s.text}</span>
            </li>
          ))}
        </ol>
        <figcaption><span className="label">Figure 1.</span> Processing pipeline, from file upload to cited answer.
          Stages 1–5 run once per CV; stages 6–7 run for every question.</figcaption>
      </figure>

      <h3 className="section-title">Evaluation</h3>
      {error && <div className="notice error">Results are not available: {error}</div>}
      {!data && !error && <p className="muted">Loading results…</p>}
      {data && (
        <>
          <p className="prose">
            {meta.n_questions} questions were written and checked by hand against {meta.n_candidates} CVs
            ({meta.n_chunks} indexed passages). For each question, the relevant candidates are known.
            Recall@k is the share of relevant candidates found in the top k (k = 5, 10); MRR rewards ranking the
            first relevant candidate high. Dense model <code>{meta.model}</code>, sparse model{" "}
            <code>{meta.sparse_model}</code>.
          </p>
          <RetrievalChart rows={data.baseline} />
          <TableBlock><RetrievalTable rows={data.baseline} /></TableBlock>
          <p className="prose">
            Hybrid retrieval is best on every metric. Reranking with a cross-encoder helped education and experience
            questions but hurt skill and language look-ups, and lowered Recall@5 overall; it is therefore off.
          </p>
          {data.finetuned && <TableBlock><FinetuneTable base={data.baseline} ft={data.finetuned} /></TableBlock>}
          {data.finetuned && (
            <p className="prose">
              Fine-tuning improved a synthetic check on held-out CVs but did not transfer to real recruiter
              questions, so the base model stays in use.
            </p>
          )}
          <TableBlock><TypeTable byType={data.mrr_by_type} /></TableBlock>
        </>
      )}
    </section>
  );
}

const TableBlock = ({ children }) => <div className="table-scroll">{children}</div>;
