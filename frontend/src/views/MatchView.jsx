import React, { useState } from "react";
import { api } from "../api.js";
import ResultsTable from "../components/ResultsTable.jsx";

const SAMPLE = "Senior Financial Analyst. Builds forecasts and budgets, runs variance analysis, " +
  "uses advanced Excel and reports to the CFO.";

export default function MatchView({ onOpenProfile }) {
  const [jd, setJd] = useState("");
  const [topK, setTopK] = useState(5);
  const [results, setResults] = useState(null);
  const [shownJd, setShownJd] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const run = async (e) => {
    e?.preventDefault();
    if (!jd.trim()) return;
    setLoading(true); setError("");
    try { setResults((await api.match({ job_description: jd, top_k: Number(topK) })).results); setShownJd(jd); }
    catch (err) { setError(err.message); setResults(null); }
    finally { setLoading(false); }
  };

  return (
    <section className="view">
      <header className="view-head">
        <h2>Match a job post</h2>
        <p className="lead">
          Paste a job description. Candidates are ranked by the CV passages closest to it; long descriptions
          work best because their exact terms help keyword matching.
        </p>
      </header>

      <form onSubmit={run}>
        <label className="field">
          <span>Job description</span>
          <textarea className="input jd-input" rows={7} value={jd} maxLength={8000}
                    onChange={(e) => setJd(e.target.value)} placeholder="Paste the job description here." />
        </label>
        <div className="form-row">
          <button type="button" className="btn quiet" onClick={() => setJd(SAMPLE)}>Insert an example</button>
          <span className="spacer" />
          <label className="inline-field">
            <span>Show</span>
            <select className="input" value={topK} onChange={(e) => setTopK(e.target.value)}>
              {[3, 5, 10].map((n) => <option key={n} value={n}>{n} candidates</option>)}
            </select>
          </label>
          <button className="btn primary" disabled={loading || !jd.trim()}>{loading ? "Matching…" : "Rank candidates"}</button>
        </div>
      </form>

      {error && <div className="notice error">The match failed: {error}</div>}
      <ResultsTable results={results} caption="Candidates ranked against the job description." query={shownJd}
                    onOpenProfile={onOpenProfile} />
    </section>
  );
}
