import React, { useState } from "react";
import { api, prettyCategory } from "../api.js";
import ResultsTable from "../components/ResultsTable.jsx";

export default function SearchView({ categories, onOpenProfile }) {
  const [query, setQuery] = useState("");
  const [minYears, setMinYears] = useState(0);
  const [category, setCategory] = useState("");
  const [topK, setTopK] = useState(5);
  const [results, setResults] = useState(null);
  const [caption, setCaption] = useState("");
  const [shownQuery, setShownQuery] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const run = async (e) => {
    e.preventDefault();
    if (!query.trim()) return;
    setLoading(true); setError("");
    try {
      const years = Number(minYears) || 0;
      const res = await api.search({ query, min_years: years, category: category || null, top_k: Number(topK) });
      const filters = [category && prettyCategory(category), years > 0 && `at least ${years} years`].filter(Boolean);
      setCaption(`Top candidates for “${query.trim()}”${filters.length ? `, filtered by ${filters.join(" and ")}` : ""}.`);
      setShownQuery(query);
      setResults(res.results);
    } catch (err) { setError(err.message); setResults(null); }
    finally { setLoading(false); }
  };

  return (
    <section className="view">
      <header className="view-head">
        <h2>Search candidates</h2>
        <p className="lead">
          Hybrid search combines keyword matching (BM25) with semantic similarity, then ranks candidates by their
          best-matching passage. Filters are applied before ranking.
        </p>
      </header>

      <form className="search-form" onSubmit={run}>
        <label className="field">
          <span>Skills or need</span>
          <input className="input" value={query} onChange={(e) => setQuery(e.target.value)}
                 placeholder="Python, SQL and cloud data pipelines" />
        </label>
        <fieldset className="field chips-field">
          <legend>Category</legend>
          <div className="chips" role="radiogroup" aria-label="Category">
            {["", ...categories].map((c) => (
              <button type="button" key={c || "all"} role="radio" aria-checked={category === c}
                      className="chip" onClick={() => setCategory(c)}>
                {c ? prettyCategory(c) : "All categories"}
              </button>
            ))}
          </div>
        </fieldset>
        <div className="form-row">
          <label className="inline-field">
            <span>At least</span>
            <input className="input years-input" type="number" min="0" max="60" value={minYears}
                   onChange={(e) => setMinYears(e.target.value)} />
            <span>years of experience</span>
          </label>
          <span className="spacer" />
          <label className="inline-field">
            <span>Show</span>
            <select className="input" value={topK} onChange={(e) => setTopK(e.target.value)}>
              {[5, 10, 20].map((n) => <option key={n} value={n}>{n} candidates</option>)}
            </select>
          </label>
          <button className="btn primary" disabled={loading || !query.trim()}>{loading ? "Searching…" : "Search"}</button>
        </div>
      </form>

      {error && <div className="notice error">The search failed: {error}</div>}
      <ResultsTable results={results} caption={caption} query={shownQuery} onOpenProfile={onOpenProfile} />
    </section>
  );
}
