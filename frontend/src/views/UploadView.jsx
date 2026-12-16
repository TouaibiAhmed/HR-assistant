import React, { useRef, useState } from "react";
import { api, prettyCategory } from "../api.js";

const STATUS_TEXT = { added: "Added", updated: "Updated", error: "Not added" };

export default function UploadView({ categories, onUploaded }) {
  const [files, setFiles] = useState([]);
  const [category, setCategory] = useState("");
  const [report, setReport] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [drag, setDrag] = useState(false);
  const input = useRef(null);

  const pick = (list) => setFiles([...list].filter((f) => /\.(pdf|docx)$/i.test(f.name)));

  const upload = async () => {
    if (!files.length) return;
    setLoading(true); setError(""); setReport(null);
    try {
      const res = await api.upload(files, category);
      setReport(res.results); setFiles([]); onUploaded();
    } catch (e) { setError(e.message); }
    finally { setLoading(false); }
  };

  return (
    <section className="view">
      <header className="view-head">
        <h2>Add CVs</h2>
        <p className="lead">
          PDF or Word files. Each CV is anonymized, split into sections and indexed; an LLM extracts skills,
          experience and languages. A file with the same name as an existing candidate replaces that candidate.
        </p>
      </header>

      <button type="button" className={`dropzone${drag ? " drag" : ""}`}
              onClick={() => input.current?.click()}
              onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
              onDragLeave={() => setDrag(false)}
              onDrop={(e) => { e.preventDefault(); setDrag(false); pick(e.dataTransfer.files); }}>
        {files.length ? (
          <>
            <strong>{files.length} file{files.length > 1 ? "s" : ""} ready</strong>
            <span className="muted">{files.map((f) => f.name).join(", ")}</span>
          </>
        ) : (
          <>
            <strong>Drop CV files here</strong>
            <span className="muted">or select to browse (PDF or DOCX, up to 10 MB each)</span>
          </>
        )}
      </button>
      <input ref={input} type="file" accept=".pdf,.docx" multiple hidden onChange={(e) => pick(e.target.files)} />

      <div className="form-row">
        <label className="inline-field">
          <span>Category</span>
          <select className="input" value={category} onChange={(e) => setCategory(e.target.value)}>
            <option value="">None</option>
            {categories.map((c) => <option key={c} value={c}>{prettyCategory(c)}</option>)}
          </select>
        </label>
        <span className="spacer" />
        <button className="btn primary" onClick={upload} disabled={loading || !files.length}>
          {loading ? "Indexing… about 5 s per CV" : "Index CVs"}
        </button>
      </div>

      {error && <div className="notice error">The upload failed: {error}</div>}
      {report && (
        <table className="table">
          <caption>Indexing report.</caption>
          <thead><tr><th>File</th><th>Candidate</th><th>Result</th><th className="num">Passages</th></tr></thead>
          <tbody>
            {report.map((r, i) => (
              <tr key={i}>
                <td>{r.file}</td>
                <td>{r.candidate_id || <span className="muted">—</span>}</td>
                <td>
                  <span className={`result-${r.status}`}>{STATUS_TEXT[r.status] || r.status}</span>
                  {r.detail && <div className="muted small">{r.detail}</div>}
                </td>
                <td className="num">{r.chunks ?? "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}
