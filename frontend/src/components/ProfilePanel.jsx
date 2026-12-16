import React, { useEffect, useRef, useState } from "react";
import { api, prettyCategory } from "../api.js";

const DEGREE = {
  none: "None", high_school: "High school", associate: "Associate", bachelor: "Bachelor's",
  master: "Master's", phd: "PhD", other: "Other",
};

function List({ items }) {
  if (!items || items.length === 0) return <span className="muted">Not stated</span>;
  return <ul className="tags">{items.map((x) => <li key={x}>{x}</li>)}</ul>;
}

export default function ProfilePanel({ candidateId, onClose }) {
  const [p, setP] = useState(null);
  const [error, setError] = useState("");
  const closeRef = useRef(null);

  useEffect(() => {
    setP(null); setError("");
    api.profile(candidateId).then(setP).catch((e) => setError(e.message));
  }, [candidateId]);

  useEffect(() => {
    closeRef.current?.focus();
    const onKey = (e) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <div className="overlay" onClick={onClose}>
      <aside className="panel" role="dialog" aria-modal="true" aria-labelledby="panel-title"
             onClick={(e) => e.stopPropagation()}>
        <header className="panel-head">
          <div>
            <h2 id="panel-title">Candidate {candidateId}</h2>
            {p?.category && <p className="muted">{prettyCategory(p.category)}</p>}
          </div>
          <button ref={closeRef} className="btn quiet" onClick={onClose}>Close</button>
        </header>
        {error && <div className="notice error">The profile could not be loaded: {error}</div>}
        {!p && !error && <p className="muted">Loading profile…</p>}
        {p && (
          <>
            <dl className="facts">
              <div><dt>Experience</dt><dd>{p.years_experience ?? "—"} years</dd></div>
              <div><dt>Highest degree</dt><dd>{DEGREE[p.degree_level] || p.degree_level || "—"}</dd></div>
            </dl>
            <dl className="profile">
              <dt>Job titles</dt><dd><List items={p.job_titles} /></dd>
              <dt>Skills</dt><dd><List items={p.skills} /></dd>
              <dt>Languages</dt><dd><List items={p.languages} /></dd>
              <dt>Indexed CV sections</dt><dd><List items={p.sections} /></dd>
            </dl>
            <p className="panel-note">
              Experience, degree, skills and languages were extracted from the CV by an LLM and were not checked
              by hand. Contact details and names were removed before indexing.
            </p>
          </>
        )}
      </aside>
    </div>
  );
}
