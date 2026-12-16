import React, { useEffect, useState } from "react";
import { api } from "./api.js";
import AskView from "./views/AskView.jsx";
import SearchView from "./views/SearchView.jsx";
import MatchView from "./views/MatchView.jsx";
import UploadView from "./views/UploadView.jsx";
import MethodView from "./views/MethodView.jsx";
import ProfilePanel from "./components/ProfilePanel.jsx";

const THEME_KEY = "hr-cv-theme";

function initialTheme() {
  try {
    const saved = localStorage.getItem(THEME_KEY);
    if (saved === "light" || saved === "dark") return saved;
  } catch { /* storage unavailable */ }
  return window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

const MoonIcon = () => (
  <svg viewBox="0 0 16 16" aria-hidden="true"><path fill="currentColor"
    d="M6.2 1.3a6.7 6.7 0 1 0 8.5 8.5A5.6 5.6 0 0 1 6.2 1.3Z" /></svg>
);
const SunIcon = () => (
  <svg viewBox="0 0 16 16" aria-hidden="true"><g fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round">
    <circle cx="8" cy="8" r="3" /><path d="M8 1v1.6M8 13.4V15M1 8h1.6M13.4 8H15M3 3l1.1 1.1M11.9 11.9 13 13M3 13l1.1-1.1M11.9 4.1 13 3" /></g></svg>
);

const VIEWS = [
  { id: "ask", label: "Ask a question", hint: "Answers with cited CV passages" },
  { id: "search", label: "Search candidates", hint: "Skills, experience, category" },
  { id: "match", label: "Match a job post", hint: "Rank CVs against a description" },
  { id: "upload", label: "Add CVs", hint: "Index new or updated CVs" },
  { id: "method", label: "Method and results", hint: "Pipeline and evaluation" },
];

export default function App() {
  const [view, setView] = useState("ask");
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState("");
  const [profileId, setProfileId] = useState(null);
  const [theme, setTheme] = useState(initialTheme);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem(THEME_KEY, theme); } catch { /* storage unavailable */ }
  }, [theme]);

  const refreshHealth = () =>
    api.health().then((h) => { setHealth(h); setHealthError(""); })
      .catch((e) => setHealthError(e.message));

  useEffect(() => { refreshHealth(); }, []);
  useEffect(() => { window.scrollTo(0, 0); }, [view]);

  const categories = health?.categories || [];
  const openProfile = (id) => setProfileId(id);

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="masthead">
          <h1 className="title">HR CV Assistant</h1>
          <p className="subtitle">Hybrid retrieval and cited answers over anonymized CVs</p>
        </div>

        <nav className="nav" aria-label="Sections">
          {VIEWS.map((v) => (
            <button key={v.id} className="nav-item" aria-current={view === v.id ? "page" : undefined}
                    onClick={() => setView(v.id)}>
              <span className="nav-label">{v.label}</span>
              <span className="nav-hint">{v.hint}</span>
            </button>
          ))}
        </nav>

        <div className="index-status">
          {healthError ? (
            <p className="status-offline"><span className="dot off" />API not reachable</p>
          ) : (
            <>
              <p className="status-online"><span className="dot on" />Qdrant index online</p>
              <p className="status-count"><strong>{health ? health.candidates : "…"}</strong> candidates indexed</p>
            </>
          )}
          <button className="theme-switch" aria-pressed={theme === "dark"}
                  onClick={() => setTheme(theme === "dark" ? "light" : "dark")}>
            {theme === "dark" ? <SunIcon /> : <MoonIcon />}
            {theme === "dark" ? "Light mode" : "Dark mode"}
          </button>
        </div>
      </aside>

      <main className="main">
        {healthError && (
          <div className="notice error">
            The API at <code>/api</code> did not respond ({healthError}). Open Docker Desktop, then start the app
            with <code>run_app.bat</code>.
          </div>
        )}
        {view === "ask" && <AskView onOpenProfile={openProfile} />}
        {view === "search" && <SearchView categories={categories} onOpenProfile={openProfile} />}
        {view === "match" && <MatchView onOpenProfile={openProfile} />}
        {view === "upload" && <UploadView categories={categories} onUploaded={refreshHealth} />}
        {view === "method" && <MethodView />}

        <footer className="footer">
          Decision support only: hiring decisions stay with a person who reads the CVs.
          Candidates are anonymized and shown by ID only.
        </footer>
      </main>

      {profileId && <ProfilePanel candidateId={profileId} onClose={() => setProfileId(null)} />}
    </div>
  );
}
