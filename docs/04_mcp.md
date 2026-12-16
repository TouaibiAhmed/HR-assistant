# Step 4: MCP server and tool calling

The server (`src/hr_assistant/mcp_server/server.py`) exposes four tools over stdio:

| Tool | Purpose |
|---|---|
| `search_candidates(query, min_years=0, category=None, top_k=5)` | Hybrid BM25 + semantic search in Qdrant with filters; top 3 evidence chunks per candidate |
| `get_candidate_profile(candidate_id)` | Skills, years, degree, languages, job titles, and indexed CV sections |
| `match_job_description(job_description, top_k=5)` | Rank candidates against a full job description |
| `ask_hr_assistant(question)` | Grounded RAG answer with `[candidate_id, section]` citations |

Categories: `ENGINEERING`, `INFORMATION-TECHNOLOGY`, `SALES`, `HR`, `DESIGNER`, `FINANCE` (25 CVs each).
Candidates are identified only by an anonymized numeric `candidate_id`. No names or contact details are returned.

## Quick check with the included client

Qdrant must be running (`docker compose up -d`) and the CVs indexed. This starts the server, lists its tools and calls them:

```bash
python -m hr_assistant.mcp_server.client          # search, profile, job matching
python -m hr_assistant.mcp_server.client --ask    # also the cited answers (uses the LLM)
```

## Connect Claude Desktop

In Claude Desktop, open Settings > Developer > Edit Config and add the server, replacing `C:\\path\\to\\HR` with the
project folder. If the virtual environment has another name than `.venv`, change it too. Then restart Claude Desktop.

```json
{
  "mcpServers": {
    "hr-cv-assistant": {
      "command": "C:\\path\\to\\HR\\.venv\\Scripts\\python.exe",
      "args": ["C:\\path\\to\\HR\\src\\hr_assistant\\mcp_server\\server.py"]
    }
  }
}
```

## 5 demo questions (ask these in Claude Desktop)

1. **Filtered search.** *"Find IT candidates with at least 5 years of experience who know Python and SQL."*
   Expected tool: `search_candidates(query="Python SQL", min_years=5, category="INFORMATION-TECHNOLOGY")`.
   Shows: metadata filters, ranked candidates, and evidence snippets per section.

2. **Drill-down profile.** *"Show me the full profile of the top candidate from the previous search."*
   Expected tool: `get_candidate_profile(candidate_id=...)`.
   Shows: structured metadata (skills, years, degree, languages, job titles) and the list of CV sections, with no personal data.

3. **Job description matching.** *"Here is a job posting: 'Senior Financial Analyst. Builds forecasts and budgets, variance analysis, advanced Excel, reports to the CFO.' Who are the best 3 matches and why?"*
   Expected tool: `match_job_description(job_description=..., top_k=3)`.
   Shows: ranking against a long free-text JD, with the matching passages Claude uses to justify each pick.

4. **Grounded Q&A with citations.** *"Which HR candidates have experience with onboarding or employee relations? Cite your sources."*
   Expected tool: `ask_hr_assistant(question=...)`.
   Shows: an answer where every claim carries a `[candidate_id, section]` citation.

5. **Hallucination guard.** *"Which candidates are certified commercial airline pilots?"*
   Expected tool: `ask_hr_assistant(question=...)`.
   Shows: when the CVs contain no supporting evidence, the assistant answers "not found in the CVs" instead of inventing candidates.

**Bonus (multi-tool chain):** *"Compare the two best designers for a UX/UI role: search, open both profiles, and summarize the strengths of each."*
Claude chains `search_candidates`, then `get_candidate_profile` twice, then summarizes.

## Privacy note

All CV text is anonymized at ingestion (`src/hr_assistant/ingestion/anonymizer.py`). The server masks any e-mail address or URL again before returning text, and it refers to candidates only by `candidate_id`.
