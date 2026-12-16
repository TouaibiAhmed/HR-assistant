async function request(path, options = {}) {
  const res = await fetch(`/api${path}`, options);
  let data = null;
  try { data = await res.json(); } catch { /* empty body */ }
  if (!res.ok) {
    const detail = data && data.detail;
    throw new Error(typeof detail === "string" ? detail : `Request failed (${res.status})`);
  }
  return data;
}

const json = (body) => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  health: () => request("/health"),
  results: () => request("/results"),
  search: (body) => request("/search", json(body)),
  match: (body) => request("/match", json(body)),
  ask: (question) => request("/ask", json({ question })),
  profile: (id) => request(`/candidates/${encodeURIComponent(id)}`),
  upload: (files, category) => {
    const form = new FormData();
    [...files].forEach((f) => form.append("files", f));
    form.append("category", category || "");
    return request("/upload", { method: "POST", body: form });
  },
};

/** "INFORMATION-TECHNOLOGY" -> "Information technology" */
export const prettyCategory = (c) => {
  if (!c) return "";
  if (c.length <= 3) return c.toUpperCase(); // acronyms such as HR
  return c.charAt(0) + c.slice(1).toLowerCase().replace(/-/g, " ");
};
