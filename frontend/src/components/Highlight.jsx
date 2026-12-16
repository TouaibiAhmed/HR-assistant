import React from "react";

const STOP = new Set(("a an and are as at be by can for from has have in is it of on or the to who with which " +
  "what candidates candidate experience years year").split(" "));

/** Words of the query worth highlighting (3+ letters, not stop words), longest first. */
export function queryTerms(query) {
  const words = (query || "").toLowerCase().match(/[\p{L}\p{N}#+.]{3,}/gu) || [];
  return [...new Set(words.map((w) => w.replace(/\.+$/, "")).filter((w) => w.length >= 3 && !STOP.has(w)))]
    .sort((a, b) => b.length - a.length)
    .slice(0, 25);
}

const escape = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/** Wraps every occurrence of the terms (word-prefix match) in <mark>. */
export default function Highlight({ text, terms }) {
  if (!terms || terms.length === 0) return text;
  const re = new RegExp(`(?<![\\p{L}\\p{N}])(${terms.map(escape).join("|")})`, "giu");
  const parts = text.split(re);
  return parts.map((p, i) => (i % 2 === 1 ? <mark key={i}>{p}</mark> : p));
}
