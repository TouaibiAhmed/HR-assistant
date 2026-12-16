"""Split a CV into sections by heading detection, then into overlapping chunks."""
from __future__ import annotations

import re
from dataclasses import dataclass

from hr_assistant.config import CHUNK_MAX_TOKENS, CHUNK_OVERLAP_TOKENS

HEADING_ALIASES: dict[str, list[str]] = {
    "summary": ["summary", "professional summary", "career overview", "profile", "objective",
                "career objective", "about me", "highlights", "résumé professionnel", "profil",
                "objectif", "objectif professionnel", "résumé", "a propos", "à propos"],
    "experience": ["experience", "work experience", "professional experience", "work history",
                   "employment history", "career history", "expérience", "expérience professionnelle",
                   "expériences professionnelles", "parcours professionnel", "expérience de travail"],
    "education": ["education", "education and training", "academic background", "qualifications",
                  "academic qualifications", "formation", "formations", "éducation", "parcours académique",
                  "études", "diplômes", "formation académique"],
    "skills": ["skills", "technical skills", "core strengths", "core qualifications", "key skills",
               "skills summary", "areas of expertise", "competencies", "compétences",
               "compétences techniques", "compétences clés"],
    "languages": ["languages", "language skills", "langues", "compétences linguistiques"],
    "certifications": ["certifications", "certificates", "licenses", "certifications and licenses",
                       "accreditations", "certificats", "certification", "licences"],
    "projects": ["projects", "personal projects", "key projects", "selected projects", "projets",
                 "projets personnels", "réalisations"],
}
_ALIAS_TO_SECTION = {a: s for s, aliases in HEADING_ALIASES.items() for a in aliases}


@dataclass
class Chunk:
    """A piece of CV text belonging to one section."""

    section: str
    index: int
    text: str


def detect_heading(line: str) -> str | None:
    """Return the canonical section name if the line is a known heading, else None."""
    cleaned = re.sub(r"[:\-–_•*#]+$", "", line.strip()).strip().lower()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned or len(cleaned.split()) > 5:
        return None
    return _ALIAS_TO_SECTION.get(cleaned)


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split text into (section, body) pairs; text before any heading goes to 'other'."""
    sections: list[tuple[str, list[str]]] = [("other", [])]
    for line in text.split("\n"):
        heading = detect_heading(line)
        if heading:
            sections.append((heading, []))
        else:
            sections[-1][1].append(line)
    result = []
    for name, lines in sections:
        body = re.sub(r"[ \t]+", " ", "\n".join(lines)).strip()
        if body:
            result.append((name, body))
    return result


def chunk_words(text: str, max_tokens: int = CHUNK_MAX_TOKENS,
                overlap: int = CHUNK_OVERLAP_TOKENS) -> list[str]:
    """Split text into overlapping windows of ~max_tokens whitespace tokens."""
    words = text.split()
    if len(words) <= max_tokens:
        return [" ".join(words)] if words else []
    step = max_tokens - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + max_tokens]))
        if start + max_tokens >= len(words):
            break
    return chunks


def section_and_chunk(text: str) -> list[Chunk]:
    """Detect sections in a CV and return chunks (long sections are split with overlap)."""
    chunks: list[Chunk] = []
    counters: dict[str, int] = {}
    for name, body in split_sections(text):
        for piece in chunk_words(body):
            idx = counters.get(name, 0)
            counters[name] = idx + 1
            chunks.append(Chunk(section=name, index=idx, text=piece))
    return chunks
