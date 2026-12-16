"""Draft the retrieval evaluation set (NOT ground truth).

For every question, candidates are proposed by checking BOTH:
  * the structured metadata in data/processed/<id>.json
  * a keyword/regex search in the anonymized CV text (data/subset/<id>.pdf,
    parsed + anonymized exactly like the ingestion pipeline does)

Each proposed candidate carries evidence: which source matched ("metadata",
"cv_text" or "both") and the snippet / metadata value used.  A candidate
matched by only one source is a hint that it needs a closer look.

Output: data/evaluation/questions_draft.json (every item verified=false).
Review it with:  streamlit run scripts/review_questions.py

Usage:  python scripts/draft_eval_questions.py
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ingestion.anonymizer import anonymize  # noqa: E402
from src.ingestion.parser import extract_text  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
SUBSET = ROOT / "data" / "subset"
OUT = ROOT / "data" / "evaluation" / "questions_draft.json"

SNIPPET_RADIUS = 90


# --------------------------------------------------------------------------- data
def load_candidates() -> tuple[dict[str, dict], dict[str, str]]:
    metas, texts = {}, {}
    for p in sorted(PROCESSED.glob("*.json")):
        meta = json.loads(p.read_text(encoding="utf-8"))
        cid = str(meta.get("candidate_id", p.stem))
        metas[cid] = meta
        pdf = SUBSET / f"{cid}.pdf"
        texts[cid] = anonymize(extract_text(pdf)).text if pdf.exists() else ""
    return metas, texts


def clean(s: str) -> str:
    s = re.sub(r"[^\x20-\x7E]", " ", s)  # drop mojibake / control chars
    return re.sub(r"\s+", " ", s).strip()


def snippet(text: str, m: re.Match) -> str:
    a, b = max(0, m.start() - SNIPPET_RADIUS), min(len(text), m.end() + SNIPPET_RADIUS)
    return ("..." if a else "") + clean(text[a:b]) + ("..." if b < len(text) else "")


# --------------------------------------------------------------------- conditions
@dataclass
class Cond:
    """One requirement of a question.

    meta(m)  -> str | None : metadata evidence string if metadata satisfies it.
    text_re              : regex searched in the CV text.
    mode "either": candidate satisfies the condition if metadata OR CV text matches.
    mode "meta"  : metadata decides (e.g. years, category); CV regex is only
                   attached as supporting evidence.
    """
    label: str
    meta: Callable[[dict], str | None] | None = None
    text_re: str | None = None
    mode: str = "either"

    def check(self, m: dict, text: str) -> dict | None:
        meta_ev = self.meta(m) if self.meta else None
        txt = re.search(self.text_re, text, re.I) if self.text_re else None
        ok = bool(meta_ev) if self.mode == "meta" else bool(meta_ev or txt)
        if not ok:
            return None
        source = "both" if (meta_ev and txt) else ("metadata" if meta_ev else "cv_text")
        return {
            "condition": self.label,
            "source": source,
            "metadata": meta_ev,
            "cv_snippet": snippet(text, txt) if txt else None,
        }


def meta_regex(rx: str, fields=("skills", "job_titles")) -> Callable[[dict], str | None]:
    pat = re.compile(rx, re.I)

    def f(m: dict) -> str | None:
        hits = [f"{fld}: {v}" for fld in fields for v in (m.get(fld) or []) if pat.search(str(v))]
        return "; ".join(hits) if hits else None
    return f


def skill(label: str, rx: str) -> Cond:
    return Cond(label, meta_regex(rx), rx)


def years(label: str, lo: float | None = None, hi: float | None = None) -> Cond:
    def f(m):
        y = m.get("years_experience")
        if y is None:
            return None
        if (lo is None or y >= lo) and (hi is None or y <= hi):
            return f"years_experience: {y}"
        return None
    return Cond(label, f, r"\b\d{1,2}\+?\s*(?:years|yrs)\b", mode="meta")


def category(label: str, cats: set[str], support_rx: str | None = None) -> Cond:
    def f(m):
        c = m.get("category", "")
        return f"category: {c}" if c in cats else None
    return Cond(label, f, support_rx, mode="meta")


def degree(label: str, levels: set[str], rx: str, mode: str = "either") -> Cond:
    def f(m):
        d = m.get("degree_level")
        return f"degree_level: {d}" if d in levels else None
    return Cond(label, f, rx, mode=mode)


def language(label: str, langs: set[str], rx: str) -> Cond:
    def f(m):
        hits = [l for l in (m.get("languages") or []) if l in langs]
        return f"languages: {', '.join(hits)}" if hits else None
    return Cond(label, f, rx)


MASTER_RX = r"\b(Master(?:'s|s)? (?:of|in|degree)|M\.?B\.?A\b|M\.S\.|\bMS in\b|M\.A\.|MSc\b)"
BACHELOR_RX = r"\b(Bachelor(?:'s|s)?\b|B\.S\.|B\.A\.|\bBS in\b|\bBA in\b|BSc\b)"
PHD_RX = r"\b(Ph\.?\s?D\.?|Doctor of|Doctorate)\b"
ASSOC_RX = (r"\bAssociate(?:'s)?\s+(?:of\s+(?:Arts|Science|Applied|General)|Degree|in\s+[A-Z])"
            r"|\bA\.A\.S?\.|\bAAS\b|\bA\.S\.\s")


# ----------------------------------------------------------------------- questions
@dataclass
class Q:
    type: str
    question: str
    conds: list[Cond]
    notes: str = ""
    expect_single: bool = False
    extra: dict = field(default_factory=dict)


QUESTIONS: list[Q] = [
    # ---------------------------------------------------------------- skill lookup (12)
    Q("skill_lookup", "Which candidates know SQL?", [skill("SQL", r"\b(?:T-|PL/|My|MS |Microsoft )?SQL\b")]),
    Q("skill_lookup", "Find candidates who use AutoCAD.", [skill("AutoCAD", r"\bAuto\s?CAD\b")]),
    Q("skill_lookup", "Who has SolidWorks experience?", [skill("SolidWorks", r"\bSolid\s?Works\b")]),
    Q("skill_lookup", "Which candidates are skilled in Adobe Photoshop?", [skill("Photoshop", r"\bPhotoshop\b")]),
    Q("skill_lookup", "Show me candidates who have used QuickBooks.", [skill("QuickBooks", r"\bQuick\s?Books\b")]),
    Q("skill_lookup", "Which candidates have worked with PeopleSoft?", [skill("PeopleSoft", r"\bPeople\s?Soft\b")]),
    Q("skill_lookup", "Who has SAP experience?", [skill("SAP", r"\bSAP\b")]),
    Q("skill_lookup", "Find candidates with Active Directory experience.", [skill("Active Directory", r"\bActive Directory\b")]),
    Q("skill_lookup", "Which candidates have worked with VMware?", [skill("VMware", r"\bVM\s?ware\b|\bvSphere\b|\bESXi?\b")]),
    Q("skill_lookup", "Who has used Salesforce?", [skill("Salesforce", r"\bSales\s?force\b|\bSFDC\b")]),
    Q("skill_lookup", "Which candidates have Six Sigma training or certification?", [skill("Six Sigma", r"\bSix Sigma\b|\b6\s?Sigma\b")]),
    Q("skill_lookup", "Find candidates who have worked with SharePoint.", [skill("SharePoint", r"\bShare\s?Point\b")]),

    # ------------------------------------------------------------- experience filter (10)
    Q("experience_filter", "HR professionals with at least 15 years of experience.",
      [category("HR category", {"HR"}, r"\bHR\b|Human Resources"), years(">=15 years", lo=15)]),
    Q("experience_filter", "Engineering candidates with more than 20 years of experience.",
      [category("ENGINEERING category", {"ENGINEERING"}, r"\bEngineer"), years(">20 years", lo=21)]),
    Q("experience_filter", "Sales candidates with less than 5 years of experience.",
      [category("SALES category", {"SALES"}, r"\bSales\b"), years("<5 years", hi=4)]),
    Q("experience_filter", "IT candidates with 10 or more years of experience who know Linux.",
      [category("INFORMATION-TECHNOLOGY category", {"INFORMATION-TECHNOLOGY"}), years(">=10 years", lo=10),
       skill("Linux", r"\bLinux\b|\bRed\s?Hat\b|\bUbuntu\b|\bCentOS\b")]),
    Q("experience_filter", "Finance candidates with 10+ years of experience and general ledger work.",
      [category("FINANCE category", {"FINANCE"}), years(">=10 years", lo=10),
       skill("General ledger", r"\bgeneral ledger\b|\bG/L\b")]),
    Q("experience_filter", "Designers with at least 8 years of experience who use Illustrator.",
      [category("DESIGNER category", {"DESIGNER"}), years(">=8 years", lo=8), skill("Illustrator", r"\bIllustrator\b")]),
    Q("experience_filter", "Candidates with over 20 years of experience who have done project management.",
      [years(">20 years", lo=21), skill("Project management", r"\bproject manag")]),
    Q("experience_filter", "Candidates with 5 to 10 years of experience in recruiting.",
      [years("5-10 years", lo=5, hi=10), skill("Recruiting", r"\brecruit(?:ing|ment|er)\b|\btalent acquisition\b")]),
    Q("experience_filter", "Candidates with under 10 years of experience who handled accounts payable.",
      [years("<10 years", hi=9), skill("Accounts payable", r"\baccounts? payable\b|\bA/P\b")]),
    Q("experience_filter", "Sales candidates with more than 25 years of experience.",
      [category("SALES category", {"SALES"}, r"\bSales\b"), years(">25 years", lo=26)]),

    # --------------------------------------------------------------------- education (10)
    Q("education", "Which candidates hold a PhD?", [degree("PhD", {"phd"}, PHD_RX)]),
    Q("education", "Find candidates with an MBA.", [Cond("MBA", meta_regex(r"\bMBA\b"), r"\bM\.?B\.?A\b|Master of Business Administration")]),
    Q("education", "IT candidates with a master's degree.",
      [category("INFORMATION-TECHNOLOGY category", {"INFORMATION-TECHNOLOGY"}), degree("Master's", {"master"}, MASTER_RX)]),
    Q("education", "Who has a bachelor's degree in engineering?",
      [Cond("Bachelor's in engineering", None, r"\b(Bachelor(?:'s|s)?|B\.?S\.?|B\.?E\.?|B\.?Tech)\b[^\n]{0,60}Engineering")]),
    Q("education", "Which candidates' highest degree is an associate degree?",
      [degree("Associate (highest)", {"associate"}, ASSOC_RX, mode="meta")],
      notes="'Highest degree' comes from metadata degree_level; check the CV doesn't also list a bachelor's or higher."),
    Q("education", "Sales candidates with no college degree.",
      [category("SALES category", {"SALES"}), degree("high school / none", {"high_school", "none"}, None, mode="meta")],
      notes="CV text can't prove the absence of a degree: check the education section manually."),
    Q("education", "Which candidates are Certified Public Accountants (CPA)?",
      [Cond("CPA", meta_regex(r"\bCPA\b|Certified Public Accountant"), r"\bCPA\b|Certified Public Accountant")]),
    Q("education", "Find candidates with a degree in accounting.",
      [Cond("Accounting degree", None, r"\b(Bachelor|Master|Associate|B\.?S\.?|B\.?A\.?|M\.?S\.?|degree)\b[^\n]{0,50}\bAccounting\b")]),
    Q("education", "Who has a master's degree in human resources?",
      [Cond("Master's in HR", None, r"\b(Master|M\.?S\.?|M\.?A\.?)\b[^\n]{0,60}(Human Resource|HR Management)")]),
    Q("education", "Which candidates studied graphic design or fine arts?",
      [Cond("Design/fine arts degree", None,
            r"\b(Bachelor|Associate|Master|B\.?F\.?A|M\.?F\.?A|degree|Diploma)\b[^\n]{0,60}(Graphic Design|Fine Arts?|Visual Communication)")]),

    # ---------------------------------------------------------------------- language (8)
    Q("language", "Which candidates speak Spanish?", [language("Spanish", {"Spanish"}, r"\bSpanish\b")]),
    Q("language", "Find candidates who speak Chinese (Mandarin or Cantonese).",
      [language("Chinese", {"Chinese", "Mandarin", "Cantonese"}, r"\b(Chinese|Mandarin|Cantonese)\b")]),
    Q("language", "Who speaks Arabic?", [language("Arabic", {"Arabic"}, r"\bArabic\b")]),
    Q("language", "Which candidates speak Hindi or Tamil?", [language("Hindi/Tamil", {"Hindi", "Tamil"}, r"\b(Hindi|Tamil)\b")]),
    Q("language", "Find French-speaking candidates.", [language("French", {"French"}, r"\bFrench\b")]),
    Q("language", "Who speaks Russian or Ukrainian?", [language("Russian/Ukrainian", {"Russian", "Ukrainian"}, r"\b(Russian|Ukrainian)\b")]),
    Q("language", "Which candidates describe themselves as bilingual or multilingual?",
      [Cond("Bilingual", lambda m: (f"languages: {', '.join(m['languages'])}" if len(m.get("languages") or []) >= 2 else None),
            r"\b(bilingual|multilingual|fluent in)\b")]),
    Q("language", "Does anyone speak Japanese?", [language("Japanese", {"Japanese"}, r"\bJapanese\b")]),

    # ------------------------------------------------------------------- paraphrased (12)
    Q("paraphrased", "Who can take care of processing employees' pay checks?",
      [skill("payroll", r"\bpayroll\b")], notes="Paraphrase of 'payroll'."),
    Q("paraphrased", "Who has built or coded websites?",
      [skill("web development", r"\bHTML\d?\b|\bCSS\d?\b|\bweb (?:design|development|developer)\b|\bwebsite develop")],
      notes="Paraphrase of HTML/CSS/web development."),
    Q("paraphrased", "Who can produce technical drawings on a computer?",
      [skill("CAD drafting", r"\bAuto\s?CAD\b|\bCAD\b|\bdrafting\b|\bSolid\s?Works\b|\bMicroStation\b")],
      notes="Paraphrase of CAD / drafting."),
    Q("paraphrased", "Which candidates have handled money at a till?",
      [skill("cash handling", r"\bcash (?:handling|register|drawer)\b|\bhandl\w* cash\b|\bPOS\b")],
      notes="Paraphrase of cash handling / cash register."),
    Q("paraphrased", "Who has made sure company data could be restored after a system crash?",
      [skill("backup / disaster recovery", r"\bdisaster recovery\b|\bback\s?-?ups?\b|\bbusiness continuity\b")],
      notes="Paraphrase of backup / disaster recovery."),
    Q("paraphrased", "Who has looked after relationships with suppliers?",
      [skill("vendor management", r"\bvendor (?:management|relations|relationships?)\b"
                                  r"|\bsupplier (?:management|relations|relationships?)\b|\bmanag\w* (?:vendors|suppliers)\b")],
      notes="Paraphrase of vendor / supplier relationship management."),
    Q("paraphrased", "Which candidates have examined financial records to check they were correct?",
      [Cond("financial auditing", meta_regex(r"audit"),
            r"\b(?:internal|external|financial|SOX) audits?\b|\bauditor\b"
            r"|\baudit(?:ed|ing)? (?:of )?(?:financial|accounts|books|ledgers?|invoices|expense)")],
      notes="Paraphrase of financial audit. Safety/ISO audits deliberately excluded."),
    Q("paraphrased", "Who has created learning courses for staff?",
      [skill("instructional design", r"\binstructional design\b|\bcurriculum\b|\be-?learning\b|\btraining (?:program|material|module|course)s?\b")],
      notes="Paraphrase of instructional design / training development."),
    Q("paraphrased", "Who has predicted future revenue or spending?",
      [skill("forecasting", r"\bforecast(?:s|ing)?\b|\bprojections?\b")], notes="Paraphrase of forecasting."),
    Q("paraphrased", "Who has worked on cutting waste out of production processes?",
      [skill("lean manufacturing", r"\blean\b|\bkaizen\b|\b5S\b|\bSix Sigma\b|\bwaste reduction\b")],
      notes="Paraphrase of lean / 5S / Six Sigma."),
    Q("paraphrased", "Who has helped settle disagreements between staff members?",
      [skill("employee relations", r"\bemployee relations\b|\bconflict resolution\b|\bgrievances?\b|\bmediat\w+")],
      notes="Paraphrase of employee relations / conflict resolution."),
    Q("paraphrased", "Who can set up and run a company's computer network?",
      [skill("network administration", r"\bnetwork (?:administration|administrator|admin|engineer)\b|\bLAN\b|\bWAN\b|\bCisco\b|\brouters?\b")],
      notes="Paraphrase of network administration."),

    # ------------------------------------------------------------ job-description match (8)
    Q("job_description_match",
      "Job: Senior Systems Administrator. Needs 8+ years of experience, Windows Server and Active Directory, VMware a plus.",
      [years(">=8 years", lo=8), skill("Windows Server", r"\bWindows Server\b|\bServer 20\d\d\b"),
       skill("Active Directory", r"\bActive Directory\b")],
      notes="VMware is 'a plus' (not required); rank VMware holders higher."),
    Q("job_description_match",
      "Job: Payroll Specialist. Must have hands-on payroll processing with ADP or PeopleSoft.",
      [skill("payroll", r"\bpayroll\b"), skill("ADP/PeopleSoft", r"\bADP\b|\bPeople\s?Soft\b")]),
    Q("job_description_match",
      "Job: Mechanical Design Engineer. Bachelor's in engineering, SolidWorks or AutoCAD required.",
      [degree("Bachelor's or higher", {"bachelor", "master", "phd"}, None, mode="meta"),
       skill("SolidWorks/AutoCAD", r"\bSolid\s?Works\b|\bAuto\s?CAD\b"),
       category("ENGINEERING category", {"ENGINEERING"}, r"\bEngineer")]),
    Q("job_description_match",
      "Job: Graphic Designer. Must be proficient in Photoshop, Illustrator and InDesign.",
      [skill("Photoshop", r"\bPhotoshop\b"), skill("Illustrator", r"\bIllustrator\b"), skill("InDesign", r"\bIn\s?Design\b")]),
    Q("job_description_match",
      "Job: Staff Accountant. Bachelor's degree, general ledger and account reconciliation experience.",
      [degree("Bachelor's or higher", {"bachelor", "master", "phd"}, None, mode="meta"),
       skill("General ledger", r"\bgeneral ledger\b|\bG/L\b"), skill("Reconciliation", r"\breconcil\w+")]),
    Q("job_description_match",
      "Job: HR Generalist. 5+ years in HR, benefits administration and employee relations.",
      [years(">=5 years", lo=5), skill("Benefits", r"\bbenefits? (?:administration|enrollment|programs?)\b"),
       skill("Employee relations", r"\bemployee relations\b")]),
    Q("job_description_match",
      "Job: Bilingual Sales Representative. Sales experience and fluent Spanish.",
      [skill("Sales", r"\bsales\b"), language("Spanish", {"Spanish"}, r"\bSpanish\b")]),
    Q("job_description_match",
      "Job: .NET Web Developer. C# or ASP.NET, JavaScript and SQL.",
      [skill("C#/ASP.NET", r"C#|\bASP\.?NET\b|\.NET\b"), skill("JavaScript", r"\bJava\s?Script\b|\bjQuery\b"),
       skill("SQL", r"\bSQL\b")]),

    # ---------------------------------------------------------- single-candidate detail (10)
    Q("single_candidate_detail", "Which candidate has used DasyLab for test data capture?",
      [skill("DasyLab", r"\bDasy\s?Lab\b")], expect_single=True),
    Q("single_candidate_detail", "Who has semiconductor fab experience with wet etch and plasma asher equipment?",
      [skill("wet etch / plasma asher", r"\bwet etch\b|\bplasma asher\b")], expect_single=True),
    Q("single_candidate_detail", "Which candidate is Pega certified?",
      [skill("Pega", r"\bPega\b")], expect_single=True),
    Q("single_candidate_detail", "Which candidate has worked in a dialysis setting?",
      [skill("Dialysis", r"\bdialysis\b")], expect_single=True),
    Q("single_candidate_detail", "Who has government contracting and fund accounting experience?",
      [skill("Government contracting", r"\bgovernment contract\w*\b"), skill("Fund accounting", r"\bfund accounting\b")],
      expect_single=True),
    Q("single_candidate_detail", "Which candidate has administered Symantec Endpoint Protection?",
      [skill("Symantec Endpoint Protection", r"\bSymantec Endpoint Protection\b")], expect_single=True),
    Q("single_candidate_detail", "Who built an HR scorecard for the business?",
      [skill("HR scorecard", r"\bHR scorecard\b|\bscorecard\b")], expect_single=True),
    Q("single_candidate_detail", "Which designer has done menu design for restaurants?",
      [skill("Menu design", r"\bmenu design")], expect_single=True),
    Q("single_candidate_detail", "Which candidate has done snow plowing work?",
      [skill("Snow plowing", r"\bsnow plow\w*")], expect_single=True),
    Q("single_candidate_detail", "Who has sold property and casualty insurance products?",
      [skill("P&C insurance", r"\bproperty and casualty\b|\bP&C\b")], expect_single=True),
]


# --------------------------------------------------------------------------- build
def build() -> list[dict]:
    metas, texts = load_candidates()
    out = []
    for i, q in enumerate(QUESTIONS, 1):
        relevant, evidence = [], []
        for cid, m in metas.items():
            checks = [c.check(m, texts[cid]) for c in q.conds]
            if all(checks):
                sources = {c["source"] for c in checks}
                relevant.append(cid)
                evidence.append({
                    "candidate_id": cid,
                    "match_source": "both" if sources == {"both"} else
                                    ("metadata_only" if sources <= {"metadata"} else
                                     "cv_text_only" if sources <= {"cv_text"} else "mixed"),
                    "checks": checks,
                })
        notes = q.notes
        if q.expect_single and len(relevant) != 1:
            notes = (notes + " " if notes else "") + f"Expected 1 candidate, keyword search found {len(relevant)}."
        out.append({
            "id": f"q{i:03d}",
            "question": q.question,
            "type": q.type,
            "relevant_candidates": relevant,
            "evidence": evidence,
            "notes": notes,
            "verified": False,
        })
    return out


def main() -> None:
    qs = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(qs, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(qs)} draft questions to {OUT.relative_to(ROOT)}")
    for q in qs:
        n = len(q["relevant_candidates"])
        flag = "  <-- check" if n == 0 or n > 30 or "Expected 1" in q["notes"] else ""
        print(f"{q['id']} [{q['type']:<24}] {n:3d}  {q['question'][:70]}{flag}")


if __name__ == "__main__":
    main()
