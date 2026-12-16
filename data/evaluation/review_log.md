# Evaluation set review (2026-11-15)

Rules: candidates supported only by LLM-extracted metadata (term absent from the CV text) were removed; keyword false positives were removed after reading the evidence snippet; questions whose ground truth exists only in LLM metadata were dropped. Experience-year filters still rely on LLM-extracted years (noted as a limitation).

Note: CVs 19147603 and 28398216 have identical text (duplicate in the source dataset).

- q001: 21 -> 20 relevant
- q004: 18 -> 16 relevant
- q007: 16 -> 14 relevant
- q010: 5 -> 3 relevant
- q019: 26 -> 24 relevant
- q024: 16 -> 14 relevant
- q025: 9 -> 8 relevant
- q027: DROPPED - 'highest degree' is only knowable from LLM metadata; not a fair retrieval question
- q028: DROPPED - negation ('no college degree') defined only by LLM metadata
- q029: 6 -> 4 relevant
- q034: 5 -> 4 relevant
- q037: 2 -> 1 relevant
- q038: 2 -> 1 relevant
- q039: 17 -> 9 relevant
- q041: 30 -> 26 relevant
- q042: 21 -> 16 relevant
- q044: 23 -> 18 relevant
- q045: 19 -> 14 relevant
- q046: 17 -> 10 relevant
- q047: 13 -> 5 relevant
- q048: 15 -> 11 relevant
- q049: 15 -> 14 relevant
- q050: 16 -> 14 relevant
- q051: 27 -> 24 relevant
- q052: 21 -> 17 relevant

Result: 68 verified questions.
