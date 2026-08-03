# Reference check protocol (mandatory)

This file lives in the Overleaf-synced `paper/` folder. **Any AI agent must read this file before editing `main.tex`, `ref.bib`, or other manuscript sources in this directory.** Humans should run the same checklist before submission or major lit-review edits.

For prose style, figure rhythm, and sentence breaks, also read colocated **`WRITING.md`** before drafting or revising `main.tex`.

Canonical process distilled from the Benchmark paper audit (2026-07-31): Crossref-verified DOIs, claim↔citation narrative checks, and fixes in `main.tex` / `ref.bib`.

---

## Why this exists

Bibliography bugs that passed casual review:

1. **DOI off-by-one** — metadata looked fine; DOI resolved to a different paper.
2. **Frankenstein entry** — DOI from paper A, title/authors from paper B; narrative claimed C.
3. **Wrong venue/year** — symposium paper mis-filed as a journal article with a stolen article number/DOI.
4. **Dead entries** — correct bib rows never cited where the prose needed them (absorptivity/emissivity).
5. **Missing DOIs** — classic books/articles that now have Crossref DOIs.

**Rule:** Never trust a DOI because the title in the `.bib` looks right. Resolve the DOI and compare the returned record to the bib and to the sentence that cites it.

---

## Mandatory agent gate

Before any edit to manuscript files under a `paper/` tree:

1. Open and follow **this** `REF_CHECK.md` (the one colocated with that paper).
2. If `REF_CHECK.md` is missing from a new paper folder, **copy this file into that folder first**, then proceed.
3. When adding or changing citations, complete the checklist below (or an equivalent Crossref pass) in the same change set.
4. Do not invent bibliographic metadata. Prefer Crossref / publisher pages over memory or LLM recall.

---

## Sources of truth

| Artifact | Role |
|----------|------|
| `main.tex` | Every `\cite{...}` and the surrounding claim |
| `ref.bib` | Keys, titles, authors, venue, year, volume/pages, DOI |
| Crossref API | `https://api.crossref.org/works/{doi}` — authoritative DOI→record |
| This file | Process + anti-patterns |

Style in this project: `natbib` + `unsrtnat` + `doi` package. Keys are typically `FirstAuthorYear`.

---

## Full checklist

### A. Inventory

1. List every bib key in `ref.bib`.
2. List every key appearing in `\cite{...}` (and `\citep`, `\citepalp`, etc. if used).
3. Report: **missing cites** (tex key absent from bib), **orphans** (bib never cited), **duplicates**.

### B. DOI resolution (every entry with a DOI)

For each `doi = {...}`:

1. Fetch Crossref (or open `https://doi.org/<doi>`).
2. Confirm **title, first authors, year, journal/book, volume, pages/article number** match the bib.
3. Fail if the DOI resolves to a different work (even if volume/year are adjacent — article-number collisions are common in *Additive Manufacturing* / *Materials & Design*).

Entries **without** DOI (old proceedings, some books): verify via publisher/repository; do **not** invent a DOI. If Crossref later provides one (e.g. ASME Rosenthal, Woodhead Mills), add it.

### C. Narrative / claim check (every cite site)

For each `\cite{...}`:

1. Read the sentence (and prior sentence if the cite is mid-claim).
2. Ask: does this work actually support **this** claim?
3. Common failures:
   - Process-monitoring / defect paper cited for melt-pool cooling rates
   - DED paper cited as if it were LPBF (flag soft stretch; fix if claim is specific)
   - Calibration/UQ paper cited for the wrong method (PCE vs multi-level vs Kennedy–O’Hagan)
   - Absorptivity or emissivity discussed with **no** cite while relevant entries sit unused in the bib

### D. Wire or drop unused entries

- If a bib entry is relevant to prose (e.g. Ti–6Al–4V absorptivity, IR emissivity), **cite it** at the right sentence.
- If it is off-topic, **remove** it from `ref.bib` (do not leave dead weight unless `\nocite` is intentional).

### E. Re-verify after edits

1. Every remaining DOI still Crossref-OK.
2. Every `\cite` key exists; zero orphans (unless explicitly kept).
3. Old wrong DOIs / retired keys absent from both files.
4. Optional: compile `pdflatex` → `bibtex` → `pdflatex` ×2 and skim the reference list.

---

## Recommended Crossref one-liner

```bash
# Example: resolve one DOI
python3 -c "import json,urllib.request; d='10.xxxx/yyyy'; r=urllib.request.Request('https://api.crossref.org/works/'+d, headers={'User-Agent':'paper-ref-check/1.0'}); print(json.load(urllib.request.urlopen(r))['message']['title'][0])"
```

Batch all DOIs from `ref.bib`, sleep briefly between requests, and print `key | doi | authors | title | volume | pages`.

---

## Anti-patterns (do not ship)

| Anti-pattern | Example from Benchmark audit |
|--------------|------------------------------|
| Off-by-one DOI | `...matdes.2015.10.026` vs correct `...10.002` |
| DOI from paper A + title of paper B | DePond-named entry pointing at Forien et al. |
| Journal article number belonging to another paper | Nath SFF 2017 filed as *Addit. Manuf.* 101508 (Bayat et al.) |
| Cite cluster copy-paste without reading | IR “cooling rates” + wrong monitoring paper |
| Unused correct entries | Absorptivity/emissivity papers never cited |
| Trusting LLM-filled `.bib` fields | Always resolve DOI |

---

## Minimal fix patterns

1. **Wrong DOI, right paper** — replace DOI; keep key if metadata otherwise OK.
2. **Wrong paper for the claim** — replace bib entry **and** update `\cite` keys; rewrite the sentence if needed.
3. **Wrong venue** — change entry type (`@article` → `@inproceedings`), fix year/pages, **delete** false DOI.
4. **Missing support** — add `\cite{...}` at the claim; do not only append to the bib.

---

## Overleaf sync requirement

This `REF_CHECK.md` **must** remain in the local `paper/` directory that `scripts/sync_overleaf.sh` rsyncs to Overleaf, so the protocol travels with the manuscript. Do not gitignore it. When starting a new paper project:

1. Create `paper/REF_CHECK.md` (copy from an existing paper folder).
2. Point the Cursor paper-ref-check rule / agent instructions at that path.
3. Run the checklist whenever citations change.

---

## Benchmark audit outcome (reference)

| Action | Detail |
|--------|--------|
| Fixed | `Foroozmehr2016` DOI → `10.1016/j.matdes.2015.10.002` |
| Replaced | `DePond2020` → `Heigel2020` (IMMI melt-pool length/cooling) |
| Corrected | `Nath2020` → `@inproceedings{Nath2017}` SFF (no false DOI) |
| Added DOIs | `Rosenthal1946`, `Mills2002` |
| Narrative cites | `Trapp2017`, `Ye2019`, `Cook2023`, `GonzalezFernandez2012` |
| Removed | Unused `Tempelman2022` |

After that pass: 24 keys, 24 cited, 0 orphans, all DOIs Crossref-matched (Nath2017 correctly has no DOI).
