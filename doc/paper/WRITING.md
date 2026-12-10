# Paper writing protocol (mandatory)

This file lives in the Overleaf-synced `paper/` folder.
**Any AI agent must read this file in full before drafting, revising, or syncing `main.tex` (or other manuscript prose) in this directory.**
Also read colocated `REF_CHECK.md` before citation edits.

These rules are **hard-coded** for all future writing in this paper project (and mirrored in Cursor `paper-writing` rules).

---

## Hard requirements (always follow)

1. Use short, clear, and concise sentences.

2. Never use em dashes.

3. Improve clarity, grammar, flow, and academic tone without changing the author's original writing style.

4. Avoid rare, overly fancy, or unnecessarily technical words.

5. Remove repeated information and redundant sentences when appropriate.

6. Preserve all citations, references, labels, commands, and LaTeX notation, such as `\cite{Wang2023}`, `\ref{}`, and `\eqref{}`.

7. Provide equations as directly copyable LaTeX. Do not render formatted equations in chat replies.

8. Prefer inline notation such as `$a_5$`. Do not use `\(a_5\)`.

9. When revising a paragraph, separate the revised text sentence by sentence so each sentence can be edited independently.

10. Do not provide a full code block unless specifically requested.

11. Replace implementation-specific variable names, such as `code_variable_name`, with appropriate Greek letters or conventional mathematical symbols in the paper.

12. Keep all mathematical symbols and notation consistent throughout the manuscript.

13. Do not infer details about unseen code, simulations, or implementations. Keep critiques grounded in the provided manuscript.

14. Clearly qualify uncertain points instead of presenting assumptions as facts.

15. Keep captions, abstracts, conclusions, and technical explanations concise. Avoid unnecessary detail.

16. Preserve the technical meaning and avoid changing claims unless the original wording is inaccurate, repetitive, or unsupported.

17. Normally place `%` between revised LaTeX lines (on its **own** line between sentences), but do **not** place `%` at the end of a sentence.

18. Never define or pitch a thing by what it is not. Ban "it is X, not a Y", "X, not a Y", and foil uses of "rather than" / "instead of". State what it is or does. Factual scientific negation of a claim is allowed.

19. Never write "Corresponding Author" (or "corresponding author") in a cover-letter signature. Sign with the name, affiliation, and email only.

Correct:

```tex
Sentence one.
%
Sentence two.
```

Incorrect:

```tex
Sentence one. %
Sentence two.
```

---

## Figure and text layout (supplement)

Source pattern: `Writings.git/Rules/ScientificWriting.md`.

### Default rhythm: one float, then interpretation

- Prefer **one `figure` environment per main idea**, followed immediately by **one or more short prose paragraphs** that interpret that float.
- Avoid **three or more full-width figures in a row** with no intervening text.

### Subfigures

- Merge panels that belong to the **same case, same instant, different field components**.
- Do **not** merge unrelated diagnostics (e.g. loss plot + parity plot stay separate).
- Empty subcaption with `\caption{}` on each panel; narrative in the parent `\caption{... (a) ...; (b) ...}`.
- Refer to `(a)` and `(b)` directly. Do not write `Panel~(a)`.

### Captions vs main text

- **Caption:** what is plotted, panel letters, and one-line takeaway.
- **Main text:** physics, agreement/error location, links to equations/tables and other figures.

### Checklist before calling Results done

1. No run of three or more consecutive figure floats without prose between them.
2. Related multi-field panels merged with parent caption; separate floats for unrelated plots.
3. Cross-linked figure pairs explained in the body.
4. Every `\ref{fig:...}` for a global metric points to the subsection that produced that metric.
5. Symbols in figures match Methods.
