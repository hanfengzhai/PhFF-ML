"""Automated PyMuPDF figure and table layout checks: fonts, overlaps, table sizes, and Appendix labels."""

import argparse
from collections import Counter
from pathlib import Path
import re
import sys

import fitz

ALLOWED_FONT_PREFIXES = (
    "Cmr", "Cmmi", "Cmsy", "Cmex", "Cmb", "LMRoman", "LMMath", "LMMono", "CMR", "CMMI", "CMSY", "CMBX", "CMTT",
)
W_TEX_PT = 6.50 * 72.0  # 468.0 pt (letterpaper with 1 in margins)
FORBIDDEN_TABLE_MACROS = (
    r"\resizebox",
    r"\scalebox",
    r"\footnotesize",
    r"\scriptsize",
    r"\tiny",
    r"\small",
    r"\fontsize",
    r"\rowcolor",
)


def is_valid_mathtext_tier(pt, target_pt, tol_pt):
    """Allow only primary (1.0x), subscript (0.70x), or sub-subscript (0.50x) mathtext tiers."""
    return (
        abs(pt - target_pt) <= tol_pt
        or abs(pt - 0.70 * target_pt) <= tol_pt + 0.10
        or abs(pt - 0.50 * target_pt) <= tol_pt + 0.10
    )


def parse_included_figures(tex_text):
    """Return list of (relative_path, width_fraction) for every \\includegraphics in tex_text."""
    clean_tex = "\n".join(line.split("%")[0] for line in tex_text.splitlines())
    pattern = re.compile(r"\\includegraphics\[width=([0-9.]*)\\(?:linewidth|textwidth)\]\{([^}]+)\}")
    out = []
    for match in pattern.finditer(clean_tex):
        frac = float(match.group(1)) if match.group(1) else 1.0
        out.append((match.group(2), frac))
    return out


def _line_ink_bbox(line):
    """Return ink bounding box of a PyMuPDF text line, clamping oversized Cmsy/Cmex descenders."""
    raw_spans = [sp for sp in line.get("spans", []) if sp["text"].strip()]
    if not raw_spans:
        return None
    non_ext = [sp for sp in raw_spans if not sp["font"].split("+")[-1].startswith(("Cmex", "LMMathExtension"))]
    spans = non_ext if non_ext else raw_spans
    dx, dy = line.get("dir", (1.0, 0.0))
    horiz = abs(dx) >= abs(dy)
    xs0, ys0, xs1, ys1 = [], [], [], []
    for sp in spans:
        x0, y0, x1, y1 = sp["bbox"]
        fname = sp["font"].split("+")[-1]
        if fname.startswith(("Cmsy", "CMSY", "Cmex", "LMMathExtension")):
            cap = 1.05 * sp["size"]
            if horiz:
                y1 = min(y1, y0 + cap)
            else:
                x1 = min(x1, x0 + cap)
        xs0.append(x0)
        ys0.append(y0)
        xs1.append(x1)
        ys1.append(y1)
    return min(xs0), min(ys0), max(xs1), max(ys1)


def check_page_geometry(page, scale=1.0, edge_tol_pt=0.5, pad_pt=0.15):
    """Detect text-to-text overlaps (including corner tick and multi-line label touches) and PDF edge clips."""
    edge_clips = []
    overlaps = []
    line_items = []
    rect = page.rect

    for b_idx, blk in enumerate(page.get_text("dict")["blocks"]):
        for l_idx, line in enumerate(blk.get("lines", [])):
            spans = [sp for sp in line.get("spans", []) if sp["text"].strip()]
            if not spans:
                continue
            fonts = [sp["font"].split("+")[-1] for sp in spans]
            if all(fn.startswith(("Cmex", "LMMathExtension")) for fn in fonts):
                continue
            txt = "".join(sp["text"] for sp in line.get("spans", [])).strip()
            bbox = _line_ink_bbox(line)
            if bbox is None:
                continue
            x0, y0, x1, y1 = bbox
            if (
                x0 < -edge_tol_pt
                or y0 < -edge_tol_pt
                or x1 > rect.width + edge_tol_pt
                or y1 > rect.height + edge_tol_pt
            ):
                edge_clips.append((txt[:24], (round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1))))
            max_sz = max(sp["size"] * scale for sp in spans)
            line_items.append((b_idx, l_idx, (x0, y0, x1, y1), txt, max_sz, line.get("dir", (1.0, 0.0))))

    for i in range(len(line_items)):
        _, _, (ax0, ay0, ax1, ay1), txta, sza, dira = line_items[i]
        ap0, aq0, ap1, aq1 = ax0 + pad_pt, ay0 + pad_pt, ax1 - pad_pt, ay1 - pad_pt
        if ap1 <= ap0 or aq1 <= aq0:
            continue
        area_a = (ap1 - ap0) * (aq1 - aq0)
        for j in range(i + 1, len(line_items)):
            _, _, (bx0, by0, bx1, by1), txtb, szb, dirb = line_items[j]
            bp0, bq0, bp1, bq1 = bx0 + pad_pt, by0 + pad_pt, bx1 - pad_pt, by1 - pad_pt
            if bp1 <= bp0 or bq1 <= bq0:
                continue
            iw = min(ap1, bp1) - max(ap0, bp0)
            ih = min(aq1, bq1) - max(aq0, bq0)
            if iw * scale <= 0.25 or ih * scale <= 0.25:
                continue
            same_dir = abs(dira[0] - dirb[0]) < 0.2 and abs(dira[1] - dirb[1]) < 0.2
            small_script = min(sza, szb) < 0.80 * max(sza, szb) and min(len(txta), len(txtb)) <= 4
            if same_dir and small_script:
                continue
            area_b = (bp1 - bp0) * (bq1 - bq0)
            overlap_frac = (iw * ih) / max(min(area_a, area_b), 1e-6)
            if overlap_frac > 0.02:
                overlaps.append((txta[:20], txtb[:20], round(overlap_frac, 2)))

    return edge_clips, overlaps


def check_single_figure(fpath, frac, target_pt, tol_pt):
    """Check font family, rendered font size, overlaps, and edge clips for one vector PDF figure."""
    doc = fitz.open(fpath)
    page = doc[0]
    scale = (W_TEX_PT * frac) / page.rect.width
    fonts = Counter()
    sizes = Counter()
    bad_fonts = set()
    bad_spans = []

    for blk in page.get_text("dict")["blocks"]:
        for line in blk.get("lines", []):
            for sp in line.get("spans", []):
                txt = sp["text"].strip()
                if not txt:
                    continue
                fname = sp["font"].split("+")[-1]
                pt = round(sp["size"] * scale, 2)
                fonts[fname] += len(txt)
                if not any(fname.startswith(p) for p in ALLOWED_FONT_PREFIXES):
                    bad_fonts.add(fname)
                if fname.startswith(("Cmex", "LMMathExtension")):
                    continue
                sizes[pt] += len(txt)
                if not is_valid_mathtext_tier(pt, target_pt, tol_pt):
                    bad_spans.append((pt, fname, txt[:24]))
                elif pt < target_pt - tol_pt:
                    is_roman = fname.startswith(("Cmr", "LMRoman", "CMR", "Cmb", "CMBX"))
                    if is_roman and (" " in txt or len(txt) >= 5):
                        bad_spans.append((pt, fname, txt[:24]))
                    elif not is_roman and len(txt.replace(" ", "")) >= 5:
                        bad_spans.append((pt, fname, txt[:24]))

    edge_clips, overlaps = check_page_geometry(page, scale=scale)
    primary_pt = sizes.most_common(1)[0][0] if sizes else 0.0
    errs = []
    if bad_fonts:
        errs.append(f"forbidden font(s) {sorted(bad_fonts)}")
    if abs(primary_pt - target_pt) > tol_pt:
        errs.append(f"primary={primary_pt:.2f} pt != {target_pt:.2f}+/-{tol_pt:.2f} pt")
    if bad_spans:
        errs.append(f"off-size/shrunk text spans {bad_spans[:6]}")
    if edge_clips:
        errs.append(f"edge clip(s) {edge_clips[:4]}")
    if overlaps:
        errs.append(f"text overlap(s) {overlaps[:4]}")
    doc.close()
    return primary_pt, sorted(sizes.keys()), fonts.most_common(2), errs


def check_tables_and_appendix_tex(tex_text):
    """Check TeX source for forbidden table-shrinking macros and Appendix float numbering."""
    clean_tex = "\n".join(line.split("%")[0] for line in tex_text.splitlines())
    issues = []

    table_blocks = re.findall(r"\\begin\{table\*?\}(.*?)\\end\{table\*?\}", clean_tex, flags=re.DOTALL)
    for idx, blk in enumerate(table_blocks, start=1):
        for macro in FORBIDDEN_TABLE_MACROS:
            if re.search(re.escape(macro) + r"(?![A-Za-z])", blk):
                issues.append(f"Table #{idx} uses forbidden sizing/shading macro '{macro}'")

    if r"\appendix" in clean_tex:
        after_app = clean_tex.split(r"\appendix", 1)[1]
        has_fig_counter = (
            r"\counterwithin{figure}{section}" in after_app
            or r"\renewcommand{\thefigure}{\thesection.\arabic{figure}}" in after_app
        )
        has_tab_counter = (
            r"\counterwithin{table}{section}" in after_app
            or r"\renewcommand{\thetable}{\thesection.\arabic{table}}" in after_app
        )
        if not has_fig_counter:
            issues.append("Missing section-prefixed Appendix figure counter after \\appendix")
        if not has_tab_counter:
            issues.append("Missing section-prefixed Appendix table counter after \\appendix")
    return issues


def check_compiled_pdf_tables(pdf_path, body_tol_pt=0.5, expect_tables=0):
    """Verify every Table caption (main + Appendix) renders at main-body font size in compiled PDF."""
    doc = fitz.open(pdf_path)
    body_sizes = Counter()
    table_captions = []

    for p_idx, page in enumerate(doc):
        for blk in page.get_text("dict")["blocks"]:
            for line in blk.get("lines", []):
                non_empty = [sp for sp in line.get("spans", []) if sp["text"].strip()]
                if not non_empty:
                    continue
                line_txt = "".join(sp["text"] for sp in line.get("spans", [])).strip()
                dom_pt = round(max(sp["size"] for sp in non_empty), 2)
                if len(line_txt) >= 40:
                    body_sizes[dom_pt] += len(line_txt)
                match = re.match(r"^(Table\s+(?:[A-Z]\.)?\d+:)", line_txt)
                if match:
                    table_captions.append((p_idx + 1, match.group(1), dom_pt))

    body_pt = body_sizes.most_common(1)[0][0] if body_sizes else 10.0
    issues = []
    if expect_tables > 0 and len(table_captions) < expect_tables:
        issues.append(f"Expected at least {expect_tables} tables from TeX but detected only {len(table_captions)} in PDF")
    for pno, tag, cap_pt in table_captions:
        if abs(cap_pt - body_pt) > body_tol_pt:
            issues.append(f"Page {pno} {tag} caption renders at {cap_pt:.2f} pt != body {body_pt:.2f} pt")
    doc.close()
    return body_pt, table_captions, issues


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hard-fail layout check for figures, overlaps, tables, and Appendix labels.")
    parser.add_argument("--tex", default=None, help="Path to main .tex file")
    parser.add_argument("--pdf", default=None, help="Optional path to compiled .pdf for table & Appendix checks")
    parser.add_argument("--figures-dir", default=None, help="Optional directory of standalone vector figure PDFs to audit")
    parser.add_argument("--target-pt", type=float, default=8.50)
    parser.add_argument("--tol-pt", type=float, default=0.15)
    args = parser.parse_args()

    if not args.tex and not args.figures_dir:
        parser.error("Provide either --tex or --figures-dir.")

    failures = []
    figs = []

    if args.figures_dir:
        fig_dir = Path(args.figures_dir).resolve()
        width_overrides = {"domain_overview.pdf": 0.82}
        pdf_files = sorted(fig_dir.glob("*.pdf"))
        if not pdf_files:
            print("ERROR: No PDF figures found in", fig_dir)
            sys.exit(1)
        for fpath in pdf_files:
            frac = width_overrides.get(fpath.name, 1.0)
            figs.append((fpath.name, frac))
            primary_pt, all_pts, top_fonts, errs = check_single_figure(fpath, frac, args.target_pt, args.tol_pt)
            status = "FAIL" if errs else "PASS"
            for err in errs:
                failures.append(f"{fpath.name}: {err}")
            print(f"[{status}] {fpath.name:36s} (w={frac:.2f}\\lw) | primary={primary_pt:.2f}pt | all_pts={all_pts} | fonts={top_fonts}")

    if args.tex:
        tex_path = Path(args.tex).resolve()
        tex_text = tex_path.read_text(encoding="utf-8")
        root = tex_path.parent
        tex_figs = parse_included_figures(tex_text)
        if not tex_figs:
            print("ERROR: No \\includegraphics found in", tex_path)
            sys.exit(1)
        figs.extend(tex_figs)
        for rel, frac in tex_figs:
            fpath = root / rel
            if not fpath.exists():
                failures.append(f"{rel}: file not found")
                continue
            if fpath.suffix.lower() != ".pdf":
                failures.append(f"{rel}: not a vector PDF")
                continue
            primary_pt, all_pts, top_fonts, errs = check_single_figure(fpath, frac, args.target_pt, args.tol_pt)
            status = "FAIL" if errs else "PASS"
            for err in errs:
                failures.append(f"{rel}: {err}")
            print(f"[{status}] {rel:36s} (w={frac:.2f}\\lw) | primary={primary_pt:.2f}pt | all_pts={all_pts} | fonts={top_fonts}")

        tex_issues = check_tables_and_appendix_tex(tex_text)
        for issue in tex_issues:
            failures.append(f"TeX check: {issue}")
        print(f"[{'FAIL' if tex_issues else 'PASS'}] TeX table-sizing & Appendix counter check ({len(tex_issues)} issues)")

        if args.pdf:
            clean_tex = "\n".join(line.split("%")[0] for line in tex_text.splitlines())
            n_tex_tables = len(re.findall(r"\\begin\{table\*?\}", clean_tex))
            body_pt, captions, pdf_issues = check_compiled_pdf_tables(
                Path(args.pdf).resolve(), expect_tables=n_tex_tables
            )
            for issue in pdf_issues:
                failures.append(f"PDF table check: {issue}")
            tags = [tag for _, tag, _ in captions]
            print(f"[{'FAIL' if pdf_issues else 'PASS'}] Compiled PDF tables ({len(captions)}/{n_tex_tables} tables vs body={body_pt:.2f}pt): {tags}")

    if failures:
        print("\nFIGURE AND TABLE LAYOUT CHECK FAILED:")
        for item in failures:
            print("  -", item)
        sys.exit(1)
    print(f"\nALL {len(figs)} FIGURES AND LAYOUT CHECKS PASSED ({args.target_pt:.2f} +/- {args.tol_pt:.2f} pt, Computer Modern)!")
