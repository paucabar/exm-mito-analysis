"""One-off generator for the size-heterogeneity Word glossary -- mirrors
GLOSSARY.md's content in outputs_final/comparison/size_heterogeneity/, same
python-docx pattern as the exm-lysosome-seg project's metrics explainer
(python-docx already available in the `base` conda env, no install needed).
Not part of the regular analysis pipeline -- run once, then the .docx is
the artifact that matters, not this script."""
from pathlib import Path
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH

OUT_DIR = Path("outputs_final/comparison/size_heterogeneity")
OUT_PATH = OUT_DIR / "size_heterogeneity_glossary.docx"

doc = Document()

title = doc.add_heading("Size-heterogeneity measurements — glossary", level=0)

intro = doc.add_paragraph()
intro.add_run(
    "All measurements below are computed per cell, from that cell's own set of "
    "individually segmented mitochondria (volume_um3 per object). They quantify one "
    "specific question: within a cell, is the total mitochondrial volume spread evenly "
    "across many similarly-sized objects, or does it concentrate in a few large ones? "
    "This is a different question from a cell's total mito volume or mean object size "
    "— a cell can have a large or small total volume while still being either evenly "
    "spread or highly concentrated."
)
src = doc.add_paragraph()
src_run = src.add_run("Source: export_size_heterogeneity_comparison.py")
src_run.italic = True

doc.add_heading("Measurements", level=1)

def add_metric(name, body):
    p = doc.add_paragraph()
    r = p.add_run(name)
    r.bold = True
    r.font.size = Pt(11)
    body_p = doc.add_paragraph(body)
    body_p.paragraph_format.space_after = Pt(10)

add_metric(
    "n_objects",
    "Number of individually segmented mitochondria in the cell, after the project's "
    "usual minimum-volume floor. Not a heterogeneity measurement itself, but needed "
    "context: it varies cell-to-cell (99–239 here), and l50_fraction in particular is "
    "defined relative to it."
)

add_metric(
    "gini_volume",
    "The Gini coefficient of the cell's per-object volume_um3 distribution. 0 = every "
    "object the same size (perfectly even). Approaching 1 = a handful of objects hold "
    "nearly all the volume. Scale-invariant (unaffected by a cell's overall size), but "
    "integrates the whole distribution — including the shape of the many small objects "
    "— so it can be diluted by segmentation noise (e.g. extra tiny fragments) that has "
    "nothing to do with the biological pattern of interest."
)

add_metric(
    "top1_volume_fraction",
    "Share of a cell's total mitochondrial volume held by its single largest object. "
    "Already computed elsewhere in the pipeline (compute_network_summary, saved in "
    "each cell's cell_summary.tsv) — reused here for comparison, not recomputed."
)

add_metric(
    "top5_volume_fraction",
    "Share of a cell's total mitochondrial volume held by its 5 largest objects. More "
    "directly targeted at “a few large objects dominate” than Gini, since it only "
    "looks at the top of the distribution and is largely insensitive to the small end. "
    "The fixed count of 5 is somewhat arbitrary — doesn't scale with a cell's own "
    "object count."
)

add_metric(
    "l50_fraction",
    "Fixes that arbitrariness. Borrowed from the genome-assembly N50/L50 contiguity "
    "statistic: L50 is the minimum number of a cell's largest objects whose cumulative "
    "volume reaches ≥50% of that cell's total. Reported here as a fraction of that "
    "cell's own object count (L50 / n_objects), so it's comparable across cells with "
    "different numbers of mitochondria. No tunable top-N to pick — “half the total "
    "mass” is the only threshold, and it isn't arbitrary. Small l50_fraction = a small "
    "fraction of the cell's mitochondria account for half its total volume (the “few "
    "big, many small” pattern); large l50_fraction = volume is spread across most of "
    "the cell's objects."
)

doc.add_heading("Statistics and plots", level=1)
doc.add_paragraph(
    "Each measurement gets an exact cell-level permutation test (Control vs BD, "
    "Control vs BMP4, BD vs BMP4 — the same convention used throughout this project's "
    "comparison/ outputs). n=3 cells per condition, so there are only C(6,3)=20 "
    "possible relabelings per pairwise comparison: the smallest achievable two-sided "
    "p-value is 0.10 (“at floor”), reached when the 3 cells of one condition are "
    "completely separated from the other 3 — this is the strongest signal the test can "
    "report at this sample size, not a weak one, and is marked with a dagger (†) "
    "rather than a star on the plots."
)

doc.add_heading("Result summary (2026-08-19)", level=1)
doc.add_paragraph(
    "BMP4 is the condition where this pattern actually shows up: its 5 largest "
    "mitochondria hold ~42% of total volume on average (vs ~18-21% for Control/BD), "
    "and only ~7% of its objects are needed to reach half its total mass (vs ~14-15% "
    "for Control/BD) — reaching the permutation floor against BD on every measurement, "
    "and against Control on top1/top5/l50 (Gini alone falls just short, p=0.20, "
    "diluted by one BMP4 cell — nbmp_tom20_3 — that is consistently the least extreme "
    "BMP4 cell on every measurement, not a Gini-specific artifact). BD does not show an "
    "intermediate trend toward BMP4's pattern — it stays statistically "
    "indistinguishable from Control on every measurement (p=0.30–0.90)."
)

OUT_DIR.mkdir(parents=True, exist_ok=True)
doc.save(OUT_PATH)
print(f"Saved -> {OUT_PATH}")
