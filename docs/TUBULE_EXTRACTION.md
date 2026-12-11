# How tubule extraction works (v0.1 to v0.5)

Written 2026-12-11. A plain-language walk-through of the v0.5 tubule extraction pipeline and how it got there, for writing the Methods. Sources: [`membrane.py`](../src/eyespy_spermatogenesis/segmentation/membrane.py) (the code and its default settings in `MembraneConfig`), [OVERVIEW_PROTOTYPE.md](OVERVIEW_PROTOTYPE.md) (version history and review results), [SEPARATION_FAILURE_ANALYSIS.md](history/SEPARATION_FAILURE_ANALYSIS.md) (why v0.1 failed), [DECISIONS.md](DECISIONS.md) (decisions 018 and 020).

## The core idea

Tubules in a testis section are packed edge to edge, so you cannot find them by separating "tissue" from "background": almost all the tissue is one connected blob. Instead, v0.5 finds the **boundaries**. Every tubule is wrapped in a basement membrane that stains PAS-positive and shows up as a thin magenta line. The pipeline maps that line network and treats each region enclosed by it as one tubule candidate.

All settings are in **overview pixels** (one overview pixel = 8×8 native pixels). No µm/pixel is assumed. Many thresholds are ratios to the **section's median region size**, so they adapt to each section.

## Step by step (v0.5)

1. **Make a small overview.** The whole-section TIFF is shrunk 8× by area-averaging (each overview pixel is the mean of an 8×8 block), read one storage segment at a time so the full image is never loaded into memory.
2. **Find the tissue.** Smooth the image's darkness (Gaussian, σ = 4 px), threshold it automatically (Otsu), open it (disk radius 8 px), fill holes, and drop pieces smaller than 5% of the largest. This only outlines the section; it is never used to separate tubules.
3. **Map the membranes.** Compute a magenta-versus-green contrast, `(R + B)/2 − G`, then run a **Sato ridge filter** (scales σ = 1, 1.5, 2 px), which highlights thin bright lines. Pixels above an automatic (Otsu) threshold inside the tissue are "membrane". This colour feature is a simple display-based measure, not calibrated stain separation.
4. **Place one seed per tubule and flood.** For every tissue pixel, measure its distance to the nearest membrane. Seeds go at local maxima of that distance (at least 22 px apart and at least 6 px from any membrane), i.e. at tubule centres. A **watershed** then grows each seed outward over the membrane map until regions meet at the membranes.
5. **Merge regions with no real wall between them.** If two neighbours share a border of at least 8 px whose average membrane strength is below 0.5 (relative to the section's median membrane strength), they are merged.
6. **Re-split regions that are too big.** A region over 2.5× the median area probably holds several lightly stained tubules. It is re-seeded and re-flooded using a membrane threshold computed inside that region only.
7. **Merge enclosed regions.** A region whose only neighbour is one other region (e.g. a lumen ringed off by stained sperm tails) is merged into it.
8. **Absorb fragments** (added in v0.3). A region under 0.15× the median area, or under 0.6× when one larger neighbour holds at least half its border, is merged into that neighbour.
9. **Split regions with two lumens** (v0.3). In regions at least 1.3× the median, bright lumen patches are found. If two lumen groups are separated by at least 0.35 median diameters of solid tissue, the region is re-flooded from the lumens. The split is kept only if each piece is at least 0.5× the median. This catches two tubules whose shared wall is too faint to see.
10. **Reject capsule strips** (v0.3). Remove regions whose bounding box is longer than 6 median diameters (thin strips along the section edge).
11. **Trim outlines** (v0.4). Remove unstained patches that touch the outline and lie mostly outside the region's stained convex hull, then smooth the outline with a morphological opening (disk of 0.2× the median radius) to cut spikes into gaps and debris. Keep only the largest piece.
12. **Check for faint walls at higher resolution** (v0.4). Regions at least 1.3× the median area, or with solidity below 0.85, are re-read from the original pixels at 2× native (4 px per overview pixel). The membrane map and watershed are repeated there. Pieces stay separate only if the membrane on their shared border is at least **0.9×** as strong as the region's own outer wall (0.75 in v0.4). Pieces under 0.5× median, or with less than 30% of their outline on the region's outer edge, are folded back.
13. **Re-join wrapped pieces** (v0.5). Two neighbours are merged when their shared border is at least 40% of the smaller one's outline, their union is compact (solidity ≥ 0.88), and the union is at most 2.2× the median area. This fixes tubules cut along the PAS-positive acrosome ring inside the epithelium.
14. **Flag doubtful candidates.** Flags: area below 0.25× or above 2.5× the median, solidity below 0.87, minor/major axis ratio below 0.4, at least 20% of the outline on the section edge, or touching the image border. Unflagged candidates are `crop_recommended`; flagged ones are kept but need a look.
15. **Export crops.** For each candidate, a square of **original native pixels** centred on the tubule and just containing its whole outline plus 5%, a seed mask (the overview outline projected onto the crop), and a manifest entry with source coordinates, quality measures, flags and provenance.

## What changed from v0.1 to v0.5

| Version | Main change | Held-out click review (unflagged crops showing one tubule) |
| --- | --- | --- |
| v0.1 | Threshold tissue darkness, fill holes, distance-based watershed on the mask. Failed: 98.8–99.8% of foreground was one connected piece, so a section became a few giant regions (31 on the README example). | none |
| v0.2 | Switch to the membrane network: steps 2–7 and flags (solidity < 0.8, axis ratio < 0.5). Crops 1.15× the longest side. | 87% (272/311), sections used later for tuning |
| v0.3 | Fragment absorption, two-lumen split, strip rejection, stricter edge flag, tighter crops (+5%). | 93% (336/360), sections 07–09 |
| v0.4 | Outline trimming, faint-wall check at 2× native (wall ratio 0.75), flags retuned (solidity 0.87, axis 0.4). Merges almost disappeared; main error became one tubule cut in two. | 89% (258/290), sections 10–11 |
| v0.5 | Re-join wrapped pieces; wall ratio raised to 0.9. Replay of earlier verdicts: 29 of 81 cut tubules re-joined, no good tubules broken. | not yet reviewed fresh |

Each version's settings were tuned on the previous review's sections, and the next review used new sections, so each figure is on sections the method had not been tuned on. v0.5 on all 13 sections: 3,734 candidates, 3,245 crop-recommended, about 21–26 s per section.

**How quality was measured:** the owner reviewed one crop per candidate in a click-review page and gave a verdict (good, merged, split/partial, edge, not a tubule, unsure, outline spills). Missed tubules (recall) were not measured.

## Stage classes

The staging taxonomy has **11 classes: I, II–III, IV, V, VI, VII, VIII, IX, X, XI, XII**, plus a non-stage label "Can't stage / bad crop" (decision 020, 6 Nov 2026). The only merge is **stages II and III into one class**, and the decision records it as always one class but gives no reason. SATINN predicts II and III separately, so its two outputs were summed. Only `crop_recommended` tubules are staged.
