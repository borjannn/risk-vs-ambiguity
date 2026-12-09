# Paper (LaTeX, for Overleaf)

| File | What it is |
|---|---|
| `main.tex` | Entry point. Title, authors, packages, the `\pending{}` macro, and one `\input` per section. |
| `sections/introduction.tex` | Introduction, with the findings list. |
| `sections/related_work.tex` | The Related Work section: about 1,150 words, 2 pages, no subsections. |
| `sections/methods.tex` | Methods: stimuli, models, problem sets, representations, causal tests, pre-registration, power. |
| `sections/results_behavior.tex` | Results, part 1: behavior and the Ellsberg set. |
| `sections/results_mechanism.tex` | Results, part 2: pre-registered scorecard, direction, causal tests, H3D, H3B. |
| `sections/discussion.tex` | Discussion (partial: the human comparison is pending). |
| `sections/limitations.tex` | Limitations. |
| `references.bib` | 83 entries. The section cites 43 of them; the rest are kept for later sections (Methods, Limitations). Only cited entries appear in the PDF. |
| `overleaf_upload.zip` | `main.tex`, `references.bib` and every section, ready for Overleaf. |
| `plan_extract.md` | The parts of the general plan CSV that apply to our topic (notes, not part of the paper). |

## Putting it on Overleaf

- **New project:** Overleaf → *New Project* → *Upload Project* → choose `overleaf_upload.zip`. The compiler is pdfLaTeX (the default), and `main.tex` is the main document.
- **Existing project:** upload `sections/related_work.tex` and `references.bib` (or append the entries to your own `.bib`), then add `\input{sections/related_work}` where the section goes. The section uses natbib commands (`\citet`, `\citep`), so the preamble needs natbib. If your template uses biblatex instead, replace `\citet` with `\textcite` and `\citep` with `\parencite`.

## Pending text

Text marked `\pending{...}` prints in red. It waits on the human target and H3C (the pre-registration amendment) or on Gemma's logit-scale rerun. Search for `\pending` before submitting.

## Citation style

Citations are numeric, `[1]`, `[2]`, `[3–5]`, numbered in the order they first appear. This is set by two lines in `main.tex`:

```latex
\usepackage[numbers,square,sort&compress]{natbib}
\bibliographystyle{unsrtnat}
```

`\citep{key}` prints `[7]`, and `\citet{key}` prints `Ellsberg [3]`, for sentences that start with the author. To go back to author-year, `(Ellsberg, 1961)`, use `\usepackage[round,authoryear]{natbib}` and `\bibliographystyle{plainnat}`. The section text works in both styles.

It compiles locally with pdfLaTeX + BibTeX with no warnings and no undefined citations.

## How the section is organised

One paragraph per topic, in this order: risk vs. ambiguity and the two accounts we test (H3A, H3B) · how the human effect depends on design (H3C) · the same question in the human brain · choices13k, CPC18 and BEAST · LLMs as models of human risky choice, and the gap · uncertainty inside LLMs (H3B probe, H3D) · methods and the closest work (Zhu, Yan & Griffiths) · a two-sentence summary.

## What was checked, and how

- **Read in the full text:** Voorhoeve et al. (2016), including the source of the 66% / 27% figures (their footnote 6, citing Chew et al. 2013, Table 1); the BEAST rule for ambiguous options (CPC15 baseline description, equation 4: an average of the uniform-probability EV and the other option's EV, shifted toward the worst outcome by an ambiguity weight with upper bound .07); Zhu, Yan & Griffiths (2026); Tak et al. (2026); Wang et al. (2025).
- **Checked against the abstract or the publisher record:** Centaur (arXiv version), Xie & Zhu (2025), Thomas et al. (2024), Ert & Trautmann (2014), Kocher et al. (2018), Plonsky et al. (2025), Liu et al. (2025), Zhu et al. (2025, 2026), Ahdritz et al. (2024), Belém et al. (2024), Kumaran et al. (2026), Binz & Schulz (2023).
- **Classic references** (Ellsberg, Savage, Gilboa & Schmeidler, Fox & Tversky, Halevy, Hsu et al., Levy et al., the interpretability method papers) are cited only for their well-known main results.

## Worth a second look before submission

- `binz2025foundation`, `kadavath2022language` and `wollschlager2025geometry` list the first author plus "and others". Fill in the full author lists if the venue requires them.
- `thomas2024modelling` has no page numbers (volume 8, issue 4); add them from the journal page.
- `chew2013recognize` is the NUS working paper as cited by Voorhoeve et al. We cite it only for the 66% / 27% averages.
- The section mentions our own counts (2,513 ambiguous problems in choices13k, 40 games in CPC18). If the Introduction or Data section already gives them, cut one of the two.

## Corrections to the general plan found while writing

- **The 66% / 27% figures are now traced:** Chew, Ratchford & Sagi (2013, Table 1), reported in Voorhoeve et al. (2016), footnote 6. They are shares of ambiguity-averse *responses* in urn experiments, not a choice-rate gap.
- **"Trautmann & Van der Kuijlen (2016)"** in the plan is how Voorhoeve et al. cite the handbook chapter by Trautmann & van de Kuilen (Wiley Blackwell Handbook of Judgment and Decision Making, pp. 89–116). The `.bib` uses the correct spelling.
- **Zhu, Yan & Griffiths** has a peer-reviewed version in the CogSci proceedings, vol. 48 (2026), and **CPC18** is now published as Plonsky et al. (2025), *Nature Human Behaviour* 9:2271–2284. The `.bib` cites both published versions.
