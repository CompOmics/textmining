# Outline: last Results section (LLM as a judge)

Placement: last Results section. Figure 6 is `figures/judge_main` (panels a–d); Supplementary
Figure 5 is `figures/judge_supp`. Numbers are from `README.md` and
`results/summary.csv`. All rates are verifiable accuracy: not-in-text values
are left out of the denominator, as in the judge's own report.

Terms, as in the figures: "community SDRF" (not "reference" or "ground
truth"), "not supported by text" (the judge's HALLUCINATED), "wrong value"
(NO_MATCH).

The structure follows the other Results sections:

- a claim as the heading;
- one paragraph that ties back to an earlier result and states the question;
- result paragraphs, each with one point, numbers inline and "(Fig. 6a)" references;
- a closing "therefore" sentence that hands over to the Discussion.

---

## Heading (pick one)

1. **Judged against the text, HAMLET is as well supported as the community annotation** (recommended)
2. Scored against the source text, HAMLET matches the community SDRFs
3. An independent judge confirms HAMLET's annotations against the manuscript

## Paragraph 1: why a second yardstick

**Purpose.** Connect to Fig. 1 and to the Discussion's call for references
independent of a single human reading. State the question.

- Fig. 1: experts agree at mean kappa 0.41, so the community SDRF that F1 is
  scored against is one reasonable annotation among several.
  - A value can be missed by F1 yet be correct, or match the SDRF yet not be
    stated in the text.
- Question: are HAMLET's values supported by what the authors wrote, and how
  does that compare with the community SDRF when both are held to the same
  standard?
- Approach, in one sentence each:
  - an LLM judge (Gemma 4 31B, G-Eval) reads the abstract and methods;
  - it rates every value of both annotations with the same prompt as correct,
    partial, type mismatch, wrong value or not supported by text;
  - 137 datasets.
- Note that the judge sees only the text, while the curators of the community
  SDRFs also had sample sheets, raw files and PRIDE metadata.
  - "Not supported by text" therefore means "not recoverable from the text",
    not "invented". Say this here, before any numbers.

> Draft opener: *The benchmark in Fig. 3 scores HAMLET against a single
> community SDRF, and Fig. 1 shows that such a reference is one reasonable
> annotation among several. We therefore asked a different question: is each
> value supported by the manuscript itself?*

## Paragraph 2: overall result (Fig. 6a)

**Purpose.** The headline number, then the per-dataset check that it is not
driven by a few datasets.

- All annotations each source made, per (dataset, field) unit: correct 81%
  for HAMLET (3,473 units) vs 75% for the community SDRF (2,411 units).
- Not supported by text: 4% vs 10%.
- Per dataset (not in the figure, text only): HAMLET is higher in 88 of 137
  datasets; medians 81% vs 77%; Wilcoxon p = 9 × 10⁻⁶.
- Held-out test set alone (30 datasets): 79% vs 77%.
  - Report this as well, because the 107 training datasets were used to tune
    HAMLET's prompts (train alone: 81% vs 74%). See open point 2.

## Paragraph 3: like for like (Fig. 6b)

**Purpose.** Remove the coverage difference: compare only the units both
sources annotate. Break down by agent category, as in Figs. 3b and 4d.

- 1,433 shared units: 82% (HAMLET) vs 80% (community SDRF).

  | Category | HAMLET | Community SDRF |
  |---|---|---|
  | Biological | 86% | 76% |
  | Technical | 82% | 87% |
  | Experimental design | 73% | 72% |

- The technical deficit is mostly one field, PTM: a format difference, not a
  reading error. Forward-reference Supp. Fig. 5.
- Experimental design is the lowest category for both sources. This is a
  fourth independent analysis that singles out the category, after human
  agreement (Fig. 1), acceptance tiers (Fig. 3c) and manuscript-versus-PRIDE
  agreement (Fig. 4).
  - It is worth one sentence because the Discussion builds on exactly this
    convergence.

## Paragraph 4: who annotates what (Fig. 6c, d)

**Purpose.** The two annotations cover different ground. Show what each one
adds, and that what only the community SDRF adds is largely what the text
does not contain.

- Shared: 1,433 units (82% / 80%).
- HAMLET only: 2,040 units at 80%, i.e. as well supported as the shared ones.
  - By category: technical 850 (89%), experimental design 755 (72%),
    biological 435 (76%).
- Community SDRF only: 978 units.
  - 669 are in columns with no HAMLET field (74%).
  - 309 are fields HAMLET left empty (46% correct, 33% not supported by
    text). These are mainly:
    - sample-sheet values: technical and biological replicate;
    - per-donor sex, age and ethnicity, nearly all not in text;
    - technical values the text does not state: PTM, instrument,
      fragmentation, cleavage agent; 82–100% not supported.
- Interpretation: where HAMLET is silent, the text is mostly silent too.
  - HAMLET's rule to record unknown rather than default (Fig. 2) holds up
    under an independent check.
  - What the community SDRF adds there comes from sources outside the
    manuscript. This links to the "cannot recover what never was" paragraph
    in the Discussion.

## Paragraph 5: where the two disagree, entity by entity (Supp. Fig. 5)

**Purpose.** Show that the remaining differences are concentrated and mostly
definitional. One or two sentences per case; no new claims.

- Factor value (correct −51, wrong value +85 points for HAMLET): a definition
  difference.
  - HAMLET names the variable (e.g. "disease state"); the SDRF wants its
    level per run.
- PTM (correct −39, partial +42): a format difference.
  - HAMLET does not record fixed/variable status, so the SDRF conversion has
    to guess `MT=`.
- Material type (correct +49) and biological replicate (correct +34): HAMLET
  ahead.
- Age (wrong value +47, not supported −29): HAMLET reports the stated cohort
  range, the SDRF per-donor values.
  - **Check this wording against examples before using it.**

> Closing sentence (paper style): *HAMLET's annotations are therefore at least
> as well supported by the manuscript as the community annotation where both
> annotate, and where they differ, the difference lies mostly in information
> the text never contained or in how a field is defined, not in misreading.*

---

## Figure 6 legend (draft)

**Figure 6. Judged against the manuscript text, HAMLET's annotations are as
well supported as the community SDRFs.** 137 datasets (107 train, 30 test);
the HAMLET extraction and the community SDRF are both judged against the
abstract and methods by an LLM judge (Gemma 4 31B) with the same prompt. The
unit is a (dataset, field) pair; shares are of verifiable values (values
judged not in text are excluded; see Methods).

- **(a)** Verdicts over all annotations each source made: community SDRF,
  2,411 units; HAMLET, 3,473 units.
- **(b)** Verdicts over the 1,433 units both sources annotate, per agent
  category and over all fields.
- **(c)** Units annotated by both sources, by HAMLET only, or by the
  community SDRF only, the last split into columns outside the HAMLET schema
  (hatched) and fields HAMLET left empty. Labels give the number of units and
  the share correct.
- **(d)** The same per agent category: the community SDRF to the left, HAMLET
  to the right.

## Supplementary Figure 5 legend (draft)

**Supplementary Figure 5. Verdict differences per entity.** HAMLET's share of
each verdict minus the community SDRF's, in percentage points, over the units
both sources annotate. Orange: more often in HAMLET; blue: more often in the
community SDRF; colour capped at ±60 points, numbers exact.

- Columns are the 28 entities both sources annotate in at least 8 datasets,
  grouped by agent and ordered by mean share correct; (n) is the number of
  datasets.
- † marks a format or definition difference rather than an extraction error:
  PTM (fixed/variable status) and factor value (variable name versus level
  per run).

## Methods subsection: "LLM-as-a-judge evaluation"

In the style of "Benchmark ground truth and matching": one dense paragraph,
definitions and thresholds only.

- **Inputs:**
  - the 137 datasets of the benchmark (107 train, 30 test);
  - HAMLET's raw extractions (before normalization), converted to SDRF;
  - the community SDRF files;
  - the judge reads the same abstract and methods text HAMLET used.
- **Judge:**
  - Gemma 4 31B via OpenRouter, DeepEval G-Eval, one prompt for both sources;
  - one judgement per distinct value of a column;
  - run-level columns (replicates, fraction, factor value) judged as one
    run-to-value mapping.
- **Verdicts:** correct, partial, type mismatch, wrong value, not supported
  by text.
- **Not in text:** after judging, a fixed rule relabels a value as not in
  text when it is probably per-sample information from a source the judge
  does not see:
  - a sample-sheet column with ≥ 5 distinct unsupported values, or both
    sexes;
  - donor attributes on cell-line rows;
  - age or BMI within a range the paper prints.
  - Never applied to technical or run columns.
  - It relabelled 1,003 community SDRF values and 1 HAMLET value.
  - These values are kept in the SDRF but not scored.
- **Unit and statistics:**
  - Unit: (dataset, field), with SDRF column names mapped onto the 38 HAMLET
    fields; other columns are "outside the HAMLET schema".
  - Per unit: the share of verifiable values per verdict; reported shares are
    means over units.
  - Counts come from the per-value review table, so type mismatches are
    counted once.
  - Per-dataset comparison: Wilcoxon signed-rank test.
- **Reproducibility:** two judge sessions on identical input disagree on 4.9%
  of 3,724 values, in both directions; share correct moves 77.0 → 77.1%.

## Discussion hook (optional, one or two sentences)

The paragraph "That conclusion should be read against the ceiling…" ends by
calling for references independent of human reading. The judge is a first
such reference for text support: it moves the comparison from "agrees with
one curator" to "supported by the text". Note the limit here: the judge is
itself a language model (see open point 1).

---

## Open points before writing

1. **The judge is not validated against people.**
   - It is a language model, and Fig. 1 argues that models share biases a
     model-only comparison cannot reveal. Gemma 4 31B is also one of the
     ablation models.
   - Either validate it on a curator-labelled stratified sample (all "not
     supported", a sample of the rest, both sources), or state this limit
     explicitly in paragraph 1 or the Discussion.
2. **Train and test are pooled.**
   - HAMLET's prompts were tuned on the train set against the SDRF, not
     against the judge. The gap is still larger on train (81 vs 74%) than on
     test (79 vs 77%).
   - Decide: pooled in the figure with test-only numbers in the text (as
     outlined), or test-only throughout.
3. **The not-in-text rule fires almost only on the community SDRF** (1,003
   vs 1 values).
   - That is by design: it only acts on many distinct per-sample values.
   - Still, a reviewer may read it as favouring HAMLET's denominator. One
     sentence in Methods, stating that without the rule the community SDRF
     would score lower, not higher, would pre-empt this. **Check the number
     before claiming it.**
4. **Normalization:** the judge scores the raw extractions. Normalization
   changed 225 values and slightly lowered the share correct (about −0.5 to
   −1 points). Leave it out of the main text, or add one Methods sentence.
5. **The age interpretation in paragraph 5** needs checking against a few
   examples.
