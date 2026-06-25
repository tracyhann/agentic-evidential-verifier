# Reporting Design

## Purpose

Package the first experiment into a disciplined result: provenance-corrected evidential fusion controls artificial evidence-mass inflation under controlled dependency stress.

## Minimal Claim

> Naive EDL fusion increases Dirichlet concentration when dependent evidence is duplicated or transformed. Provenance-corrected fusion reduces this evidence-mass inflation, remains sensitive to genuinely independent evidence, and preserves independent conflict under controlled dependency stress tests.

This claim intentionally does not say the first experiment proves full long-horizon trace reasoning.

## Required Figures

| Figure | Message |
| --- | --- |
| Duplicate count vs concentration | Naive EDL inflates; corrected fusion stays stable |
| Independent evidence count vs concentration | Corrected fusion still rewards independent evidence |
| Duplicate support plus rare refute | Corrected fusion preserves independent contradiction |
| Calibration by perturbation | Correction improves dependency-shift behavior |
| Method diagram | Target-centered graph -> local EDL -> oracle communities -> corrected fusion |

## Required Tables

| Table | Contents |
| --- | --- |
| Dataset/stress summary | Counts by base source, split, and perturbation family |
| Baseline access table | Which baselines see provenance, semantic embeddings, source IDs, and oracle labels |
| Main metrics | Copy-invariance, inflation slope, independent slope, conflict preservation, ECE/Brier |
| Ablation table | Naive, source dedup, semantic dedup, provenance-only, oracle correction |
| Failure analysis | Cases where corrected fusion still over- or under-discounts evidence |

## Citation Plan

| Claim in writeup | Supporting citation |
| --- | --- |
| Evidence-grounded verification was formalized by FEVER-style tasks | [FEVER](https://arxiv.org/abs/1803.05355) |
| Real-world evidence sufficiency and conflict require richer evidence paths | [AVeriTeC](https://arxiv.org/abs/2305.13117) |
| EDL represents evidence through Dirichlet concentration | [Sensoy et al.](https://arxiv.org/abs/1806.01768), [Josang](https://link.springer.com/chapter/10.1007/978-3-319-42337-1_4) |
| EDL uncertainty semantics require caution | [Bengs et al.](https://arxiv.org/abs/2203.06102), [Juergens et al.](https://arxiv.org/abs/2402.09056), [Shen et al.](https://arxiv.org/abs/2402.06160) |
| Calibration should be tested under shift | [Ovadia et al.](https://arxiv.org/abs/1906.02530) |
| Citation-like support must survive audit | [SourceCheckup](https://arxiv.org/abs/2402.02008), [MiniCheck](https://arxiv.org/abs/2404.10774) |

## Result Language Guardrails

| Avoid saying | Say instead |
| --- | --- |
| "The model estimates true epistemic uncertainty" | "The method corrects Dirichlet evidence mass under dependency stress" |
| "We solve long-horizon trace verification" | "This first experiment demonstrates the fusion mechanism used by the larger trace-verification framework" |
| "Semantic similarity detects dependency" | "Semantic similarity is a baseline; provenance distinguishes dependence from independent corroboration" |
| "Conflict is noise" | "Independent conflict is preserved as decision-relevant evidence" |

## Reproducibility Checklist

| Item | Required |
| --- | --- |
| Dataset versions | Yes |
| Perturbation seed and generator config | Yes |
| Model configs | Yes |
| Baseline feature-access table | Yes |
| Metric implementation details | Yes |
| Confidence intervals | Yes |
| Known limitations | Yes |

## Known Limitations to Report

| Limitation | Why it matters |
| --- | --- |
| Oracle dependency labels | Shows upper bound before learned dependency estimation |
| Synthetic perturbations | Controlled stress may be cleaner than real trace dependency |
| Local EDL scorer noise | If learned scorer is used, fusion errors and scorer errors can interact |
| Same-source chunks are ambiguous | Some chunks may contain complementary facts |
| EDL semantics are debated | Results should focus on mass correction and calibration behavior |
