# Evaluation Design

## Purpose

Measure whether corrected fusion fixes the specific failure mode: artificial evidence-mass growth caused by dependent evidence. Evaluation should separate mass behavior, predictive behavior, conflict behavior, and calibration.

## Core Metrics

| Metric | Definition | Desired behavior |
| --- | --- | --- |
| Copy-invariance error | `abs(score(duplicate_xn) - score(clean_single))` | Low for corrected fusion |
| Evidence-inflation slope | Slope of concentration vs duplicate count | Near zero for duplicates |
| Independent-evidence slope | Slope of concentration vs independent evidence count | Positive |
| Effective independent count error | Difference between predicted and oracle community count | Low |
| Conflict preservation rate | Fraction of independent conflict cases with conflict/refute retained | High |
| Rare-refute retention | Refute/conflict probability under many duplicate supports | High |
| Concentration gap | `S_raw - S_corrected` | Positive under dependent evidence |
| Raw-vs-corrected calibration delta | `ECE_raw - ECE_corrected` | Positive if correction improves calibration |

## Calibration Metrics

| Metric | Use |
| --- | --- |
| ECE | Reliability under clean and dependency-shifted conditions |
| Brier score | Probability quality |
| NLL | Predictive likelihood |
| Risk-coverage / AURC | Selective behavior if abstention is evaluated |
| Vacuity response | Whether missing evidence increases uncertainty |

Calibration under shift is a known weakness for uncertainty methods, so the clean/stress split should be explicit. See [Ovadia et al.](../../../../surveys/papers/neurips-2019-ovadia-uncertainty-shift.pdf).

## Required Plots

| Plot | X-axis | Y-axis | Expected result |
| --- | --- | --- | --- |
| Duplicate count vs concentration | 1, 2, 5, 10 | `S` | Naive rising, corrected flat |
| Duplicate count vs support probability | 1, 2, 5, 10 | `p_support` | Corrected stable |
| Independent evidence count vs concentration | 1, 2, 5, 10 | `S` | Corrected rising |
| Duplicate support plus rare refute | Duplicate support count | Refute/conflict probability | Corrected preserves rare refute |
| Calibration by perturbation | Perturbation family | ECE/Brier | Corrected improves dependency-shift cases |

## Statistical Reporting

| Item | Recommended report |
| --- | --- |
| Confidence intervals | Bootstrap over base examples |
| Primary unit | Base target, not perturbation row |
| Significance test | Paired bootstrap or paired permutation for baseline vs corrected |
| Random seeds | At least three seeds for learned modules |
| Oracle-only run | Deterministic, no seed variance needed except synthetic generation |

## Acceptance Thresholds

These thresholds are for deciding whether the first experiment is strong enough to report, not universal scientific constants.

| Metric | Minimum useful outcome |
| --- | --- |
| Corrected duplicate inflation slope | At least 80 percent lower than naive slope |
| Corrected copy-invariance error | Small enough that duplicate_x10 is visually close to clean_single |
| Independent-evidence slope | Positive and clearly above duplicate slope |
| Rare-refute retention | Corrected refute/conflict probability does not collapse as duplicate support increases |
| Calibration delta | Corrected ECE or Brier improves on dependency-shifted perturbations |

## Literature Grounding

| Evaluation concern | Citation |
| --- | --- |
| Evidence-grounded verdicts matter more than label-only accuracy | [FEVER](../../../../surveys/papers/acl-N18-1074-fever.pdf), [AVeriTeC shared task](../../../../surveys/papers/acl-2024-fever-1-1-averitec-shared-task.pdf) |
| Calibration must be tested under shift | [Ovadia et al.](../../../../surveys/papers/neurips-2019-ovadia-uncertainty-shift.pdf) |
| EDL scores should be interpreted cautiously | [Juergens et al.](../../../../surveys/papers/pmlr-juergens-2024-relative-epistemic-edl.pdf), [Shen et al.](../../../../surveys/papers/neurips-2024-mirage-edl.pdf) |
| Citation/support audit requires supportiveness and completeness | [SourceCheckup](../../../../surveys/papers/nature-sourcecheckup-2025.pdf) and the survey synthesis |
