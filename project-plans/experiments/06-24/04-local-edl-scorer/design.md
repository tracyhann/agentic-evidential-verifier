# Local EDL Scorer Design

## Purpose

Produce per-node nonnegative evidence vectors that can be fused naively or with provenance correction. This module should be simple enough that the first experiment can isolate fusion behavior.

## Output State Space

| State | Meaning |
| --- | --- |
| `support` | The node supports the target |
| `refute` | The node refutes the target |
| `insufficient` | The node is relevant but not enough to decide |
| `conflict` | The node itself reports or encodes disagreement |

Independent conflict is primarily a fusion-level phenomenon. The local `conflict` dimension is retained for cases where one evidence artifact explicitly states disagreement or uncertainty.

## EDL Parameterization

| Quantity | Definition |
| --- | --- |
| Evidence logits | `r = MLP(z_node)` |
| Nonnegative evidence | `e = softplus(r)` |
| Dirichlet alpha | `alpha = 1 + e` |
| Total concentration | `S = sum_k alpha_k` |
| Predictive probability | `p_k = alpha_k / S` |
| Vacuity proxy | `K / S`, where `K` is the number of states |

This follows the standard EDL move of predicting Dirichlet concentration parameters rather than only softmax probabilities. See [Sensoy et al. 2018](../../../../surveys/papers/neurips-2018-sensoy-edl-classification.pdf) and the subjective-logic mapping in [Josang](../../../../surveys/papers/springer-josang-2016-subjective-logic-chapter.pdf).

## Training Modes

| Mode | Use | Why |
| --- | --- | --- |
| Gold/synthetic evidence vectors | First oracle-fusion run | Isolates fusion from scorer errors |
| Local EDL scorer trained on FEVER/AVeriTeC | More realistic first experiment variant | Tests whether correction still helps with learned local evidence |
| Softmax head with calibration | Baseline | Separates EDL-specific mass behavior from ordinary classification |

## Loss Options

| Loss | Recommended use | Citation / rationale |
| --- | --- | --- |
| EDL classification loss | Main learned EDL scorer | [Sensoy et al.](../../../../surveys/papers/neurips-2018-sensoy-edl-classification.pdf) |
| Risk at Dirichlet mean | Ablation if EDL loss is unstable | Related to simpler plug-in EDL losses discussed in the [survey](../../../../surveys/related-works.md) |
| KL or evidence regularization | Optional, carefully reported | EDL repair literature cautions that loss design affects uncertainty semantics |
| Cross-entropy softmax | Baseline | Tests whether EDL evidence mass is necessary |

## Caution From Literature

| Concern | Design response |
| --- | --- |
| EDL uncertainty may not be faithful epistemic uncertainty | Report evidence mass and calibration behavior, not solved epistemic uncertainty. See [Bengs et al.](../../../../surveys/papers/pmlr-bengs-2023-pitfalls-second-order-loss.pdf), [Juergens et al.](../../../../surveys/papers/pmlr-juergens-2024-relative-epistemic-edl.pdf), and [Shen et al.](../../../../surveys/papers/neurips-2024-mirage-edl.pdf). |
| Calibration can fail under shift | Evaluate clean vs dependency-shifted conditions. See [Ovadia et al.](../../../../surveys/papers/neurips-2019-ovadia-uncertainty-shift.pdf). |
| Density-aware alternatives exist | Keep PostNet/Prior Network style models as future baselines if local EDL is too brittle. See [Prior Networks](../../../../surveys/papers/arxiv-1802-10501-prior-networks.pdf) and [Posterior Networks](../../../../surveys/papers/arxiv-2006-09239-posterior-networks.pdf). |

## Acceptance Criteria

| Check | Passing condition |
| --- | --- |
| Nonnegative evidence | All evidence values are `>= 0` |
| Finite alpha | No NaN or infinite alpha values |
| Local sanity accuracy | Learned scorer beats majority baseline on held-out local labels |
| Calibration report | ECE, Brier, and NLL are reported for clean and stressed data |
| Fusion isolation | Gold-vector mode exists so fusion can be tested without scorer noise |
