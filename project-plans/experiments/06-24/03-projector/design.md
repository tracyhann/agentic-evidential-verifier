# Projector Design

## Purpose

Convert target/evidence text and structured metadata into compact features for the local EDL scorer and optional dependency estimator. The first experiment should keep this module deliberately boring: reuse a frozen encoder and train only lightweight projection layers.

## Inputs and Outputs

| Item | Input | Output |
| --- | --- | --- |
| Target encoder | Target text | `h_target` |
| Evidence encoder | Evidence node text | `h_evidence` |
| Pair projector | Target/evidence embeddings and pair features | `z_node` |
| Metadata projector | Safe structured features | `z_meta` |
| Pair dependency projector | Evidence/evidence pair features | `z_pair` |

## Recommended Feature Construction

| Feature | Formula or source | Purpose |
| --- | --- | --- |
| Target embedding | Frozen encoder over target text | Claim semantics |
| Evidence embedding | Frozen encoder over evidence text | Evidence semantics |
| Elementwise product | `h_target * h_evidence` | NLI-style interaction |
| Absolute difference | `abs(h_target - h_evidence)` | Entailment/refutation signal |
| Metadata features | Node type, source match, document match, parent link flags | Provenance signal |
| Final projection | MLP + LayerNorm + dropout | Compact task vector |

## Established Method Choices

| Method choice | Use here | Citation |
| --- | --- | --- |
| Frozen pretrained text encoder plus light task head | Avoid overfitting and keep first experiment focused on fusion | Common in compact verifier work such as [MiniCheck](../../../../surveys/papers/arxiv-2404-10774-minicheck.pdf) |
| Semantic matching between claim and evidence | Use pair features instead of claim-only classification | [Neural semantic matching for FEVER](../../../../surveys/papers/arxiv-1811-07039-neural-semantic-matching-fever.pdf) |
| Graph/evidence-node representations | Keep evidence nodes explicit for aggregation | [GEAR](../../../../surveys/papers/arxiv-1908-01843-gear.pdf) and [KGAT](../../../../surveys/papers/arxiv-1910-09796-kgat.pdf) |
| Metadata as provenance signal | Use source/document/parent information outside text embeddings | Supported by the project overview and survey synthesis on citation audit |

## Model Boundary

| Included | Excluded in first experiment |
| --- | --- |
| Frozen encoder embeddings | End-to-end encoder fine-tuning |
| Small MLP projector | Large graph neural network |
| Safe provenance metadata | Dataset identity as a model feature |
| Pairwise target/evidence features | Open-web retrieval |

## Suggested Projection Shapes

| Vector | Suggested size | Notes |
| --- | ---: | --- |
| `h_target` | Encoder dependent | Frozen |
| `h_evidence` | Encoder dependent | Frozen |
| `z_text_pair` | 256 or 512 | MLP over text-pair features |
| `z_meta` | 32 or 64 | Embedding/projection of structured fields |
| `z_node` | 256 or 512 | Concatenate projected text and metadata |
| `z_pair` | 256 | Used only for learned dependency extension |

## Validation Checks

| Check | Passing condition |
| --- | --- |
| Deterministic embedding cache | Same input text and encoder version yields same embedding hash |
| No forbidden features | `source_dataset`, split, and perturbation family are excluded from learned inputs |
| Missing metadata behavior | Missing source/document IDs map to explicit `unknown` values |
| Shape consistency | All projected vectors have fixed expected dimensions |
| Sanity retrieval | Supportive evidence is closer to target than random evidence in a small diagnostic sample |
