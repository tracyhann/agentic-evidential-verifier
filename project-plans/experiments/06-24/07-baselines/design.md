# Baselines Design

## Purpose

Show that the observed effect is not a trivial artifact of one implementation. Baselines should answer three questions:

| Question | Baseline family |
| --- | --- |
| Does EDL naive summation inflate mass? | Naive EDL sum |
| Is simple dedup enough? | Source and semantic dedup |
| Does provenance correction add value beyond ordinary classifiers? | Softmax and graph/classifier baselines |

## Baseline Table

| Baseline | Description | Expected limitation |
| --- | --- | --- |
| Naive EDL sum | `alpha = 1 + sum_i e_i` | Inflates concentration under duplicates |
| Softmax verifier | Aggregates probabilities rather than evidence mass | Does not expose Dirichlet mass inflation directly |
| Source dedup | Drops exact same `source_id` or `document_id` repeats | Misses paraphrases, summaries, and memory reuse |
| Semantic dedup | Merges evidence above an embedding similarity threshold | Can erase independent corroboration or conflict |
| Provenance-only correction | Uses explicit lineage and source metadata | Misses untagged paraphrase duplicates |
| Semantic-only dependency | Uses cosine similarity as dependency | Confuses similarity with dependence |
| Oracle provenance correction | Uses true perturbation provenance | Upper bound for the first experiment |
| LLM/checker judge | Optional external verifier on selected examples | Expensive and not the core mass-correction test |

## Established Method Choices

| Method | Why include it | Citation |
| --- | --- | --- |
| Evidence-aware verifier | Tests against evidence-conditioned rather than claim-only models | [DeClarE](https://arxiv.org/abs/1809.06416) |
| Compact grounded checker | Practical baseline if a small verifier is needed | [MiniCheck](https://arxiv.org/abs/2404.10774) |
| Citation/source support audit | Motivates checking supportiveness instead of link presence | [SourceCheckup](https://arxiv.org/abs/2402.02008) and survey synthesis |
| MC dropout / ensemble-style uncertainty | Optional uncertainty baseline if training budget allows | [Gal and Ghahramani](https://arxiv.org/abs/1506.02142), [Ovadia et al.](https://arxiv.org/abs/1906.02530) |
| Prior/PostNet-style single-pass uncertainty | Future stronger uncertainty baseline | [Prior Networks](https://arxiv.org/abs/1802.10501), [Posterior Networks](https://arxiv.org/abs/2006.09239) |

## Baseline Input Policy

| Feature | Source dedup | Semantic dedup | Provenance correction | Learned classifier |
| --- | --- | --- | --- | --- |
| Text content | Yes | Yes | Yes | Yes |
| Source/document IDs | Yes | Optional | Yes | Optional |
| Parent/derivation links | No | No | Yes | No unless ablation |
| Perturbation family | No | No | Oracle only | No |
| Gold labels | Metrics only | Metrics only | Metrics only | Training only |

## Reporting Requirements

| Report item | Why |
| --- | --- |
| Same plots for every baseline | Enables direct visual comparison |
| Duplicate vs independent slopes | Separates bad mass inflation from desired accumulation |
| Conflict preservation table | Shows semantic dedup failure modes |
| Feature access table | Makes oracle vs realistic baselines honest |

## Acceptance Criteria

| Check | Passing condition |
| --- | --- |
| Naive baseline implemented | Required contrast for the paper claim |
| At least two non-EDL baselines | Prevents overclaiming EDL necessity |
| Semantic-only baseline included | Tests similarity-is-not-dependence argument |
| Oracle baseline clearly labeled | No learned model is compared unfairly against oracle access |
