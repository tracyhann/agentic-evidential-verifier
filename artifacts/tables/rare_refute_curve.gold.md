| system            |   k=1 |   k=2 |   k=4 |   k=8 |
|:------------------|------:|------:|------:|------:|
| naive_edl         | 0.5   | 0.384 | 0.269 | 0.179 |
| softmax           | 0.5   | 0.345 | 0.221 | 0.138 |
| source_dedup      | 0.5   | 0.5   | 0.5   | 0.5   |
| semantic_dedup    | 0.5   | 0.5   | 0.5   | 0.5   |
| provenance_only   | 0.5   | 0.5   | 0.5   | 0.5   |
| semantic_only_dep | 0.5   | 0.433 | 0.332 | 0.234 |
| learned_corrected | 0.621 | 0.621 | 0.621 | 0.621 |
| oracle_corrected  | 0.621 | 0.621 | 0.621 | 0.621 |