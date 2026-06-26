| system            | text   | source/doc ids   | semantic emb   | explicit provenance   | oracle dependency   |
|:------------------|:-------|:-----------------|:---------------|:----------------------|:--------------------|
| naive_edl         | yes    | no               | no             | no                    | no                  |
| softmax           | yes    | no               | no             | no                    | no                  |
| source_dedup      | yes    | yes              | no             | no                    | no                  |
| semantic_dedup    | yes    | no               | yes            | no                    | no                  |
| provenance_only   | yes    | yes              | no             | yes                   | no                  |
| semantic_only_dep | yes    | no               | yes            | no                    | no                  |
| oracle_corrected  | yes    | yes              | no             | yes                   | yes                 |