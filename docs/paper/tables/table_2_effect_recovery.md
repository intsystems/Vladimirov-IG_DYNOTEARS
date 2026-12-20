# Table 2. Causal effect ranking

| method                             | effect_spearman_true_edges | EffectWeightedAUPRC | ndcg_effect_at_true_edges | effect_mass_at_true_edges |
| ---------------------------------- | -------------------------- | ------------------- | ------------------------- | ------------------------- |
| IG-DYNOTEARS Fisher original-scale | 0.752                      | 0.7207              | 0.9162                    | 0.4795                    |
| IG-DYNOTEARS Fisher no-standardize | 0.7195                     | 0.7654              | 0.9195                    | 0.4781                    |
| IG-DYNOTEARS Fisher                | 0.6359                     | 0.7218              | 0.876                     | 0.4579                    |
| Conditional VAR-Granger            | 0.6301                     | 0.719               | 0.8733                    | 0.4567                    |
| KL-gain post-selection             | 0.6301                     | 0.719               | 0.8733                    | 0.4567                    |
| DYNOTEARS raw score                | 0.6262                     | 0.7084              | 0.8662                    | 0.4545                    |
| DYNOTEARS vanilla                  | 0.6262                     | 0.7084              | 0.8662                    | 0.4545                    |
| IG-DYNOTEARS raw score             | 0.6262                     | 0.7084              | 0.8661                    | 0.4545                    |
