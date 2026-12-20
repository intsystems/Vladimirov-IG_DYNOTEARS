# Table 5. Family-aware v0 comparison

| section      | label                                                             | graph_auprc | graph_auroc | effect_spearman_true_edges | EffectWeightedAUPRC | runtime_sec | mean_delta | ci_lower | ci_upper | win_rate |
| ------------ | ----------------------------------------------------------------- | ----------- | ----------- | -------------------------- | ------------------- | ----------- | ---------- | -------- | -------- | -------- |
| method mean  | IG-DYNOTEARS Fisher original-scale                                | 0.7138      | 0.9442      | 0.6866                     | 0.6563              | 0.0958      |            |          |          |          |
| method mean  | IG-DYNOTEARS Fisher                                               | 0.8277      | 0.9491      | 0.5326                     | 0.6204              | 0.0893      |            |          |          |          |
| method mean  | DYNOTEARS raw score                                               | 0.8271      | 0.9495      | 0.5277                     | 0.6128              | 0.1351      |            |          |          |          |
| method mean  | Conditional VAR-Granger                                           | 0.8185      | 0.9462      | 0.5266                     | 0.6148              | 0.6607      |            |          |          |          |
| method mean  | KL-gain post-selection                                            | 0.8185      | 0.9462      | 0.5266                     | 0.6148              | 0.6497      |            |          |          |          |
| method mean  | IG-DYNOTEARS family-aware v0                                      | 0.8085      | 0.9454      | 0.5172                     | 0.6075              | 0.7298      |            |          |          |          |
| paired delta | IG-DYNOTEARS family-aware v0 - DYNOTEARS raw score                |             |             |                            |                     |             | -0.0105    | -0.0192  | -0.0035  | 0.4533   |
| paired delta | IG-DYNOTEARS family-aware v0 - IG-DYNOTEARS Fisher original-scale |             |             |                            |                     |             | -0.1695    | -0.1924  | -0.148   | 0.0333   |
