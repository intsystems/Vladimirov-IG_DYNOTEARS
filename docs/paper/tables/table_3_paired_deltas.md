# Table 3. Paired deltas

| metric                     | method_a                           | method_b                           | n_pairs | mean_delta | ci_lower | ci_upper | win_rate | sign_test_p_value |
| -------------------------- | ---------------------------------- | ---------------------------------- | ------- | ---------- | -------- | -------- | -------- | ----------------- |
| graph_auprc                | IG-DYNOTEARS Fisher                | DYNOTEARS raw score                | 200     | -0.0005    | -0.0012  | 0.0003   | 0.405    | 0.0583            |
| graph_auprc                | IG-DYNOTEARS Fisher no-standardize | DYNOTEARS raw score no-standardize | 200     | 0.2324     | 0.2203   | 0.2448   | 1        | 0                 |
| graph_auprc                | IG-DYNOTEARS Fisher original-scale | DYNOTEARS raw score                | 200     | -0.0982    | -0.122   | -0.0744  | 0.19     | 0                 |
| effect_spearman_true_edges | IG-DYNOTEARS Fisher                | DYNOTEARS raw score                | 200     | 0.0097     | 0.0072   | 0.0122   | 0.715    | 0                 |
| effect_spearman_true_edges | IG-DYNOTEARS Fisher no-standardize | DYNOTEARS raw score no-standardize | 200     | 0.4685     | 0.4123   | 0.5289   | 0.995    | 0                 |
| effect_spearman_true_edges | IG-DYNOTEARS Fisher original-scale | DYNOTEARS raw score                | 200     | 0.1258     | 0.1092   | 0.1422   | 0.975    | 0                 |
| EffectWeightedAUPRC        | IG-DYNOTEARS Fisher                | DYNOTEARS raw score                | 200     | 0.0135     | 0.0095   | 0.0181   | 0.535    | 0.0002            |
| EffectWeightedAUPRC        | IG-DYNOTEARS Fisher no-standardize | DYNOTEARS raw score no-standardize | 200     | 0.4225     | 0.3869   | 0.4602   | 0.97     | 0                 |
| EffectWeightedAUPRC        | IG-DYNOTEARS Fisher original-scale | DYNOTEARS raw score                | 200     | 0.0123     | -0.0094  | 0.033    | 0.625    | 0                 |
