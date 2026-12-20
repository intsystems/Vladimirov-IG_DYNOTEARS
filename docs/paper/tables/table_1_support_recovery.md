# Table 1. Graph recovery

| method                             | graph_auprc | graph_auroc | best_f1 | precision_at_true_edges | runtime_sec |
| ---------------------------------- | ----------- | ----------- | ------- | ----------------------- | ----------- |
| IG-DYNOTEARS raw score             | 0.8514      | 0.9565      | 0.8199  | 0.801                   | 0.0874      |
| DYNOTEARS raw score                | 0.8514      | 0.9565      | 0.8199  | 0.801                   | 0.086       |
| DYNOTEARS vanilla                  | 0.8514      | 0.9565      | 0.8199  | 0.801                   | 0.0867      |
| IG-DYNOTEARS Fisher                | 0.8509      | 0.9558      | 0.8225  | 0.8                     | 0.0864      |
| Conditional VAR-Granger            | 0.8418      | 0.9541      | 0.7715  | 0.7867                  | 0.631       |
| KL-gain post-selection             | 0.8418      | 0.9541      | 0.7632  | 0.7867                  | 0.6479      |
| IG-DYNOTEARS Fisher no-standardize | 0.7958      | 0.94        | 0.7577  | 0.7655                  | 0.152       |
| IG-DYNOTEARS Fisher original-scale | 0.7532      | 0.9515      | 0.6647  | 0.7168                  | 0.087       |
