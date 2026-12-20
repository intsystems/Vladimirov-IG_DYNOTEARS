# Table 6. DREAM4 Size100 graph recovery

| method                                 | cases | graph_auprc | graph_auroc | best_f1 | shd    | runtime_sec |
| -------------------------------------- | ----- | ----------- | ----------- | ------- | ------ | ----------- |
| IG-DYNOTEARS Fisher                    | 5     | 0.0818      | 0.639       | 0.0578  | 3890.4 | 14.4465     |
| IG-DYNOTEARS family-aware optimizer v0 | 5     | 0.0816      | 0.6395      | 0.1335  | 568.4  | 1.4586      |
| IG-DYNOTEARS Fisher original-scale     | 5     | 0.0619      | 0.6331      | 0.0505  | 5337.6 | 14.4285     |
| DYNOTEARS raw score                    | 5     | 0.0508      | 0.6338      | 0.095   | 1281.4 | 14.0274     |
| pcmci_plus                             | 5     | 0.0436      | 0.5858      | 0.0474  | 5372.2 | 115.7597    |
| pcmci                                  | 5     | 0.0279      | 0.5188      | 0.0406  | 9676.2 | 208.6401    |
| Conditional VAR-Granger                | 5     | 0.0257      | 0.5273      | 0.0432  | 6459   | 12.8786     |
| transfer_entropy                       | 5     | 0.02        | 0.4736      | 0.0405  | 9695.2 | 2.4792      |
