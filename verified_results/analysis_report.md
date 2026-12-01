# NIFTY 50 company-data comparison

Dates: 2016-01-01 to 2017-12-29. Common test targets: 99. Test begins 2017-08-08.

## Measured results

             MAE_mean   MAE_SD  RMSE_mean  RMSE_SD  Direction_mean  Validation_MAE_mean  Parameters  Seconds_mean
Model                                                                                                            
Persistence    50.746    0.000     62.981    0.000           0.000                  NaN           0         0.000
All_50        295.099   48.369    351.991   24.235          53.199              110.035       10089         4.504
Group_1_10    748.018  111.921    855.998  117.539          44.108              323.351        2409         3.678
Group_2_10    987.061  193.147   1110.038  229.758          46.801              291.012        2409         4.002
Group_3_10    397.742   51.654    462.680   83.448          55.556              155.196        2409         4.702
Group_4_10    433.819  209.621    478.330  188.886          57.239              118.484        2409         4.883
Group_5_10    191.161   38.386    238.309   63.753          56.566              136.354        2409         5.106
NIFTY_only    184.915   26.743    226.785   38.590          58.586               85.691         681         4.419

All-50 MAE improvement versus persistence: -481.52% (negative means worse).

Company model chosen by validation MAE before test comparison: All_50.
Lowest observed company-model test MAE: Group_5_10; this is a descriptive comparison, not an independently validated model-selection result.

## Interpretation and limitations

- Company CNN inputs contain company OHLC only; index OHLC is used only by the separate NIFTY-only comparator. Historical NIFTY Close supplies targets.
- Each later one-day forecast can use earlier actual test observations. This is not a multi-month open-loop forecast.
- Company selection and ranking use the initial fitting period only. The five seeded groups are fixed before training, not optimised on test scores.
- All models are scored on identical retained dates. Missing-window exclusions are recorded in window_audit.csv and can bias coverage of difficult days.
- Layer settings and training budgets are shared. All-50 has more input weights than a group of 10; parameter counts are reported, so the effect of company count cannot be separated perfectly from model capacity.
- SD across seeds measures training variability, not a statistical confidence interval. A single historical holdout cannot establish trading profitability.
- Automatic stocks are a liquid 50-stock panel, not a certified historical NIFTY constituent universe. Raw prices may contain corporate-action jumps; membership, adjusted prices and symbol mappings require a separate audit.
- NIFTY-only is retrained under THIS protocol. Its scores may differ from the earlier residual CNN; do not mix metrics from different experiments.
- More companies do not necessarily produce better forecasts. Longer history and walk-forward evaluation are needed for stronger conclusions.
