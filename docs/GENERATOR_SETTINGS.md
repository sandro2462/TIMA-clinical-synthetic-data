# Generator and evaluation settings

Source: final Supplementary Appendix, sections 1.3, 1.5, 1.6 and 1.8. This is a public documentation extract, not a new experiment.

CTGAN: primary generator; 30,000 epochs for single-center cohorts; batch size 190 (COVID-19) or 240 (endocarditis). Multicenter CTGAN: 2,000 epochs, batch size 240. TVAE: 300 epochs, corresponding batch sizes. Gaussian copula: default settings. Target primary synthetic size: five times training size. Global seed 20261104; additional seeds 20261105 and 20261106 in first repetition; replication seed 20261110; multicenter seeds 20261113 through 20261117; center split and bootstrap seed 20261113.

Primary downstream model: elastic-net logistic regression with inner stratified fivefold tuning. Random forest and XGBoost are secondary. The single-center evaluation used repeated fivefold outer cross-validation; five external centers were held out for the multicenter comparison. See the original plan, amendments and the final article for precise deviations, definitions and hyperparameters.
