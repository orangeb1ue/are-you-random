"""Experiment pipeline steps (step1 through step7) for Are-You-Really-Random.

Pipeline order:
  1. step1_prepare_data.py            — Data cleaning, player/dyad splits, causal & Z3 features, EDA
  2. step2_benchmark_baselines.py     — 9 Baselines/Markov + 10 Default ML models (19 models)
  3. step3_tune_and_train.py          — 6 Tuned ML + 7 PyTorch DL + 2 Ensembles (15 models)
  4. step4_ablations_and_stats.py     — Controls, window sweep, ablations, nested OOF, dyads, Holm tests
  5. step5_online_meta_and_xai.py     — Z3 sample efficiency, Fixed-Share (#35), Aha!, clusters, TreeSHAP
  6. step6_generalization_deepening.py— 7-fold LOSO, moderation, retrained controls, matched DiD
  7. step7_plot_figures.py            — Publication figures (fig01–fig13)
"""
