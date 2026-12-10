# ML Learning Roadmap

A plan for future notebooks and their contents, building on what is already in this repo.

- [ ] = not started. Tick items as you finish them.
- Phases are in dependency order. Finish Phases 0–3 before moving to model families.

---

## Contents

- [Where the repo stands](#where-the-repo-stands)
- [Folder structure](#folder-structure)
- [Standard for every notebook](#standard-for-every-notebook)
- [Phase 0: Repair what exists](#phase-0-repair-what-exists)
- [Phase 1: Math and statistics foundations](#phase-1-math-and-statistics-foundations)
- [Phase 2: Complete EDA and data preparation](#phase-2-complete-eda-and-data-preparation)
- [Phase 3: Evaluation and experiment design](#phase-3-evaluation-and-experiment-design)
- [Phase 4: Linear models and optimization](#phase-4-linear-models-and-optimization)
- [Phase 5: Classical supervised learning](#phase-5-classical-supervised-learning)
- [Phase 6: Trees and ensembles](#phase-6-trees-and-ensembles)
- [Phase 7: Unsupervised learning](#phase-7-unsupervised-learning)
- [Phase 8: Applied problem types](#phase-8-applied-problem-types)
- [Phase 9: Interpretability, fairness and causality](#phase-9-interpretability-fairness-and-causality)
- [Phase 10: Neural network foundations](#phase-10-neural-network-foundations)
- [Phase 11: Deep learning architectures](#phase-11-deep-learning-architectures)
- [Phase 12: Transformers and LLMs](#phase-12-transformers-and-llms)
- [Phase 13: Probabilistic ML and reinforcement learning](#phase-13-probabilistic-ml-and-reinforcement-learning)
- [Phase 14: ML engineering](#phase-14-ml-engineering)
- [Capstone projects](#capstone-projects)
- [Suggested order](#suggested-order)

---

## Where the repo stands

| Area | Covered | Main gap |
|---|---|---|
| Visualization | Iris, Titanic, plot guide | Regression and time data, model diagnostic plots |
| Missing data | Mechanisms, imputation | Effect on downstream models, multiple imputation |
| Outliers | Univariate methods, Mahalanobis | Isolation Forest, LOF, treatment strategies |
| Feature transformation | Scaling, power transforms, binning, encoding, hashing | Pipelines, leakage, effect on model performance |
| Feature construction and selection | None | Entire topic |
| Evaluation | None | Splits, cross-validation, metrics, leakage |
| Models | None as a topic | All supervised and unsupervised learning |
| Deep learning | None | Entire topic |
| ML engineering | None | Reproducibility, tracking, serving |

The biggest gap: the current notebooks show **what a technique does to data**, but not **what it does to a model**. Evaluation (Phase 3) closes that gap.

---

## Folder structure

The target layout. Create a folder only when you add its first file.

```
ML-Notebooks/
├── README.md
├── ROADMAP.md
├── requirements.txt
├── 01-foundations/                  Phase 1
├── 02-data-visualization/           Phase 2
├── 03-data-cleaning-pipeline/       Phase 2: is the data correct and complete?
│   ├── 01-data-quality/
│   ├── 02-missing-data/
│   └── 03-outlier-handling/
├── 04-feature-engineering/          Phase 2: how should the data be represented?
│   ├── 01-numerical/
│   ├── 02-categorical/
│   ├── 03-construction/
│   ├── 04-selection/
│   └── 05-pipelines/
├── 05-evaluation/                   Phase 3
├── 06-supervised/                   Phases 4–6
│   ├── 01-linear/
│   ├── 02-classical/
│   └── 03-ensembles/
├── 07-unsupervised/                 Phase 7
├── 08-applications/                 Phase 8
├── 09-responsible-ml/               Phase 9
├── 10-deep-learning/                Phases 10–12
│   ├── 01-foundations/
│   ├── 02-architectures/
│   └── 03-transformers/
├── 11-probabilistic/                Phase 13
├── 12-reinforcement-learning/       Phase 13
├── 13-ml-engineering/               Phase 14
└── 14-projects/                     Capstones
```

**Naming:**

- **Folders:** `NN-lowercase-words`: a two-digit number, then words joined by hyphens, for example `04-feature-engineering`.
- **Notebooks and lessons:** `NN_topic_name.ipynb`: a two-digit number and underscores, for example `03_discretization.ipynb`.
- **Numbering:** starts at `01` at each level and follows the reading order. Numbers are fixed by the layout above, so a folder keeps its number even while the folders before it do not exist yet.
- **No repetition:** a file name does not repeat words from its folder (`04-feature-engineering/01-numerical/01_scaling.ipynb`). Keep the word when it is part of a method name, as in `target_encoding` or `linear_regression`. Notebook titles keep the full name.
- **Reference files:** `README.md`, `ROADMAP.md`, guides, checklists and `interview_questions.md` are not numbered.

### Renaming the existing files

| Current path | Target path |
|---|---|
| `data-cleaning-pipeline/feature-transformation/target-encoding.ipynb` | `04-feature-engineering/02-categorical/02_target_encoding.ipynb` |
| `data-cleaning-pipeline/feature-transformation/feature-hashing.ipynb` | `04-feature-engineering/02-categorical/03_hashing.ipynb` |
| `data-cleaning-pipeline/missing-data/missing-values-classification.ipynb` | `03-data-cleaning-pipeline/02-missing-data/01_mechanisms.ipynb` |
| `data-cleaning-pipeline/missing-data/missing-values-imputation.ipynb` | `03-data-cleaning-pipeline/02-missing-data/02_imputation.ipynb` |
| `data-cleaning-pipeline/outlier-handling/univariate-outlier-detection.ipynb` | `03-data-cleaning-pipeline/03-outlier-handling/01_univariate_detection.ipynb` |
| `data-cleaning-pipeline/outlier-handling/multivariate-outlier-detection.ipynb` | `03-data-cleaning-pipeline/03-outlier-handling/02_multivariate_detection.ipynb` |
| `data-visualization/iris-dataset.ipynb` | `02-data-visualization/01_iris.ipynb` |
| `data-visualization/titanic-dataset.ipynb` | `02-data-visualization/02_titanic.ipynb` |
| `data-visualization/general_guidlines.md` | `02-data-visualization/general_guidelines.md` |

Already ported, in numbered folders: `01_scaling`, `02_power_transforms`, `03_discretization` and `01_encoding`. `linear-algebra-plan.md` is temporary: delete it once the notebook is written.

---

## Standard for every notebook

Use this outline so that each notebook teaches the topic and tests your understanding.

1. **Question:** what problem does this solve, and when does it come up?
2. **Intuition:** a plain explanation and one picture.
3. **Math:** the objective, assumptions and key derivation.
4. **From scratch:** a small NumPy implementation.
5. **Library version:** the same result with scikit-learn or PyTorch, compared numerically.
6. **Synthetic data:** known ground truth, so claims can be measured.
7. **Real data:** one messy dataset.
8. **Failure cases:** break an assumption on purpose and show what happens.
9. **Evaluation:** a number against a baseline, on held-out data.
10. **Takeaways:** when to use it, when not to, and common mistakes.
11. **Exercises:** three to five questions answered without looking back.

Hygiene checklist:

- [ ] Seed all randomness (`np.random.default_rng(seed)`, `random_state=`).
- [ ] Fit transforms on training data only.
- [ ] Every written conclusion matches an output in the notebook.
- [ ] Restart and run all passes before committing.

### Questions file for each folder

When every notebook in a folder is done, add `interview_questions.md` to that folder, for example `04-feature-engineering/01-numerical/interview_questions.md`.

- **Questions:** 10 to 15 non-trivial ones that combine the folder's notebooks, such as "Your model uses ridge regression and a log-transformed target. What changes if you skip scaling, and what does a back-transformed prediction estimate?"
- **Mix:** conceptual "why" questions, practical "what would you do" scenarios, and traps where the obvious answer is wrong.
- **Answers:** short, inside a collapsed `<details>` block, so you can test yourself first.
- **Not trivia:** skip definitions that a notebook already states in one line.

---

## Phase 0: Repair what exists

### Reproducibility

- [ ] Add `README.md` with the topic index and setup steps.
- [ ] Add `requirements.txt` with pinned versions. Include `category_encoders`, `missdat`, `scikit-na` and `statsmodels`.
- [ ] `missing-values-classification.ipynb`: restore `import scikit_na as na`. The uncommitted change removed it, but `na.` is still used.
- [ ] `titanic-dataset.ipynb`: remove the stray `0` at the end of the high-fare cell (a syntax error), and clear the saved `KeyboardInterrupt` output.
- [ ] Reorganize and number the existing files to match the [folder structure](#folder-structure).

### Corrections

| Notebook | Issue | Fix |
|---|---|---|
| Discretization | K-Means cluster IDs are arbitrary, so `C_bin` is not ordered | Relabel clusters by sorted centroid |
| Discretization | Z-score binning is listed but not shown | Add an example |
| Hashing | Says Ordinal encoding needs no fitting | It must learn the categories |
| Hashing | Says hashing is the only bounded encoder | Target encoding also produces a fixed width |
| Hashing | Says binary encoding preserves metric meaning | It does not; this contradicts the encoding notebook |
| Target encoding | Encoder is fit on all rows | Demonstrate leakage, then fix with out-of-fold encoding |
| Target encoding | Weight of Evidence definition is wrong | It is the log ratio of P(category given y=1) to P(category given y=0) |
| Missing data types | Implies Little's test always reads MNAR as MCAR | This holds here because columns are independent; repeat with correlated columns |
| Imputation | IterativeImputer with one output is called MICE | Call it iterative imputation; add true multiple imputation |
| Imputation | KNN runs on unscaled features | Scale first and compare |
| Imputation | "MSE is always minimum for mean imputation" | Qualify it: true in expectation under MCAR, not for every sample |
| Imputation | Error is averaged over all cells | Measure only on the cells that were missing |
| Univariate outliers | Z-score misses 2 of 10 planted outliers | Explain masking and report precision and recall |
| Univariate outliers | Winsorization is presented as detection | Present it as treatment and use the winsorized result |
| Univariate outliers | Extra IQR flags are called local outliers | They are mostly ordinary tail points of the normal data |
| Multivariate outliers | Methods compared by eye | Score both against the known labels |
| Iris | Reads pooled sepal width correlation as negative | Within each species it is positive: add a Simpson's paradox section |
| Titanic | Ends partway through the age analysis | Finish age, `sibsp`, `parch`, `embarked`; add sex × class and a summary |

---

## Phase 1: Math and statistics foundations

Folder: `01-foundations/`

- [ ] **`01_linear_algebra.ipynb`**: vectors, norms, projections, rank, eigendecomposition, SVD, positive definite matrices. *Build:* PCA from SVD; image compression.
- [ ] **`02_calculus_and_autodiff.ipynb`**: gradients, Jacobians, Hessians, chain rule, matrix derivatives. *Build:* numerical gradient checker; tiny scalar autodiff.
- [ ] **`03_probability.ipynb`**: random variables, common distributions, conditional probability, Bayes' rule, covariance, law of large numbers, central limit theorem.
- [ ] **`04_estimation.ipynb`**: maximum likelihood, MAP, bias and variance of estimators, conjugate priors. *Build:* derive squared loss and cross-entropy from likelihoods.
- [ ] **`05_statistical_inference.ipynb`**: confidence intervals, bootstrap, hypothesis tests, p-values, power, multiple comparisons.
- [ ] **`06_optimization.ipynb`**: convexity, gradient descent, SGD, momentum, Adam, Newton's method, constraints and Lagrangians. *Build:* optimizer paths on 2D surfaces.
- [ ] **`07_information_theory.ipynb`**: entropy, cross-entropy, KL divergence, mutual information.

---

## Phase 2: Complete EDA and data preparation

### Visualization (`02-data-visualization/`)

- [ ] **`03_regression_eda.ipynb`** (Ames Housing): target skew, scatter and hexbin, QQ plot, residuals, categorical vs numeric.
- [ ] **`04_time_series_eda.ipynb`** (stock prices through `yfinance`): trend, seasonality, rolling statistics, autocorrelation.
- [ ] **`05_high_dimensional_eda.ipynb`** (MNIST): PCA, t-SNE, UMAP, and how settings change the picture.
- [ ] **`eda_checklist.md`**: schema, missingness, duplicates, target balance, leakage suspects.
- [ ] Extend the plot guide with ECDF code, confusion matrix, ROC and PR curves, calibration, learning curves and residual plots.

### Data quality (`03-data-cleaning-pipeline/01-data-quality/`)

- [ ] **`01_types_and_validation.ipynb`**: type parsing, range and schema checks, unit mismatches.
- [ ] **`02_duplicates_and_consistency.ipynb`**: exact and fuzzy duplicates, entity resolution, category cleanup.
- [ ] **`03_label_noise.ipynb`**: effect of wrong labels, confident learning.

### Missing data (`03-data-cleaning-pipeline/02-missing-data/`)

- [ ] **`03_imputation_impact.ipynb`**: compare imputers by model score under MCAR, MAR and MNAR; missing indicators; native handling in boosted trees.
- [ ] **`04_multiple_imputation.ipynb`**: several imputed datasets, Rubin's rules, uncertainty.

### Outliers (`03-data-cleaning-pipeline/03-outlier-handling/`)

- [ ] Extend multivariate outliers with your listed methods: k-NN distance, LOF, DBSCAN, One-Class SVM, Isolation Forest, PCA reconstruction error.
- [ ] **`03_treatment.ipynb`**: remove, cap, transform, or use robust losses; outlier vs novelty detection.

### Feature engineering (`04-feature-engineering/`)

Existing scaling, transformation and discretization notebooks belong in `01-numerical/`; encoding, target encoding and hashing belong in `02-categorical/`.

- [ ] **`01-numerical/04_optimal_binning.ipynb`**: Weight of Evidence, Information Value, pre-binning, constrained merging with dynamic programming, monotonic trends, held-out check. *Build:* optimal binning from scratch; compare with `optbinning`.
- [ ] **`01-numerical/05_scaling_impact.ipynb`**: which models care about scaling and why.
- [ ] **`01-numerical/interview_questions.md`**: once the numerical notebooks are done.
- [ ] **`03-construction/01_interactions_and_aggregations.ipynb`**: interactions, polynomials, ratios, aggregations, cyclical encoding.
- [ ] **`03-construction/02_datetime.ipynb`**: calendar parts, lags, windows, time since event.
- [ ] **`03-construction/03_text_basics.ipynb`**: tokenization, bag of words, TF-IDF, n-grams (pairs with hashing).
- [ ] **`04-selection/01_selection_methods.ipynb`**: filter, wrapper and embedded methods, mutual information, permutation importance, stability.
- [ ] **`05-pipelines/01_sklearn_pipelines.ipynb`**: `Pipeline`, `ColumnTransformer`, custom transformers, unseen categories.

---

## Phase 3: Evaluation and experiment design

Folder: `05-evaluation/`. Highest priority after Phase 0.

- [ ] **`01_data_splitting.ipynb`**: train, validation, test; stratified, grouped and time-based splits.
- [ ] **`02_data_leakage.ipynb`**: target, preprocessing, temporal and group leakage, each shown with the inflated score.
- [ ] **`03_cross_validation.ipynb`**: k-fold, leave-one-out, nested CV, variance of estimates.
- [ ] **`04_regression_metrics.ipynb`**: MSE, RMSE, MAE, MAPE, R², quantile loss, and which statistic each one targets.
- [ ] **`05_classification_metrics.ipynb`**: confusion matrix, precision, recall, F-scores, ROC AUC, PR AUC, log loss, MCC, multiclass averaging.
- [ ] **`06_thresholds_and_calibration.ipynb`**: cost-based thresholds, reliability diagrams, Platt and isotonic calibration.
- [ ] **`07_bias_variance.ipynb`**: decomposition by simulation, learning and validation curves.
- [ ] **`08_hyperparameter_tuning.ipynb`**: grid, random, Bayesian optimization, successive halving.
- [ ] **`09_model_comparison.ipynb`**: baselines, bootstrap intervals, paired tests.

---

## Phase 4: Linear models and optimization

Folder: `06-supervised/01-linear/`

- [ ] **`01_linear_regression.ipynb`**: normal equations, QR, gradient descent, assumptions, diagnostics, multicollinearity.
- [ ] **`02_regularization.ipynb`**: ridge, lasso, elastic net, regularization paths, Bayesian view.
- [ ] **`03_logistic_regression.ipynb`**: sigmoid, likelihood, gradient, Newton's method, softmax.
- [ ] **`04_generalized_linear_models.ipynb`**: Poisson, Gamma, link functions.
- [ ] **`05_robust_and_quantile_regression.ipynb`**: Huber, RANSAC, quantile loss.
- [ ] **`06_perceptron_and_sgd.ipynb`**: online learning, learning rate schedules.

---

## Phase 5: Classical supervised learning

Folder: `06-supervised/02-classical/`

- [ ] **`01_k_nearest_neighbors.ipynb`**: distance metrics, curse of dimensionality, KD-trees, approximate search.
- [ ] **`02_naive_bayes.ipynb`**: Gaussian, multinomial, Bernoulli, smoothing.
- [ ] **`03_discriminant_analysis.ipynb`**: LDA and QDA, link to Mahalanobis distance.
- [ ] **`04_support_vector_machines.ipynb`**: margins, hinge loss, dual form, soft margin, SVR.
- [ ] **`05_kernel_methods.ipynb`**: kernel trick, RBF, kernel ridge.
- [ ] **`06_gaussian_processes.ipynb`**: priors over functions, kernels, predictive uncertainty.

---

## Phase 6: Trees and ensembles

Folder: `06-supervised/03-ensembles/`

- [ ] **`01_decision_trees.ipynb`**: Gini, entropy, variance reduction, pruning. *Build:* a tree from scratch.
- [ ] **`02_bagging_and_random_forest.ipynb`**: bootstrap, out-of-bag score, importance bias.
- [ ] **`03_adaboost.ipynb`**: reweighting and exponential loss.
- [ ] **`04_gradient_boosting.ipynb`**: functional gradient descent from scratch.
- [ ] **`05_xgboost_lightgbm_catboost.ipynb`**: second-order splits, histograms, categorical and missing handling, early stopping.
- [ ] **`06_stacking_and_blending.ipynb`**: out-of-fold predictions.

---

## Phase 7: Unsupervised learning

Folder: `07-unsupervised/`

- [ ] **`01_kmeans.ipynb`**: Lloyd's algorithm, k-means++, mini-batch, choosing k.
- [ ] **`02_hierarchical_clustering.ipynb`**: linkages and dendrograms.
- [ ] **`03_density_clustering.ipynb`**: DBSCAN, HDBSCAN.
- [ ] **`04_gaussian_mixtures_and_em.ipynb`**: EM derivation, BIC and AIC.
- [ ] **`05_clustering_evaluation.ipynb`**: silhouette, adjusted Rand index, stability.
- [ ] **`06_pca.ipynb`**: variance view, SVD, whitening, reconstruction, kernel PCA.
- [ ] **`07_manifold_learning.ipynb`**: MDS, Isomap, t-SNE, UMAP.
- [ ] **`08_matrix_factorization.ipynb`**: NMF, truncated SVD, ICA.
- [ ] **`09_density_estimation.ipynb`**: histograms, KDE, bandwidth choice.
- [ ] **`10_association_rules.ipynb`**: Apriori, support, confidence, lift.

---

## Phase 8: Applied problem types

Folder: `08-applications/`

- [ ] **`01_imbalanced_learning.ipynb`** (card fraud): class weights, resampling, SMOTE inside folds, thresholds.
- [ ] **`02_time_series_forecasting.ipynb`**: naive baselines, exponential smoothing, ARIMA, lag features with boosting, walk-forward validation.
- [ ] **`03_recommender_systems.ipynb`** (MovieLens): popularity baseline, collaborative filtering, factorization, ranking metrics.
- [ ] **`04_learning_to_rank.ipynb`**: pointwise, pairwise, listwise, NDCG.
- [ ] **`05_anomaly_detection_project.ipynb`**: end to end, building on the outlier notebooks.
- [ ] **`06_multiclass_and_multilabel.ipynb`**: one-vs-rest, classifier chains.
- [ ] **`07_semi_supervised_and_active_learning.ipynb`**: pseudo-labels, label propagation, uncertainty sampling.
- [ ] **`08_survival_analysis.ipynb`**: censoring, Kaplan-Meier, Cox model.

---

## Phase 9: Interpretability, fairness and causality

Folder: `09-responsible-ml/`

- [ ] **`01_global_interpretability.ipynb`**: coefficients, permutation importance, partial dependence.
- [ ] **`02_local_interpretability.ipynb`**: SHAP, LIME, counterfactuals, and their limits.
- [ ] **`03_fairness.ipynb`** (Adult income): group metrics, trade-offs, mitigation.
- [ ] **`04_uncertainty_quantification.ipynb`**: conformal prediction, prediction intervals.
- [ ] **`05_causal_inference.ipynb`**: confounding, causal graphs, propensity scores, difference-in-differences.
- [ ] **`06_ab_testing.ipynb`**: design, sample size, peeking, variance reduction.

---

## Phase 10: Neural network foundations

Folder: `10-deep-learning/01-foundations/`

- [ ] **`01_mlp_from_scratch.ipynb`**: forward pass and backpropagation in NumPy.
- [ ] **`02_pytorch_basics.ipynb`**: tensors, autograd, modules, data loaders, training loop.
- [ ] **`03_activations_and_initialization.ipynb`**: vanishing and exploding gradients, Xavier, He.
- [ ] **`04_optimizers.ipynb`**: SGD, AdamW, schedules, gradient clipping.
- [ ] **`05_regularization.ipynb`**: weight decay, dropout, early stopping, augmentation.
- [ ] **`06_normalization.ipynb`**: batch, layer and group normalization.
- [ ] **`07_debugging_training.ipynb`**: overfit one batch, loss curves, gradient statistics.

---

## Phase 11: Deep learning architectures

Folder: `10-deep-learning/02-architectures/`

- [ ] **`01_cnn.ipynb`**: convolution, pooling, receptive fields (Fashion-MNIST).
- [ ] **`02_modern_cnns.ipynb`**: residual connections, transfer learning (CIFAR-10).
- [ ] **`03_detection_and_segmentation.ipynb`**: IoU, mean average precision, U-Net.
- [ ] **`04_rnn_lstm_gru.ipynb`**: sequence modeling and backpropagation through time.
- [ ] **`05_embeddings.ipynb`**: word2vec, entity embeddings for tabular data.
- [ ] **`06_autoencoders_and_vae.ipynb`**: reconstruction, latent space, ELBO.
- [ ] **`07_gans.ipynb`**: adversarial training and its instabilities.
- [ ] **`08_diffusion_models.ipynb`**: forward noising, denoising, sampling.
- [ ] **`09_contrastive_learning.ipynb`**: self-supervised representations.
- [ ] **`10_graph_neural_networks.ipynb`**: message passing, node classification.

---

## Phase 12: Transformers and LLMs

Folder: `10-deep-learning/03-transformers/`

- [ ] **`01_attention.ipynb`**: scaled dot-product and multi-head attention from scratch.
- [ ] **`02_transformer_from_scratch.ipynb`**: positional encoding, masking, a small language model.
- [ ] **`03_tokenization.ipynb`**: byte-pair encoding.
- [ ] **`04_pretraining_and_finetuning.ipynb`**: BERT and GPT styles, classification finetuning.
- [ ] **`05_efficient_finetuning.ipynb`**: LoRA, quantization.
- [ ] **`06_generation_and_sampling.ipynb`**: greedy, beam, temperature, top-p.
- [ ] **`07_retrieval_augmented_generation.ipynb`**: embeddings, vector search, grounding.
- [ ] **`08_llm_evaluation.ipynb`**: task metrics, test sets, judge reliability.
- [ ] **`09_alignment.ipynb`**: instruction tuning, preference optimization.
- [ ] **`10_vision_transformers_and_multimodal.ipynb`**: patches, CLIP.

---

## Phase 13: Probabilistic ML and reinforcement learning

Folders: `11-probabilistic/`, `12-reinforcement-learning/`

- [ ] **`01_bayesian_regression.ipynb`**: posterior and predictive distributions.
- [ ] **`02_approximate_inference.ipynb`**: MCMC, variational inference.
- [ ] **`03_graphical_models.ipynb`**: Bayesian networks, hidden Markov models.
- [ ] **`01_bandits.ipynb`**: epsilon-greedy, UCB, Thompson sampling.
- [ ] **`02_mdp_and_dynamic_programming.ipynb`**: value and policy iteration.
- [ ] **`03_q_learning.ipynb`**: tabular methods, then DQN.
- [ ] **`04_policy_gradients.ipynb`**: REINFORCE, actor-critic, PPO.

---

## Phase 14: ML engineering

Folder: `13-ml-engineering/`

- [ ] **`01_project_structure.md`**: moving notebook code into modules, configuration.
- [ ] **`02_testing_code.ipynb`**: data tests, unit tests, behavioral tests.
- [ ] **`03_experiment_tracking.ipynb`**: parameters, metrics, artifacts (MLflow).
- [ ] **`04_data_and_model_versioning.md`**: DVC, model registry.
- [ ] **`05_model_serving.ipynb`**: serialization safety, batch and online inference, API, container.
- [ ] **`06_monitoring_and_drift.ipynb`**: covariate, label and concept drift; retraining triggers.
- [ ] **`07_scaling_data_and_training.ipynb`**: out-of-core processing, mixed precision, distributed training.
- [ ] **`08_inference_optimization.ipynb`**: pruning, distillation, quantization, latency measurement.

---

## Capstone projects

Folder: `14-projects/`. Each needs a problem statement, baseline, evaluation plan, error analysis and write-up.

| Project | After phase | Skills tested |
|---|---|---|
| House price regression | 4 | EDA, pipelines, regularization, diagnostics |
| Income or churn classification | 6, 9 | Boosting, calibration, interpretability, fairness |
| Customer segmentation | 7 | Clustering, validation, communication |
| Demand forecasting | 8 | Temporal validation, leakage control |
| Image classifier | 11 | Transfer learning, error analysis |
| Document question answering | 12 | Retrieval, evaluation |
| Deployed model with monitoring | 14 | Full lifecycle |

---

## Suggested order

1. **Now:** Phase 0.
2. **Next five notebooks:**
   1. `05-evaluation/01_data_splitting.ipynb`
   2. `05-evaluation/02_data_leakage.ipynb`
   3. `05-evaluation/05_classification_metrics.ipynb`
   4. `05-evaluation/03_cross_validation.ipynb`
   5. `04-feature-engineering/05-pipelines/01_sklearn_pipelines.ipynb`
3. **Core:** rest of Phases 2 and 3, then Phases 4 to 7. Study Phase 1 topics alongside, just before they are needed.
4. **Applied:** Phases 8 and 9, with two capstones.
5. **Deep learning:** Phases 10 to 12 in order.
6. **Specialize:** Phase 13 as interest dictates. Start Phase 14 habits early and finish it with the deployment capstone.

A topic is done when you can explain it without notes, implement its core, say when it fails, and show a held-out result against a baseline.
