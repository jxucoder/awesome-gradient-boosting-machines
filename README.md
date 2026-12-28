# Awesome Gradient Boosting Machines

[![Awesome](https://awesome.re/badge.svg)](https://awesome.re)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/jxucoder/awesome-gradient-boosting-machines/pulls)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> A comprehensive collection of gradient boosting libraries, cutting-edge research, practical tutorials, and industry resources—your one-stop guide to mastering GBMs.

<p align="center">
  <img width="700" src="assets/Gemini_Generated_Image_km0rzukm0rzukm0r.jpeg" alt="Gradient Boosting Machines">
</p>

From Kaggle competitions to production ML systems, gradient boosting machines dominate tabular data. This list tracks the ecosystem: battle-tested implementations, state-of-the-art papers from top venues (NeurIPS, ICML, ICLR), and resources to level up your GBM skills.

---

## Contents

- [Implementations](#implementations)
  - [XGBoost](#xgboost)
  - [LightGBM](#lightgbm)
  - [CatBoost](#catboost)
  - [Other Frameworks](#other-frameworks)
- [Research Papers](#research-papers)
  - [2026](#2026)
  - [2025](#2025)
  - [2024](#2024)
  - [2023](#2023)
  - [2022](#2022)
  - [2021](#2021)
  - [2020](#2020)
  - [2019](#2019)
  - [2018](#2018)
  - [2017](#2017)
  - [2016](#2016)
  - [2015](#2015)
  - [Foundational Papers](#foundational-papers)
- [Tutorials & Guides](#tutorials--guides)
- [Interpretability & Explainability](#interpretability--explainability)
- [Blog Posts](#blog-posts)
- [Videos & Talks](#videos--talks)
- [Books](#books)
- [Benchmarks & Comparisons](#benchmarks--comparisons)
- [Related Awesome Lists](#related-awesome-lists)
- [Workshops](#workshops)
- [2026 Conferences](#2026-conferences)
- [Contributing](#contributing)

---

## Implementations

### XGBoost

- [XGBoost](https://github.com/dmlc/xgboost) - Scalable, portable, and distributed gradient boosting library. ⭐ 28k+
  - **v3.4 (2026)**: Vector-leaf `hist` trees are feature-complete but still experimental, including categorical features, DART, monotonic and interaction constraints, and distributed multi-label training. Quantile regression and absolute error use smooth leaf-value approximations. Default Python and JVM binaries on Linux and Windows are built with CUDA 13.3; `xgboost-cu12` remains available for CUDA 12.9.
  - **v3.0 (2025)**: Reworked external-memory training (`ExtMemQuantileDMatrix`) on CPU and GPU, with GPU external memory cached in host memory, plus Spark external-memory support.
  - **v2.0+ (2023)**: Improved memory usage, vector-leaf tree methods, and PySpark support.
- [XGBoost Documentation](https://xgboost.readthedocs.io/) - Official documentation with tutorials and API reference.
- [XGBoost Python Package](https://pypi.org/project/xgboost/) - Python wrapper for XGBoost.
- [XGBoost4J-Spark](https://xgboost.readthedocs.io/en/stable/jvm/xgboost4j_spark_tutorial.html) - XGBoost integration with Apache Spark.

### LightGBM

- [LightGBM](https://github.com/lightgbm-org/LightGBM) - A fast, distributed, high-performance gradient boosting framework by Microsoft. ⭐ 18k+
  - **v4.7 (2026)**: Polars and Apache Arrow inputs, ROCm/HIP device support, and multi-GPU CUDA training via NCCL. Development moved from `microsoft/LightGBM` to `lightgbm-org/LightGBM`.
  - **v4.6 (2025)**: GPU linear tree support (`linear_tree=true` on GPU), NVIDIA Blackwell architecture support, and bagging by query for LambdaRank.
  - **v4.0+ (2023)**: Quantized training support, improved GPU performance, and new objectives.
- [LightGBM Documentation](https://lightgbm.readthedocs.io/) - Official documentation and tutorials.
- [LightGBM Python Package](https://pypi.org/project/lightgbm/) - Python wrapper for LightGBM.

### CatBoost

- [CatBoost](https://github.com/catboost/catboost) - A fast, scalable, high-performance gradient boosting on decision trees library by Yandex. ⭐ 9k+
  - **v1.2.9–1.2.10 (2026)**: Polars inputs, a CPU-only RMSPE metric and loss, and Apache Spark 4.0/4.1 support.
- [CatBoost Documentation](https://catboost.ai/docs/) - Official documentation with tutorials.
- [CatBoost Python Package](https://pypi.org/project/catboost/) - Python wrapper for CatBoost.
- [CatBoost Tutorials](https://github.com/catboost/tutorials) - Official tutorials and examples.

### Other Frameworks

- [NGBoost](https://github.com/stanfordmlgroup/ngboost) - Natural gradient boosting for probabilistic prediction by Stanford ML Group.
- [XGBoost-Distribution](https://github.com/CDonnerer/xgboost-distribution) - Probabilistic prediction with XGBoost via MLE. Like NGBoost but ~15x faster, with full XGBoost features (monotonic constraints, GPU). ⭐ 120+
- [XGBoostLSS](https://github.com/StatMixedML/XGBoostLSS) - Distributional gradient boosting extending XGBoost to model all parameters of 100+ distributions (location, scale, shape). Supports normalizing flows, mixture densities, and zero-inflated distributions. [[Paper](https://arxiv.org/abs/2304.03271)]
- [LightGBMLSS](https://github.com/StatMixedML/LightGBMLSS) - Distributional gradient boosting extending LightGBM. Model full conditional distributions with 50+ univariate distributions, normalizing flows, and mixture densities.
- [gamboostLSS](https://github.com/boost-R/gamboostLSS) - R package for boosting GAMLSS (Generalized Additive Models for Location, Scale, Shape). High-dimensional distributional regression with gradient boosting. [[JSS Paper](https://www.jstatsoft.org/article/view/v074i01)] ⭐ 70+
- [PGBM](https://github.com/elephaint/pgbm) - Probabilistic Gradient Boosting Machines with native GPU acceleration, auto-differentiation, and uncertainty estimates. Built on PyTorch/Numba.
- [GPBoost](https://github.com/fabsig/GPBoost) - Combines gradient boosting with Gaussian process and mixed effects models for spatial/grouped data. Handles random effects and spatial correlations. [[JMLR Paper](https://jmlr.org/papers/v23/20-322.html)] ⭐ 600+
- [GBNet](https://github.com/mthorrell/gbnet) - Integrates XGBoost/LightGBM with PyTorch for auto-differentiation of custom loss functions and hybrid neural network + GBM models. [[JOSS Paper](https://joss.theoj.org/papers/10.21105/joss.08047)]
- [Perpetual](https://github.com/deadsoul44/perpetual) - Hyperparameter-free gradient boosting that self-generalizes. Just set a `budget` parameter instead of tuning hyperparameters. Written in Rust with Python bindings.
- [GBDT-PL](https://github.com/GBDT-PL/GBDT-PL) - Gradient Boosting with Piece-Wise Linear Regression Trees. Accelerates convergence and optimized for SIMD parallelism. (Now available in LightGBM via `linear_tree=true`)
- [SGTB](https://github.com/bloomberg/sgtb) - Structured Gradient Tree Boosting for collective entity disambiguation by Bloomberg.
- [AugBoost](https://github.com/ptannor/augboost) - Gradient boosting with step-wise feature augmentation using neural networks. Creates new features during boosting iterations. [[IJCAI 2019 Paper](https://www.ijcai.org/proceedings/2019/0493.pdf)]
- [ThunderGBM](https://github.com/Xtra-Computing/thundergbm) - GPU-accelerated gradient boosting decision tree library.
- [GrowNet](https://github.com/sbadirli/GrowNet) - Gradient boosting with shallow neural networks as weak learners. Corrective step + dynamic learning rate. [[Paper](https://arxiv.org/abs/2002.07971)]
- [GRANDE](https://github.com/s-marton/GRANDE) - End-to-end gradient-based training of decision tree ensembles; differentiable soft trees. [[Paper](https://openreview.net/forum?id=XEFWBxi075)]
- [InterpretML / EBM](https://github.com/interpretml/interpret) - Microsoft's Explainable Boosting Machine - a glass-box model as accurate as black-box GBMs but fully interpretable. ⭐ 6k+
- [FLAML](https://github.com/microsoft/FLAML) - Microsoft's Fast and Lightweight AutoML library with efficient GBM hyperparameter tuning. ⭐ 4k+
- [AutoGluon-Tabular](https://github.com/autogluon/autogluon) - Amazon's AutoML that ensembles multiple GBMs (XGBoost, LightGBM, CatBoost) for state-of-the-art tabular performance. ⭐ 8k+
- [AutoXGB](https://github.com/abhishekkrthakur/autoxgb) - XGBoost + Optuna: auto train, tune, and serve XGBoost models directly from CSV. By Kaggle Grandmaster Abhishek Thakur. ⭐ 725+
- [PyTabKit](https://github.com/dholzmueller/pytabkit) - Pre-tuned defaults, ensembling, and meta-tuned configurations for GBDTs (XGBoost, LightGBM, CatBoost) and tabular MLPs (RealMLP, TabM). [[NeurIPS 2024 Paper](https://arxiv.org/abs/2407.04491)] ⭐ 350+
- [TabICL](https://github.com/soda-inria/tabicl) - Scalable tabular foundation model for in-context learning (up to million-scale datasets in TabICLv2), rivaling and ensembling with GBDTs without per-dataset tuning. [[ICML 2025 Paper](https://arxiv.org/abs/2502.05564)] ⭐ 600+
- [FIPE](https://github.com/eminyous/fipe) - Functionally-Identical Pruning of Boosted Tree Ensembles; prunes trained tree ensembles into smaller, faster models certified to produce identical predictions across the entire feature space. [[AAAI 2025 Paper](https://arxiv.org/abs/2408.16167)]
- [Yggdrasil Decision Forests (YDF)](https://github.com/google/yggdrasil-decision-forests) - Google's production-grade C++ and Python library for training, serving, and interpreting decision forest models (Gradient Boosted Trees, Random Forests, CART) with ultra-fast inference. ⭐ 1k+
- [Treelite](https://github.com/dmlc/treelite) - Universal model exchange and serialization format for decision tree ensembles (XGBoost, LightGBM, scikit-learn) by DMLC. ⭐ 1k+
- [TL2cgen](https://github.com/dmlc/tl2cgen) - Model compiler that compiles decision tree ensembles into C code for optimized, dependency-free deployment.
- [Scikit-learn HistGradientBoosting](https://scikit-learn.org/stable/modules/ensemble.html#histogram-based-gradient-boosting) - Fast histogram-based GBM inspired by LightGBM, native to scikit-learn.
- [Scikit-learn GradientBoosting](https://scikit-learn.org/stable/modules/ensemble.html#gradient-boosting) - Classic gradient boosting implementation in scikit-learn.
- [H2O GBM](https://docs.h2o.ai/h2o/latest-stable/h2o-docs/data-science/gbm.html) - H2O's gradient boosting machine implementation.
- [TensorFlow Decision Forests](https://www.tensorflow.org/decision_forests) - Decision forest algorithms including gradient boosted trees in TensorFlow.
- [RAPIDS cuML](https://github.com/NVIDIA/cuml) - GPU machine learning library including XGBoost/gradient boosting support.
- [SnapML](https://research.ibm.com/projects/snap-machine-learning) - IBM's library for training generalized linear models and gradient boosting machines (archived).
- [PyGBM](https://github.com/ogrisel/pygbm) - Experimental gradient boosting machines in Python (archived).

---

## Research Papers

### 2026

- **A Case for Library-Level k-Means Binning in Histogram Gradient-Boosted Trees** (ICLR 2026)
  - Labovich, A.
  - [[Paper](https://www.iclr.cc/virtual/2026/poster/10014017)]
  - *Replaces quantile binning with k-means discretization in histogram GBDTs; proves worst-case explained variance optimality for Lipschitz functions and achieves up to 55% MSE reduction on skewed regression datasets.*

- **NSR-Boost: A Neuro-Symbolic Residual Boosting Framework for Industrial Legacy Models** (KDD 2026)
  - Dai, Z., Ma, D., Tong, J., Han, M., Yang, J., Liu, H., et al.
  - [[Paper](https://arxiv.org/abs/2601.10457)]
  - *Non-intrusive residual boosting framework that repairs frozen production GBDTs using LLM-generated symbolic expert functions and Bayesian optimization without LLM inference overhead at serving time.*

- **Practical Anonymous Two-Party Gradient Boosting Decision Tree** (IEEE S&P 2026)
  - Huang, C., Zhang, F., Du, M., Chow, S. S. M., Chen, H., Rao, H., et al.
  - [[Paper](https://arxiv.org/abs/2605.26903)]
  - *Trains a GBDT on vertically partitioned features without revealing which record identifiers the two parties share.*

- **What Functions Does XGBoost Learn?** (arXiv 2026)
  - Ki, D., & Guntuboyina, A.
  - [[Paper](https://arxiv.org/abs/2601.05444)]
  - *Characterizes the function class optimized by XGBoost as an infinite ensemble of bounded-depth trees, with a penalty that generalizes its L1 regularization.*

- **Statistical Inference for Explainable Boosting Machines** (arXiv 2026)
  - Fang, H., Tan, K., Pipping-Gamon, J., & Hooker, G.
  - [[Paper](https://arxiv.org/abs/2601.18857)]
  - *Inference for EBM univariate shape functions that uses Boulevard regularization (a moving average of trees) instead of bootstrap resampling.*

- **ZKBoost: Zero-Knowledge Verifiable Training for XGBoost** (arXiv 2026)
  - Melissaris, N., Polychroniadou, A., Takahashi, A., Weng, C., & Xu, J.
  - [[Paper](https://arxiv.org/abs/2602.04113)]
  - *Zero-knowledge proof of XGBoost training on a committed dataset, without revealing that dataset.*

- **TabICLv2: A Better, Faster, Scalable, and Open Tabular Foundation Model** (arXiv 2026)
  - Qu, J., Holzmüller, D., Varoquaux, G., & Le Morvan, M.
  - [[Paper](https://arxiv.org/abs/2602.11139)] [[Code](https://github.com/soda-inria/tabicl)]
  - *Open tabular foundation model for classification and regression with scalable attention softmax and Muon pretraining; scales to million-row datasets and outperforms tuned GBDTs and RealTabPFN-2.5 on TabArena and TALENT.*

- **LoBoost: Fast Model-Native Local Conformal Prediction for Gradient-Boosted Trees** (arXiv 2026)
  - Santos, V. S., Coscrato, V., Cabezas, L. M. C., Izbicki, R., & Ramos, T. R.
  - [[Paper](https://arxiv.org/abs/2602.22432)]
  - *Model-native local conformal prediction that reuses fitted GBDT leaf-index prefixes to define multiscale calibration groups without auxiliary models or retraining.*

- **XGenBoost: Synthesizing Small and Large Tabular Datasets with XGBoost** (arXiv 2026)
  - Achterberg, J., Haas, M., van Dijk, B., & Spruit, M.
  - [[Paper](https://arxiv.org/abs/2603.06904)]
  - *Generative tabular models built from XGBoost: a diffusion model that uses trees as the score estimator, and a hierarchical autoregressive model whose conditionals are XGBoost classifiers.*

- **Gradient Regularized Newton Boosting Trees with Global Convergence** (NeurIPS 2026)
  - Zozoulenko, N., Falkowski, D., Cass, T., & Gonon, L.
  - [[Paper](https://arxiv.org/abs/2605.00581)]
  - *Analyzes inexact Newton boosting on Hilbert spaces and introduces Restricted Newton Descent, a globally convergent GBDT step that recovers standard second-order tree boosting as a special case.*

- **Pocket Foundation Models: Distilling TFMs into CPU-Ready Gradient-Boosted Trees** (arXiv 2026)
  - Tanna, A., Bouarour, N., Bouadi, M., Sankarapu, V. K., & Seth, P.
  - [[Paper](https://arxiv.org/abs/2605.18654)]
  - *Distills a tabular foundation model into an XGBoost or CatBoost student, using stratified out-of-fold teacher labels so in-context teachers do not leak training labels.*

- **PINE: Pruning Boosted Tree Ensembles with Conformal In-Distribution Prediction Equivalence** (arXiv 2026)
  - Yajima, H., & Matsui, Y.
  - [[Paper](https://arxiv.org/abs/2605.28068)]
  - *Prunes a boosted tree ensemble while keeping predictions equivalent on the training distribution under a conformal criterion.*

- **Spectrally Deconfounded Gradient Boosting** (arXiv 2026)
  - Nava, A., Bühlmann, P., & Sigrist, F.
  - [[Paper](https://arxiv.org/abs/2607.09371)]
  - *Replaces squared error with a spectral loss so boosting learns more slowly along covariate directions associated with dense hidden confounding.*

- **Parallel Gradient Boosting for Flexible Estimation of Conditional Distributions** (arXiv 2026)
  - Chapelle, R., Vayatis, N., Falissard, B., & Sedki, M.
  - [[Paper](https://arxiv.org/abs/2607.13550)]
  - *Multi-output gradient boosting using a shared descent direction across targets; trains a single base learner per iteration for multiple quantile regression, achieving orders-of-magnitude speedups over standard GBDTs.*

- **Double Descent in Gradient Boosting Decision Trees via Split-Candidate Scaling** (arXiv 2026)
  - Kanoh, R.
  - [[Paper](https://arxiv.org/abs/2608.03111)]
  - *Identifies the split-candidate budget as an operational capacity axis for GBDTs; demonstrates and explains test-error double descent across XGBoost, LightGBM, and CatBoost via an empirical tree-kernel diagnostic.*

- **Convolution Smoothed Quantile Regression for XGBoost** (arXiv 2026)
  - Yao, M., & Franklin, M.
  - [[Paper](https://arxiv.org/abs/2608.15290)]
  - *Adds a convolution-smoothed quantile loss to XGBoost so split finding keeps a Hessian while estimating conditional quantiles, CDFs, and exceedances.*

- **Leaf Values as Coordinates: Exact Contrastive Explanation for Gradient-Boosted Ensembles** (arXiv 2026)
  - Luzio, E.
  - [[Paper](https://arxiv.org/abs/2608.19127)]
  - *Treats each tree's leaf value as a coordinate so the gap between two predictions is an exact sparse contrast, and builds recourse on that representation.*

- **qshap: Fast Shapley Decomposition of R² for Gradient-Boosted Trees** (arXiv 2026)
  - Jiang, Z., Zhang, M., & Zhang, D.
  - [[Paper](https://arxiv.org/abs/2608.24104)]
  - *Decomposes a GBDT's R² into per-feature Shapley contributions from the quadratic loss of each observation; implementations are provided for R and Python.*

- **Sparse Oblique Rule Boosting for Simpler Additive Rule Ensembles** (arXiv 2026)
  - Behzadimanesh, S., Le Bodic, P., Webb, G. I., & Boley, M.
  - [[Paper](https://arxiv.org/abs/2609.06426)] [[Code](https://github.com/shahrzaddii/obliqueruleboosting)]
  - *Gradient-boosts additive rules whose conditions are sparse linear inequalities, so decision regions can be oblique polyhedra rather than axis-aligned boxes.*

- **NPBoost: Neural Processes with Gradient-Boosted Fixed Effects** (arXiv 2026)
  - Nava, A., Rölli, K., Begic, A., & Sigrist, F.
  - [[Paper](https://arxiv.org/abs/2609.28122)] [[Code](https://github.com/ken-r/npboost)]
  - *Jointly boosts a tree ensemble of fixed effects shared across tasks with Neural Process random effects for tabular meta-learning.*

- **CERBO: Certified Recourse at a Requested Rate for Gradient-Boosted Trees** (arXiv 2026)
  - Hossain, F. S., Fuad, T. R., Hasnat, M. Z. B., Jahin, M. A., & Parvez, M. R.
  - [[Paper](https://arxiv.org/abs/2611.03222)]
  - *Trains a GBDT toward a requested recourse rate and certifies a within-budget action for each training sample, extending the bounds used by RABIT.*

- **CRAFT-GBM: Selecting Best Features for Gradient-Boosted Machine Learning** (arXiv 2026)
  - Kuok, B., Zhou, Y., Xuan, Y., Li, S., & Huang, K. W.
  - [[Paper](https://arxiv.org/abs/2611.11914)] [[Code](https://github.com/basilkuok/CRAFT-GBM)]
  - *Native LightGBM extension that chooses which features to search each boosting round from confidence bounds on past split gains, instead of a fixed subsampling fraction.*

- **Generalized Adaptive Boosting and the Geometry of Mistakes** (arXiv 2026)
  - Bressan, M., Brukhim, N., Cesa-Bianchi, N., Esposito, E., Mansour, Y., Moran, S., et al.
  - [[Paper](https://arxiv.org/abs/2611.12696)]
  - *Characterizes which joint false-positive and false-negative weak-learning regions can be boosted, and gives an adaptive algorithm that does not need the region known in advance.*

- **MammothDP: Private Boosted Decision Trees Ready for Trusted Hardware and Leakage-free Hyperparameters** (arXiv 2026)
  - Kirschte, M., Peinemann, T., Kostiainen, K., Wichelmann, J., Eisenbarth, T., & Mohammadi, E.
  - [[Paper](https://arxiv.org/abs/2611.14317)] [[Code](https://github.com/kirschte/MammothDP)]
  - *Differentially private boosted trees for trusted execution environments, with timing-side-channel hardening, early stopping that spends no extra privacy budget, and rollback protection that stays safe under those timing attacks.*

- **A General Closed-Form Asymptotic Adaptive Step-Length Scheme for Balanced Gradient Boosting in Distributional Regression** (arXiv 2026)
  - Wu, Q., Daub, A., Klinkhammer, H., & Mayr, A.
  - [[Paper](https://arxiv.org/abs/2612.01478)]
  - *Gives closed-form asymptotic approximations to the optimal step lengths when gradient boosting updates several GAMLSS parameters, avoiding numerical line search for arbitrary distribution parameters.*

- **A Spectral View on Statistical Boosting with Shrunk Optimal Step Lengths** (arXiv 2026)
  - Daub, A., Säfken, B., & Bergherr, E.
  - [[Paper](https://arxiv.org/abs/2612.07325)]
  - *Proves that, for penalized least-squares base-learners in L2 boosting, the optimal step length increases linearly with the penalty under stated conditions, and that shrunk optimal and fixed step lengths can yield approximately the same model.*

- **Directed Kernel Regression of Gradient Boosted Decision Tree Margins for Spatiotemporal Forecasting** (arXiv 2026)
  - Waters, E. K., Mengersen, K., Abolghasemi, M., Mathews, K. L., & Helmstedt, K.
  - [[Paper](https://arxiv.org/abs/2612.40352)]
  - *KERMIT-Boost adapts XGBoost for spatiotemporal forecasting by kernel-weighted regression of earlier neighboring margins, applied both after fitting and inside the boosting objective.*

### 2025

- **Gradient Boosting Reinforcement Learning** (ICML 2025)
  - Fuhrer, B., Tessler, C., & Dalal, G.
  - [[Paper](https://proceedings.mlr.press/v267/fuhrer25a.html)]
  - *Adapts GBT to RL tasks, outperforming neural networks on structured/categorical data with better OOD robustness.*

- **TabICL: A Tabular Foundation Model for In-Context Learning on Large Data** (ICML 2025)
  - Qu, J., Holzmüller, D., Varoquaux, G., & Le Morvan, M.
  - [[Paper](https://arxiv.org/abs/2502.05564)] [[Code](https://github.com/soda-inria/tabicl)]
  - *Column-then-row attention architecture for tabular in-context learning; scales to 500k samples, runs up to 10x faster than TabPFNv2, and outperforms CatBoost on large datasets.*

- **Robust-Multi-Task Gradient Boosting** (ICML 2025)
  - Emami, S., Martínez-Muñoz, G., & Hernández-Lobato, D.
  - [[Paper](https://arxiv.org/abs/2507.11411)]
  - *R-MTGB framework that models task heterogeneity, detects outlier tasks, and promotes knowledge transfer.*

- **Gradient Boosted Mixed Models** (ICML 2025)
  - Prevett, M. L., Hui, F. K. C., Tho, Z. Y., Welsh, A. H., & Westveld, A. H.
  - [[Paper](https://arxiv.org/abs/2511.00217)]
  - *GBMixed extends boosting to jointly estimate mean and variance components for clustered data.*

- **Inductive Inference of Gradient-Boosted Decision Trees on Graphs** (ICML 2025)
  - Vandervorst, F., Deprez, B., Verbeke, W., & Verdonck, T.
  - [[Paper](https://arxiv.org/abs/2510.05676)]
  - *Graph gradient boosting machine (G-GBM) for supervised learning on heterogeneous/dynamic graphs.*

- **Quadratic Upper Bound for Boosting Robustness** (ICML 2025)
  - You, E., & Lee, H. W.
  - [[Paper](https://proceedings.mlr.press/v267/you25a.html)]
  - *Theoretical insights into stability and performance of gradient boosting algorithms.*

- **Statistical Inference for Gradient Boosting Regression** (NeurIPS 2025)
  - Fang, H., Tan, K., & Hooker, G.
  - [[Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/2f383b17f62bb308b50f20b4e679c9de-Paper-Conference.pdf)] [[Code](https://github.com/Fangbaixiangmomo/BRATs)]
  - *Unified framework for statistical inference with dropout and parallel training; establishes central limit theorem for boosting.*

- **Fréchet Geodesic Boosting** (NeurIPS 2025)
  - Zhou, Y., Iao, S. I., & Müller, H. G.
  - [[Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/67f9df1f68de7ae7da540b89c99ed44b-Paper-Conference.pdf)]
  - *FGBoost extends gradient boosting to non-Euclidean outputs in geodesic metric spaces (distributions, networks, SPD matrices) using geodesics as residual proxies and introduces geometric SHAP values.*

- **Learning Gradient Boosted Decision Trees with Algorithmic Recourse** (NeurIPS 2025)
  - Kanamori, K., Kobayashi, K., & Takagi, T.
  - [[Paper](https://papers.neurips.cc/paper_files/paper/2025/file/6ecd51685e2d765bc0ad32a2e73faf62-Paper-Conference.pdf)]
  - *RABIT trains and post-processes GBDTs with a Taylor-expanded recourse loss upper bound, guaranteeing executable recourse actions with PAC-style theoretical guarantees.*

- **MorphBoost: Self-Organizing Universal Gradient Boosting with Adaptive Tree Morphing** (NeurIPS 2025)
  - Kriuk, B.
  - [[Paper](https://arxiv.org/abs/2511.13234)]
  - *Self-organizing tree structures that dynamically adjust splitting behavior during training.*

- **GIT-BO: High-Dimensional Bayesian Optimization with Tabular Foundation Models** (NeurIPS 2025)
  - [[Paper](https://arxiv.org/abs/2505.20685)]
  - *Uses pre-trained tabular models as surrogate with gradient info for high-dimensional optimization.*

- **NRGBOOST: Energy-Based Generative Boosted Trees** (ICLR 2025)
  - Bravo, J.
  - [[Paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/beca256c79944fa6f31ef4383b9a731a-Paper-Conference.pdf)]
  - *Energy-based generative boosting analogous to XGBoost's second-order boosting; enables generative modeling on tabular data.*

- **Decision Trees That Remember: Recurrent Decision Trees with Memory** (ICLR 2025)
  - Marton, S., Schneider, M., Brinkmann, J., Lüdtke, S., Bartelt, C., & Stuckenschmidt, H.
  - [[Paper](https://openreview.net/forum?id=ReMeDe)]
  - *ReMeDe Trees: recurrent decision trees with memory for sequential data and long-term dependencies.*

- **Boosting Methods for Interval-Censored Data** (ICLR 2025)
  - Bian, Y., Yi, G. Y., & He, W.
  - [[Paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/82a0696bea2c4ebf726fc796eaca7a55-Paper-Conference.pdf)] [[Code](https://github.com/krisyuanbian/L2BOOST-IC)]
  - *Nonparametric boosting for regression/classification with interval-censored data; L2Boost-CUT and L2Boost-IMP algorithms.*

- **Online Gradient Boosting Decision Tree: In-Place Updates for Efficient Adding/Deleting Data** (arXiv 2025)
  - Lin, H., Chung, J. W., Lao, Y., & Zhao, W.
  - [[Paper](https://arxiv.org/abs/2502.01634)]
  - *Online GBDT with in-place updates for adding and deleting training data.*

- **Free Lunch in the Forest: Functionally-Identical Pruning of Boosted Tree Ensembles** (AAAI 2025)
  - Emine, Y., Forel, A., Malek, I., & Vidal, T.
  - [[Paper](https://arxiv.org/abs/2408.16167)] [[Code](https://github.com/eminyous/fipe)]
  - *FIPE algorithm using an optimization model and adversarial separation oracle to prune boosted tree ensembles into smaller models certified to have identical predictions across the entire feature space.*

- **GAdaBoost: Efficient and Robust AdaBoost Based on Granular-Ball Structure** (AAAI 2025)
  - Xie, Q., et al.
  - [[Paper](https://arxiv.org/abs/2506.02390)]
  - *Two-stage framework using granular-ball data compression; robust under noisy conditions for multiclass classification.*

- **Additive Model Boosting: New Insights and Path(ologie)s** (AISTATS 2025)
  - Schulte, R., & Rügamer, D.
  - [[Paper](https://proceedings.mlr.press/v258/schulte25a.html)]
  - *Analyzes convergence properties and optimization pathologies when boosting generalized additive models and component-wise learners.*

- **Fast Calculation of Feature Contributions in Boosting Trees** (UAI 2025)
  - Jiang, Z., Zhang, M., & Zhang, D.
  - [[Paper](https://arxiv.org/abs/2407.03515)]
  - *Accelerates exact feature attribution and contribution computation in large gradient-boosted tree ensembles.*

- **Representation Learning for Tabular Data: A Comprehensive Survey** (arXiv 2025)
  - Jiang, J. P., Liu, S. Y., Cai, H. R., Zhou, Q. L., & Ye, H. J.
  - [[Paper](https://arxiv.org/abs/2504.16109)] [[Code](https://github.com/LAMDA-Tabular/Tabular-Survey)]
  - *Comprehensive survey covering specialized, transferable, and foundation models for tabular data; compares DNNs vs GBDTs with taxonomy of representation learning strategies.*

- **TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling** (ICLR 2025)
  - Gorishniy, Y., Kotelnikov, A., & Babenko, A.
  - [[Paper](https://arxiv.org/abs/2410.24210)] [[Code](https://github.com/yandex-research/tabm)]
  - *Simple MLP-based architecture with parameter-efficient ensembling; competitive with GBDTs while being much simpler than other deep tabular methods.*

- **TabPFN v2: Accurate Predictions on Small Data with a Tabular Foundation Model** (Nature 2025)
  - Hollmann, N., Müller, S., Purucker, L., Krishnakumar, A., Körfer, M., Hoo, S. B., et al.
  - [[Paper](https://www.nature.com/articles/s41586-024-08328-6)] [[Code](https://github.com/PriorLabs/TabPFN)]
  - *Tabular foundation model achieving state-of-the-art on small datasets; extends TabPFN with improved scaling and ensembling.*

- **TabArena: A Living Benchmark for Machine Learning on Tabular Data** (NeurIPS 2025)
  - Erickson, N., Purucker, L., Tschalzev, A., Holzmüller, D., Desai, P. M., Salinas, D., & Hutter, F.
  - [[Paper](https://arxiv.org/abs/2506.16791)] [[Code](https://tabarena.ai)]
  - *Living benchmark with continuous updates; tracks performance of GBDTs vs deep learning on tabular tasks.*

- **TabReD: Analyzing Pitfalls and Filling the Gaps in Tabular Deep Learning Benchmarks** (ICLR 2025)
  - Rubachev, I., Kartashev, N., Gorishniy, Y., & Babenko, A.
  - [[Paper](https://arxiv.org/abs/2406.19380)] [[Code](https://github.com/yandex-research/tabred)]
  - *Identifies critical pitfalls in tabular benchmarks; introduces new datasets with temporal train-test splits where GBDTs maintain advantages.*

- **LLM-Boost & PFN-Boost: Transformers Boost the Performance of Decision Trees on Tabular Data** (arXiv 2025)
  - [[Paper](https://arxiv.org/abs/2502.02672)] [[Code](https://github.com/MayukaJ/LLM-Boost)]
  - *Hybrid ensembles combining TabPFN/LLMs with decision trees; transformers boost tree performance across sample sizes.*

- **Beta: TabPFN Unleashed - A Scalable and Effective Solution to Tabular Classification** (arXiv 2025)
  - [[Paper](https://arxiv.org/abs/2502.02527)]
  - *Scales TabPFN to larger datasets; maintains competitive performance with GBDTs on bigger tabular problems.*

- **GReaTER: Generate Realistic Tabular Data after Data Enhancement and Reduction** (ICDE 2025 Workshop)
  - Kwok, T. S. T., Wang, C. H., & Cheng, G.
  - [[Paper](https://arxiv.org/abs/2503.15564)]
  - *Extends GReaT framework with semantic enhancement and cross-table connections for multi-table synthesis using LLMs.*

### 2024

- **A Closer Look at Deep Learning Methods on Tabular Datasets** (arXiv 2024)
  - Ye, H. J., Liu, S. Y., Cai, H. R., Zhou, Q. L., & Zhan, D. C.
  - [[Paper](https://arxiv.org/abs/2407.00956)] [[Code](https://github.com/LAMDA-Tabular/TALENT)]
  - *TALENT benchmark with 300+ datasets; shows GBDTs remain strong baselines while pretrained tabular models are closing the gap. Introduces TALENT-tiny (45 datasets) for rapid evaluation.*

- **Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data** (NeurIPS 2024)
  - Holzmüller, D., Grinsztajn, L., & Steinwart, I.
  - [[Paper](https://arxiv.org/abs/2407.04491)] [[Code](https://github.com/dholzmueller/pytabkit)]
  - *Proposes well-tuned default hyperparameters for GBDTs and MLPs; shows proper tuning closes gap between methods.*

- **GRANDE: Gradient-Based Decision Tree Ensembles for Tabular Data** (ICLR 2024)
  - Marton, S., Lüdtke, S., Bartelt, C., & Stuckenschmidt, H.
  - [[Paper](https://openreview.net/forum?id=XEFWBxi075)] [[Code](https://github.com/s-marton/GRANDE)]
  - *End-to-end gradient-based training of decision tree ensembles; combines differentiability of neural nets with interpretability of trees.*

- **HyperFast: Instant Classification for Tabular Data** (AAAI 2024)
  - Bonet, D., Mas Montserrat, D., Giró-i-Nieto, X., & Ioannidis, A. G.
  - [[Paper](https://ojs.aaai.org/index.php/AAAI/article/view/28988)] [[Code](https://github.com/AI-sandbox/HyperFast)]
  - *Meta-learned hypernetwork for instant tabular classification; no training needed on new datasets.*

- **A Data-Centric Perspective on Evaluating Machine Learning Models for Tabular Data** (NeurIPS 2024)
  - Tschalzev, A., Marton, S., Lüdtke, S., Bartelt, C., & Stuckenschmidt, H.
  - [[Paper](https://arxiv.org/abs/2407.02112)] [[Code](https://github.com/atschalz/dc_tabeval)]
  - *Data-centric benchmark examining how dataset properties affect GBDT vs DNN performance; provides guidelines for model selection.*

- **PEMBOT: Pareto-Ensembled Multi-task Boosted Trees** (KDD 2024)
  - Swamy, G., Saladi, A., Das, A., & Niranjan, S.
  - [[Paper](https://dl.acm.org/doi/10.1145/3637528.3671574)]
  - *Multi-task gradient boosted trees optimizing Pareto-efficient trade-offs across competing objectives in large-scale industrial ranking and recommendation.*

- **Uplift Modelling via Gradient Boosting** (KDD 2024)
  - Ibragimov, B., & Vakhrushev, A.
  - [[Paper](https://dl.acm.org/doi/10.1145/3637528.3672009)]
  - *Direct gradient boosting framework for causal uplift modeling and individual treatment effect estimation.*

- **Fine-Tuned In-Context Learning Transformers are Excellent Tabular Data Classifiers** (arXiv 2024)
  - den Breejen, F., Bae, S., Cha, S., & Yun, S. Y.
  - [[Paper](https://arxiv.org/abs/2405.13396)]
  - *Introduces TabForestPFN, pretraining in-context tabular transformers on tree-generated synthetic datasets with complex decision boundaries.*

- **GTL: From Supervised to Generative - A Novel Paradigm for Tabular Deep Learning with LLMs** (KDD 2024)
  - [[Paper](https://dl.acm.org/doi/abs/10.1145/3637528.3671975)] [[Code](https://github.com/microsoft/Industrial-Foundation-Models)]
  - *Microsoft's generative approach to tabular learning; LLM-based predictions competitive with GBDTs.*

- **Optimal Parallelization of Boosting** (arXiv 2024)
  - da Cunha, A., Høgsgaard, M. M., & Larsen, K. G.
  - [[Paper](https://arxiv.org/abs/2408.16653)]
  - *Establishes tight lower bounds on the parallel complexity of boosting; presents algorithm matching bounds across the full rounds vs. work spectrum.*

- **TabR: Tabular Deep Learning Meets Nearest Neighbors** (ICLR 2024)
  - Gorishniy, Y., Rubachev, I., Kartashev, N., Shlenskii, D., Kotelnikov, A., & Babenko, A.
  - [[Paper](https://arxiv.org/abs/2307.14338)] [[Code](https://github.com/yandex-research/tabular-dl-tabr)]
  - *Retrieval-augmented deep learning for tabular data; competitive with tuned GBMs.*

- **MSBoost: Using Model Selection with Multiple Base Estimators for Gradient Boosting** (Preprint 2024)
  - [[Paper](https://openreview.net/forum?id=kOPkwjk4WH)]
  - *Heterogeneous base learners: trains multiple model types in parallel per boosting round, selects best. Strong on small/noisy datasets.*

### 2023

- **When Do Neural Nets Outperform Boosted Trees on Tabular Data?** (NeurIPS 2023)
  - McElfresh, D., et al.
  - [[Paper](https://arxiv.org/abs/2305.02997)] [[Code](https://github.com/naszilla/tabzilla)]
  - *TabZilla meta-learning analysis on 36 datasets; identifies when neural nets beat GBDTs based on dataset characteristics.*

- **Orthogonal Gradient Boosting for Interpretable Additive Rule Ensembles** (NeurIPS 2023)
  - Yang, F., Le Bodic, P., Kamp, M., & Boley, M.
  - [[Paper](https://openreview.net/pdf?id=j2EaW49Rk7)]
  - *Orthogonal boosting for rule ensembles; produces interpretable additive models while maintaining predictive performance.*

- **TableShift: A Benchmark for Distribution Shift in Tabular Data** (NeurIPS 2023)
  - Gardner, J., et al.
  - [[Paper](https://arxiv.org/abs/2312.07577)] [[Code](https://github.com/mlfoundations/tableshift)]
  - *Benchmark for evaluating robustness to distribution shift; tests GBDTs vs deep learning under domain shift.*

- **A Benchmark of Categorical Encoders for Binary Classification** (NeurIPS 2023)
  - Cerda, P., & Varoquaux, G.
  - [[Paper](https://arxiv.org/abs/2307.09191)] [[Code](https://github.com/DrCohomology/EncoderBenchmarking)]
  - *Comprehensive benchmark of categorical encoders; guidance for feature engineering with GBDTs.*

- **TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second** (ICLR 2023)
  - Hollmann, N., Müller, S., Eggensperger, K., & Hutter, F.
  - [[Paper](https://arxiv.org/abs/2207.01848)] [[Code](https://github.com/PriorLabs/TabPFN)]
  - *Prior-data fitted network for small tabular tasks; no training needed, competitive with tuned GBMs.*

- **TabDDPM: Modelling Tabular Data with Diffusion Models** (ICML 2023)
  - Kotelnikov, A., Barber, D., & Babenko, A.
  - [[Paper](https://arxiv.org/abs/2209.15421)] [[Code](https://github.com/yandex-research/tab-ddpm)]
  - *Diffusion models for tabular data generation; state-of-the-art synthetic data quality.*

- **XTab: Cross-table Pretraining for Tabular Transformers** (ICML 2023)
  - Zhu, B., Shi, X., Erickson, N., Li, M., Karypis, G., & Shoaran, M.
  - [[Paper](https://arxiv.org/abs/2305.06090)] [[Code](https://github.com/BingzhaoZhu/XTab)]
  - *Federated pretraining across multiple tables; transferable representations for tabular data.*

- **Language Models are Realistic Tabular Data Generators** (ICLR 2023)
  - Borisov, V., Seßler, K., Leemann, T., Pawelczyk, M., & Kasneci, G.
  - [[Paper](https://arxiv.org/abs/2210.06280)] [[Code](https://github.com/tabularis-ai/be_great)]
  - *GReaT samples synthetic tabular rows from an autoregressive language model and can condition on any subset of features.*

- **T2G-Former: Organizing Tabular Features into Relation Graphs Promotes Heterogeneous Feature Interaction** (AAAI 2023)
  - Yan, J., Chen, J., Wu, Y., Chen, D. Z., & Wu, J.
  - [[Paper](https://arxiv.org/abs/2211.16887)] [[Code](https://github.com/jyansir/t2g-former)]
  - *Builds a relation graph over tabular features and uses it to guide a transformer; the paper evaluates the model against non-deep gradient-boosted decision trees.*

- **Yggdrasil Decision Forests: A Fast and Extensible Decision Forests Library** (KDD 2023)
  - Guillame-Bert, M., Bruch, S., Stotz, R., & Pfeifer, J.
  - [[Paper](https://arxiv.org/abs/2212.02934)] [[Code](https://github.com/google/yggdrasil-decision-forests)]
  - *Design of Google's library for training, serving, and interpreting decision forests, including gradient-boosted trees, with a Python API through TensorFlow Decision Forests.*

### 2022

- **MT-GBM: A Multi-Task Gradient Boosting Machine with Shared Decision Trees** (arXiv 2022)
  - Ying, Z., Xu, Z., Li, Z., Wang, W., & Meng, C.
  - [[Paper](https://arxiv.org/abs/2201.06239)]
  - *GBDT-based multi-task learning with shared tree structures; assigns multiple outputs per leaf and combines gradients across tasks.*

- **GWRBoost: A Geographically Weighted Gradient Boosting Method for Explainable Quantification of Spatially-Varying Relationships** (arXiv 2022)
  - Wang, H., Huang, Z., Yin, G., Bao, Y., Zhou, X., & Gao, Y.
  - [[Paper](https://arxiv.org/abs/2212.05814)]
  - *Combines GWR with gradient boosting for spatial heterogeneity; improves parameter estimation by 18.3% and reduces AICc by 67.3% vs. classic GWR.*

- **AGBoost: Attention-based Modification of Gradient Boosting Machine** (arXiv 2022)
  - Konstantinov, A., Utkin, L., & Kirpichenko, S.
  - [[Paper](https://arxiv.org/abs/2207.05724)]
  - *Assigns trainable attention weights to GBM iterations; learns to weight contribution of each boosting round.*

- **Elastic Gradient Boosting Decision Tree with Adaptive Iterations for Concept Drift Adaptation** (TKDE 2022)
  - Wang, K., Lu, J., Liu, A., Song, Y., Xiong, L., & Zhang, G.
  - [[Paper](https://ieeexplore.ieee.org/document/9678046)]
  - *Elastic GBDT that adapts to concept drift by adjusting iterations; robust in dynamic/streaming environments.*

- **Quantized Training of Gradient Boosting Decision Trees** (NeurIPS 2022)
  - Shi, Y., Ke, G., Chen, Z., Zheng, S., & Liu, T. Y.
  - [[Paper](https://openreview.net/forum?id=Cd-b50MZ0Gc)]
  - *Low-precision (2-3 bit) gradient quantization for GBDT; up to 2x speedup. Now in LightGBM.*

- **Why do tree-based models still outperform deep learning on tabular data?** (NeurIPS 2022)
  - Grinsztajn, L., Oyallon, E., & Varoquaux, G.
  - [[Paper](https://arxiv.org/abs/2207.08815)] [[Code](https://github.com/LeoGrin/tabular-benchmark)]
  - *Landmark benchmark: GBDTs beat DNNs on medium-sized tabular data due to irregular patterns and uninformative features.*

- **SAINT: Improved Neural Networks for Tabular Data via Row Attention and Contrastive Pre-Training** (NeurIPS 2022)
  - Somepalli, G., Goldblum, M., Schwarzschild, A., Bruss, C. B., & Goldstein, T.
  - [[Paper](https://arxiv.org/abs/2106.01342)] [[Code](https://github.com/somepago/saint)]
  - *Self-attention over both rows and columns; contrastive pre-training for tabular data.*

- **SketchBoost: Fast Gradient Boosted Decision Tree for Multioutput Problems** (arXiv 2022)
  - Iosipoi, L., & Vakhrushev, A.
  - [[Paper](https://arxiv.org/abs/2211.12858)] [[Code](https://github.com/sb-ai-lab/Py-Boost)]
  - *Approximates split scoring for high-dimensional multioutput GBDT. Integrated into Py-Boost; the authors report training speedups of up to over 40× with comparable accuracy.*

### 2021

- **Challenges and Opportunities of Building Fast GBDT Systems** (IJCAI 2021 Survey)
  - Wen, Z., Li, Q., He, B., & Cui, B.
  - [[Paper](https://www.ijcai.org/proceedings/2021/0632.pdf)]
  - *Comprehensive survey on parallel/distributed GBDT: multi-core CPUs, GPUs, clusters, federated learning, and privacy-preserving GBDTs.*

- **SGLB: Stochastic Gradient Langevin Boosting** (ICML 2021)
  - Ustimenko, A., & Prokhorenkova, L.
  - [[Paper](https://proceedings.mlr.press/v139/ustimenko21a.html)]
  - *Formulates gradient boosting as Langevin dynamics so global convergence guarantees cover multimodal losses, including 0-1 classification loss.*

- **Probabilistic Gradient Boosting Machines for Large-Scale Probabilistic Regression** (KDD 2021)
  - Sprangers, O., Schelter, S., & de Rijke, M.
  - [[Paper](https://arxiv.org/abs/2106.01682)] [[Code](https://github.com/elephaint/pgbm)]

- **TabNet: Attentive Interpretable Tabular Learning** (AAAI 2021)
  - Arik, S. Ö., & Pfister, T.
  - [[Paper](https://arxiv.org/abs/1908.07442)] [[Code](https://github.com/dreamquark-ai/tabnet)]
  - *Sparse attention for feature selection; interpretable DNN competitive with GBMs on some tasks.*

- **Revisiting Deep Learning Models for Tabular Data** (NeurIPS 2021)
  - Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A.
  - [[Paper](https://arxiv.org/abs/2106.11959)] [[Code](https://github.com/yandex-research/rtdl)]
  - *Introduces FT-Transformer; comprehensive benchmark comparing ResNet, MLP, Transformer architectures to GBMs on tabular data.*

- **Tabular Data: Deep Learning is Not All You Need** (arXiv 2021)
  - Shwartz-Ziv, R., & Armon, A.
  - [[Paper](https://arxiv.org/abs/2106.03253)]
  - *Benchmarks XGBoost against deep models on 11 datasets; XGBoost outperforms or matches DNNs, with much faster training and easier tuning.*

- **Well-tuned Simple Nets Excel on Tabular Datasets** (NeurIPS 2021)
  - Kadra, A., Lindauer, M., Hutter, F., & Grabocka, J.
  - [[Paper](https://arxiv.org/abs/2106.11189)]
  - *Cocktail of regularization techniques makes simple MLPs competitive with GBMs.*

- **DP-XGBoost: Private Machine Learning at Scale** (arXiv 2021)
  - Grammenos, A., Mendoza Smith, R., Crowcroft, J., & Mascolo, C.
  - [[Paper](https://arxiv.org/abs/2110.12770)]
  - *Extends XGBoost with differential privacy mechanisms for large-scale privacy-preserving training.*

- **Fed-EINI: An Efficient and Interpretable Inference Framework for Decision Tree Ensembles in Vertical Federated Learning** (BigData 2021)
  - Chen, X., Zhou, S., Yang, K., et al.
  - [[Paper](https://arxiv.org/abs/2105.09540)]
  - *Efficient and interpretable inference for tree ensembles in vertical federated learning scenarios.*

- **Net-DNF: Effective Deep Modeling of Tabular Data** (ICLR 2021)
  - Katzir, L., Elidan, G., & El-Yaniv, R.
  - [[Paper](https://openreview.net/forum?id=73WTGs96kho)]
  - *Neural architecture with inductive bias for DNF-like Boolean formulas over soft-threshold decision terms; promotes localized decisions on feature subsets, outperforms fully connected networks on tabular data.*

### 2020

- **From Local Explanations to Global Understanding with Explainable AI for Trees** (Nature Machine Intelligence 2020)
  - Lundberg, S. M., et al.
  - [[Paper](https://www.nature.com/articles/s42256-019-0138-9)] [[Code](https://github.com/shap/shap)]
  - *TreeSHAP: polynomial-time exact SHAP for trees. Global feature importance, dependence plots, and interaction detection.*

- **Survival Regression with Accelerated Failure Time Model in XGBoost** (JCGS 2022, arXiv 2020)
  - Barnwal, A., Cho, H., & Hocking, T.
  - [[Paper](https://arxiv.org/abs/2006.04920)] [[Code](https://xgboost.readthedocs.io/en/stable/tutorials/aft_survival_analysis.html)]
  - *First GPU-accelerated AFT model; supports right/left/interval censoring for survival analysis. Now in XGBoost.*

- **NGBoost: Natural Gradient Boosting for Probabilistic Prediction** (ICML 2020)
  - Duan, T., Avati, A., Ding, D. Y., Basu, S., Ng, A. Y., & Schuler, A.
  - [[Paper](https://arxiv.org/abs/1910.03225)] [[Code](https://github.com/stanfordmlgroup/ngboost)]
  - *Natural gradient for probabilistic prediction; outputs full distributions, not just point estimates.*

- **GrowNet: Gradient Boosting Neural Networks** (arXiv 2020)
  - Badirli, S., Liu, X., Xing, Z., Bhowmik, A., Doan, K., & Keerthi, S. S.
  - [[Paper](https://arxiv.org/abs/2002.07971)] [[Code](https://github.com/sbadirli/GrowNet)]
  - *Gradient boosting with shallow neural networks as weak learners; combines boosting with representation learning.*

- **NODE: Neural Oblivious Decision Ensembles for Deep Learning on Tabular Data** (ICLR 2020)
  - Popov, S., Morozov, S., & Babenko, A.
  - [[Paper](https://arxiv.org/abs/1909.06312)] [[Code](https://github.com/Qwicen/node)]
  - *Differentiable oblivious decision trees (like CatBoost) trained end-to-end; competitive with GBMs.*

- **TabTransformer: Tabular Data Modeling Using Contextual Embeddings** (arXiv 2020)
  - Huang, X., Khetan, A., Cvitkovic, M., & Karnin, Z.
  - [[Paper](https://arxiv.org/abs/2012.06678)] [[Code](https://github.com/lucidrains/tab-transformer-pytorch)]
  - *Transformer for categorical features with contextual embeddings; foundational work comparing transformers to GBDTs on tabular data.*

- **Privacy-Preserving Gradient Boosting Decision Trees** (AAAI 2020)
  - Li, Q., Wu, Z., Wen, Z., & He, B.
  - [[Paper](https://arxiv.org/abs/1911.04209)]
  - *Differential privacy for GBDT training; tighter sensitivity bounds and optimized noise allocation for better accuracy-privacy tradeoff.*

- **Learning Gradient Boosted Multi-label Classification Rules** (ECML-PKDD 2020)
  - Rapp, M., Loza Mencía, E., Fürnkranz, J., Nguyen, V. L., & Hüllermeier, E.
  - [[Paper](https://arxiv.org/abs/2006.13346)] [[Code](https://github.com/mrapp-ke/MLRL-Boomer)]
  - *BOOMER: interpretable gradient boosted rules for multi-label classification; balances accuracy and interpretability.*

- **Gradient Boosting Machine with Partially Randomized Decision Trees** (CoRR 2020)
  - Konstantinov, A. V., & Utkin, L. V.
  - [[Paper](https://openreview.net/forum?id=4fdSRf0SBL)]
  - *Uses partially randomized trees (à la extremely randomized trees) in gradient boosting; reduces discontinuity issues and computational complexity.*

- **Soft Gradient Boosting Machine** (CoRR 2020)
  - Feng, J., Xu, Y. X., Jiang, Y., & Zhou, Z. H.
  - [[Paper](https://openreview.net/forum?id=CS5LRC1RJZT)]
  - *Differentiable soft decision trees with joint optimization; enables parallel training and online/incremental learning for GBMs.*

- **StructureBoost: Efficient Gradient Boosting for Structured Categorical Variables** (CoRR 2020)
  - Lucena, B.
  - [[Paper](https://openreview.net/forum?id=jyNnxv8CyW)]
  - *Handles categorical variables with known hierarchical/graph structure; outperforms CatBoost/LightGBM on structured categoricals and generalizes to unseen categories.*

- **AutoGluon-Tabular: Robust and Accurate AutoML for Structured Data** (ICML 2020 AutoML Workshop)
  - Erickson, N., Mueller, J., Shirkov, A., Zhang, H., Larroy, P., Li, M., & Smola, A.
  - [[Paper](https://arxiv.org/abs/2003.06505)] [[Code](https://github.com/autogluon/autogluon)]

### 2019

- **Regularized Gradient Boosting** (NeurIPS 2019)
  - Cortes, C., Mohri, M., & Storcheus, D.
  - [[Paper](https://cs.nyu.edu/~mohri/pub/rgb.pdf)]
  - *RGB algorithm: applies Structural Risk Minimization at each boosting round to balance empirical fit and model complexity; provides data-dependent generalization guarantees via Rademacher complexity.*

- **Gradient Boosting with Piece-Wise Linear Regression Trees** (IJCAI 2019)
  - Shi, Y., Li, J., & Li, Z.
  - [[Paper](https://www.ijcai.org/Proceedings/2019/0476.pdf)] [[Code](https://github.com/GBDT-PL/GBDT-PL)]
  - *Linear models in leaves instead of constants; faster convergence with fewer trees. Now in LightGBM.*

- **AugBoost: Gradient Boosting Enhanced with Step-Wise Feature Augmentation** (IJCAI 2019)
  - Tannor, P., & Rokach, L.
  - [[Paper](https://www.ijcai.org/proceedings/2019/0493.pdf)] [[Code](https://github.com/ptannor/augboost)]
  - *Uses neural networks to create new features at each boosting iteration; augments feature space progressively during training.*

- **Gradient Boosted Decision Tree Neural Network** (arXiv 2019)
  - Saberian, M., Delgado, P., & Raimond, Y.
  - [[Paper](https://arxiv.org/abs/1910.09340)]
  - *Hammock turns a fitted tree ensemble into a two-layer network on quantized one-hot inputs, so the model can be trained as a neural net with GBDT-like accuracy.*

- **gbdt-rs: Fast and Trustworthy Gradient Boosting Decision Tree** (IEEE S&P 2019 Poster)
  - Li, T., Li, T., Ding, Y., Zhang, Y., Wei, T., & Han, X.
  - [[Paper](https://www.ieee-security.org/TC/SP2019/posters/hotcrp_sp19posters-final11.pdf)]
  - *Rust implementation for Intel SGX secure enclaves; 10x faster inference than XGBoost, memory-safe, ~2000 LOC.*

- **SecureBoost: A Lossless Federated Learning Framework** (IEEE Intelligent Systems 2019)
  - Cheng, K., Fan, T., Jin, Y., Liu, Y., Chen, T., & Yang, Q.
  - [[Paper](https://arxiv.org/abs/1901.08755)]
  - *Vertical federated learning for XGBoost; enables secure collaborative training across data silos without sharing raw data.*

- **SecureGBM: Secure Multi-Party Gradient Boosting** (IEEE BigData 2019)
  - Feng, Z., Xiong, H., Song, C., et al.
  - [[Paper](https://arxiv.org/abs/1911.11997)]
  - *Secure multi-party computation framework for GBMs; enables collaborative training while preserving data privacy.*

### 2018

- **CatBoost: Unbiased Boosting with Categorical Features** (NeurIPS 2018)
  - Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A.
  - [[Paper](https://arxiv.org/abs/1706.09516)] [[Code](https://github.com/catboost/catboost)]
  - *Ordered boosting prevents target leakage; native categorical encoding without one-hot.*

- **Collective Entity Disambiguation with Structured Gradient Tree Boosting** (NAACL 2018)
  - Yang, Y., Irsoy, O., & Rahman, K. S.
  - [[Paper](https://arxiv.org/pdf/1802.10229.pdf)] [[Code](https://github.com/bloomberg/sgtb)]
  - *Structured prediction with GBDTs for entity linking; models entity interdependencies.*

- **Multi-Layered Gradient Boosting Decision Trees** (NeurIPS 2018)
  - Feng, J., Yu, Y., & Zhou, Z. H.
  - [[Paper](https://papers.nips.cc/paper/7614-multi-layered-gradient-boosting-decision-trees.pdf)] [[Code](https://github.com/kingfengji/mGBDT)]
  - *Multi-layer representation learning with GBDTs; deep forest alternative to deep neural nets.*

- **Learning Deep ResNet Blocks Sequentially using Boosting Theory** (ICML 2018)
  - Huang, F., Ash, J. T., Langford, J., & Schapire, R. E.
  - [[Paper](https://arxiv.org/abs/1706.04964)] [[Code](https://github.com/JordanAsh/boostresnet)]
  - *Boosting perspective on ResNets; proves ResNet blocks can be learned sequentially.*

- **Functional Gradient Boosting based on Residual Network Perception** (ICML 2018)
  - Nitanda, A., & Suzuki, T.
  - [[Paper](https://arxiv.org/abs/1802.09031)] [[Code](https://github.com/anitan0925/ResFGB)]
  - *Functional gradient descent with neural network base learners.*

- **Finding Influential Training Samples for Gradient Boosted Decision Trees** (ICML 2018)
  - Sharchilev, B., Ustinovskiy, Y., Serdyukov, P., & de Rijke, M.
  - [[Paper](https://arxiv.org/abs/1802.06640)]
  - *LeafInfluence/LeafRefit: efficiently compute influence of training samples on GBDT predictions.*

- **Boosting Variational Inference: an Optimization Perspective** (AISTATS 2018)
  - Locatello, F., Khanna, R., Ghosh, J., & Rätsch, G.
  - [[Paper](https://arxiv.org/abs/1708.01733)] [[Code](https://github.com/ratschlab/boosting-bbvi)]
  - *Applies boosting to variational inference; iteratively adds mixture components.*

### 2017

- **A Unified Approach to Interpreting Model Predictions** (NeurIPS 2017)
  - Lundberg, S. M., & Lee, S. I.
  - [[Paper](https://arxiv.org/abs/1705.07874)] [[Code](https://github.com/shap/shap)]
  - *Introduces SHAP values unifying LIME, DeepLIFT, and Shapley values. The gold standard for explaining GBM predictions. 30k+ citations.*

- **LightGBM: A Highly Efficient Gradient Boosting Decision Tree** (NeurIPS 2017)
  - Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.
  - [[Paper](https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree)] [[Code](https://github.com/lightgbm-org/LightGBM)]
  - *GOSS (gradient-based one-side sampling) + EFB (exclusive feature bundling) for 20x speedup over XGBoost.*

- **AdaGAN: Boosting Generative Models** (NeurIPS 2017)
  - Tolstikhin, I. O., Gelly, S., Bousquet, O., Simon-Gabriel, C. J., & Schölkopf, B.
  - [[Paper](https://arxiv.org/abs/1701.02386)] [[Code](https://github.com/tolstikhin/adagan)]
  - *Boosting framework for GANs; iteratively trains generators to cover missing modes.*

- **Gradient Boosted Decision Trees for High Dimensional Sparse Output** (ICML 2017)
  - Si, S., Zhang, H., Keerthi, S. S., Mahajan, D., Dhillon, I. S., & Hsieh, C. J.
  - [[Paper](http://proceedings.mlr.press/v70/si17a.html)] [[Code](https://github.com/springdaisy/GBDT)]
  - *Efficient GBDT for extreme multi-label classification with millions of labels.*

- **Variational Boosting: Iteratively Refining Posterior Approximations** (ICML 2017)
  - Miller, A. C., Foti, N. J., & Adams, R. P.
  - [[Paper](https://arxiv.org/abs/1611.06585)] [[Code](https://github.com/andymiller/vboost)]
  - *Gradient boosting for Bayesian inference; refines variational approximations.*

- **BDT: Gradient Boosted Decision Tables for High Accuracy and Scoring Efficiency** (KDD 2017)
  - Lou, Y., & Obukhov, M.
  - [[Paper](https://yinlou.github.io/papers/lou-kdd17.pdf)]
  - *Decision tables as base learners; 10x faster scoring than trees with comparable accuracy.*

- **Gradient Boosting on Stochastic Data Streams** (AISTATS 2017)
  - Hu, H., Sun, W., Venkatraman, A., Hebert, M., & Bagnell, J. A.
  - [[Paper](https://arxiv.org/abs/1703.00377)]
  - *Online boosting for streaming data; adapts to non-stationary distributions.*

### 2016

- **XGBoost: A Scalable Tree Boosting System** (KDD 2016)
  - Chen, T., & Guestrin, C.
  - [[Paper](https://arxiv.org/abs/1603.02754)] [[Code](https://github.com/dmlc/xgboost)]
  - *The foundational XGBoost paper; sparsity-aware splits, weighted quantile sketch, cache-aware access. 50k+ citations.*

- **Boosting with Abstention** (NeurIPS 2016)
  - Cortes, C., DeSalvo, G., & Mohri, M.
  - [[Paper](https://papers.nips.cc/paper/6336-boosting-with-abstention)]
  - *Boosting with option to abstain from prediction; theoretical analysis of abstention costs.*

- **Incremental Boosting Convolutional Neural Network for Facial Action Unit Recognition** (NeurIPS 2016)
  - Han, S., Meng, Z., Khan, A. S., & Tong, Y.
  - [[Paper](https://arxiv.org/abs/1707.05395)] [[Code](https://github.com/sjsingh91/IB-CNN)]
  - *Boosted ensemble of CNNs for facial action unit detection.*

- **Boosted Decision Tree Regression Adjustment for Variance Reduction** (KDD 2016)
  - Poyarkov, A., Drutsa, A., Khalyavin, A., Gusev, G., & Serdyukov, P.
  - [[Paper](https://www.kdd.org/kdd2016/papers/files/adf0653-poyarkovA.pdf)]
  - *GBDT for variance reduction in A/B testing; improves statistical power of online experiments.*

- **L-EnsNMF: Boosted Local Topic Discovery via Ensemble of NMF** (ICDM 2016)
  - Suh, S., Choo, J., Lee, J., & Reddy, C. K.
  - [[Paper](https://ieeexplore.ieee.org/document/7837872)] [[Code](https://github.com/benedekrozemberczki/BoostedFactorization)]
  - *Boosting for matrix factorization; ensemble of NMF for topic modeling.*

### 2015

- **DART: Dropouts meet Multiple Additive Regression Trees** (AISTATS 2015)
  - Rashmi, K. V., & Gilad-Bachrach, R.
  - [[Paper](http://proceedings.mlr.press/v38/korlakaivinayak15.pdf)]
  - *Dropout regularization for boosted trees; prevents over-specialization of later trees. Now available in XGBoost and LightGBM.*

- **Online Gradient Boosting** (NeurIPS 2015)
  - Beygelzimer, A., Hazan, E., Kale, S., & Luo, H.
  - [[Paper](https://arxiv.org/abs/1506.04820)] [[Code](https://github.com/charliermarsh/online_boosting)]

- **Efficient Second-Order Gradient Boosting for Conditional Random Fields** (AISTATS 2015)
  - Chen, T., Singh, S., Taskar, B., & Guestrin, C.
  - [[Paper](http://proceedings.mlr.press/v38/chen15b.html)]

- **Optimal Action Extraction for Random Forests and Boosted Trees** (KDD 2015)
  - Cui, Z., Chen, W., He, Y., & Chen, Y.
  - [[Paper](https://dl.acm.org/doi/10.1145/2783258.2783281)]

- **A Boosting Algorithm for Item Recommendation with Implicit Feedback** (IJCAI 2015)
  - Liu, Y., Zhao, P., Sun, A., & Miao, C.
  - [[Paper](https://www.ijcai.org/Proceedings/15/Papers/255.pdf)]

### Foundational Papers

- **Greedy Function Approximation: A Gradient Boosting Machine** (Annals of Statistics 2001)
  - Friedman, J. H.
  - [[Paper](https://projecteuclid.org/journals/annals-of-statistics/volume-29/issue-5/Greedy-function-approximation-A-gradient-boosting-machine/10.1214/aos/1013203451.full)]

- **Stochastic Gradient Boosting** (Computational Statistics & Data Analysis 2002)
  - Friedman, J. H.
  - [[Paper](https://www.sciencedirect.com/science/article/abs/pii/S0167947301000652)]

- **A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting** (JCSS 1997)
  - Freund, Y., & Schapire, R. E.
  - [[Paper](https://www.sciencedirect.com/science/article/pii/S002200009791504X)]

- **Experiments with a New Boosting Algorithm** (ICML 1996)
  - Freund, Y., & Schapire, R. E.
  - [[Paper](https://cseweb.ucsd.edu/~yfreund/papers/boostingexperiments.pdf)]

- **Boosting the Margin: A New Explanation for the Effectiveness of Voting Methods** (Annals of Statistics 1998)
  - Schapire, R. E., Freund, Y., Bartlett, P., & Lee, W. S.
  - [[Paper](https://projecteuclid.org/journals/annals-of-statistics/volume-26/issue-5/Boosting-the-margin--A-new-explanation-for-the-effectiveness/10.1214/aos/1024691352.full)]

---

## Tutorials & Guides

### Getting Started

- [Introduction to Gradient Boosting](https://machinelearningmastery.com/gentle-introduction-gradient-boosting-algorithm-machine-learning/) - Machine Learning Mastery
- [A Gentle Introduction to XGBoost](https://machinelearningmastery.com/gentle-introduction-xgboost-applied-machine-learning/) - Machine Learning Mastery
- [Complete Guide to LightGBM](https://lightgbm.readthedocs.io/en/latest/Quick-Start.html) - Official Quick Start
- [CatBoost Tutorial](https://catboost.ai/docs/concepts/tutorials) - Official Tutorial

### Parameter Tuning

- [XGBoost Parameters Guide](https://xgboost.readthedocs.io/en/latest/parameter.html) - Official Parameters Documentation
- [LightGBM Parameters Tuning](https://lightgbm.readthedocs.io/en/latest/Parameters-Tuning.html) - Official Tuning Guide
- [CatBoost Training Parameters](https://catboost.ai/docs/references/training-parameters/) - Official Parameters Reference
- [Hyperparameter Tuning with Optuna](https://optuna.org/) - Automatic hyperparameter optimization framework

### Advanced Topics

- [Custom Loss Functions in XGBoost](https://xgboost.readthedocs.io/en/latest/tutorials/custom_metric_obj.html) - Custom Objective and Evaluation
- [Distributed Training with XGBoost](https://xgboost.readthedocs.io/en/stable/tutorials/dask.html) - XGBoost with Dask
- [GPU Training with LightGBM](https://lightgbm.readthedocs.io/en/latest/GPU-Tutorial.html) - GPU Acceleration Guide
- [Handling Missing Values](https://catboost.ai/docs/concepts/algorithm-missing-values-processing.html) - CatBoost Missing Values

### Interpretability & Explainability

- [SHAP](https://github.com/shap/shap) - SHapley Additive exPlanations for interpreting GBM predictions. The gold standard for feature importance. ⭐ 23k+
- [PyCEbox](https://github.com/AustinRochford/PyCEbox) - Individual Conditional Expectation (ICE) plots for peeking inside black-box models. Shows how predictions vary per feature for individual instances, complementing PDPs. [[Paper](https://arxiv.org/abs/1309.6392)] ⭐ 164+
- [dtreeviz](https://github.com/parrt/dtreeviz) - Beautiful decision tree visualization and model interpretation. Supports XGBoost, LightGBM, sklearn, PySpark, TensorFlow DF. Now with AI-powered explanations! ⭐ 3.1k+
- [ELI5](https://github.com/TeamHG-Memex/eli5) - Debug ML classifiers and explain predictions. Supports XGBoost, LightGBM, CatBoost, sklearn. Includes LIME for text and permutation importance. ⭐ 2.8k+
- [SHAP TreeExplainer Tutorial](https://shap.readthedocs.io/en/latest/example_notebooks/tabular_examples/tree_based_models/Census%20income%20classification%20with%20XGBoost.html) - Official tree-model example: census income classification with XGBoost
- [InterpretML EBM Tutorial](https://interpret.ml/docs/ebm.html) - Glass-box interpretable boosting
- [Permutation Importance](https://scikit-learn.org/stable/modules/permutation_importance.html) - Model-agnostic feature importance

---

## Blog Posts

### Comparisons & Benchmarks

- [XGBoost vs LightGBM vs CatBoost](https://towardsdatascience.com/catboost-vs-light-gbm-vs-xgboost-5f93620723db) - Comprehensive Comparison
- [Gradient Boosting vs Random Forest](https://towardsdatascience.com/gradient-boosting-vs-random-forest-cfa3fa8f0d80) - Comparative Analysis

### Deep Dives

- [How Gradient Boosting Works](https://explained.ai/gradient-boosting/) - Visual and Mathematical Explanation
- [Understanding LightGBM's Histogram-based Algorithm](https://datascience.stackexchange.com/questions/26699/decision-tree-learning-with-histogram-based-algorithm) - Technical Deep Dive
- [CatBoost: Handling Categorical Features](https://towardsdatascience.com/catboost-handling-categorical-features-e9b7b4c0a0e9) - Feature Engineering with CatBoost
- [XGBoost Mathematics Explained](https://towardsdatascience.com/xgboost-mathematics-explained-58262530904a) - Mathematical Foundation

### Practical Applications

- [Winning Kaggle Competitions with Gradient Boosting](https://www.kaggle.com/code/arthurtok/introduction-to-ensembling-stacking-in-python) - Kaggle Tutorial
- [Feature Engineering for Gradient Boosting](https://www.kaggle.com/c/ieee-fraud-detection/discussion/111308) - Real Competition Insights
- [Time Series Forecasting with Gradient Boosting](https://towardsdatascience.com/time-series-forecasting-with-gradient-boosting-c66f3d9e3e76) - Time Series Applications

---

## Videos & Talks

### Conference Talks

- [XGBoost: A Scalable Tree Boosting System](https://www.youtube.com/watch?v=Vly8xGnNiWs) - Tianqi Chen, KDD 2016
- [CatBoost - the new generation of gradient boosting](https://www.youtube.com/watch?v=8o0e-r0B5xQ) - Yandex

### Educational Videos

- [Gradient Boosting Explained](https://www.youtube.com/watch?v=3CC4N4z3GJc) - StatQuest with Josh Starmer
- [XGBoost Part 1: Regression](https://www.youtube.com/watch?v=OtD8wVaFm6E) - StatQuest
- [XGBoost Part 2: Classification](https://www.youtube.com/watch?v=8b1JEDvenQU) - StatQuest
- [AdaBoost, Clearly Explained](https://www.youtube.com/watch?v=LsK-xG1cLYA) - StatQuest

### Practical Tutorials

- [XGBoost Python Tutorial](https://www.youtube.com/watch?v=GrJP9FLV3FE) - Hands-on Implementation
- [LightGBM Complete Guide](https://www.youtube.com/watch?v=n_ZMQj09S6w) - Complete Tutorial

---

## Books

- **Hands-On Gradient Boosting with XGBoost and scikit-learn** - Corey Wade (Packt Publishing, 2020)
  - [[Book](https://www.packtpub.com/product/hands-on-gradient-boosting-with-xgboost-and-scikit-learn/9781839218354)]

- **The Elements of Statistical Learning** - Hastie, Tibshirani, & Friedman (Springer, 2009)
  - Chapter 10: Boosting and Additive Trees
  - [[Free PDF](https://hastie.su.domains/ElemStatLearn/)]

- **Pattern Recognition and Machine Learning** - Christopher Bishop (Springer, 2006)
  - [[Book](https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/)]

- **Machine Learning: A Probabilistic Perspective** - Kevin Murphy (MIT Press, 2012)
  - [[Book](https://probml.github.io/pml-book/)]

---

## Benchmarks & Comparisons

### Benchmark Repositories

- [Tabular Benchmark](https://github.com/LeoGrin/tabular-benchmark) - Comprehensive benchmark comparing deep learning and gradient boosting
- [TabArena](https://tabarena.ai) - Living benchmark with continuous updates for tabular ML methods
- [LAMDA-TALENT](https://github.com/LAMDA-Tabular/TALENT) - 300+ tabular datasets benchmark with TALENT-tiny for rapid evaluation
- [TabZilla](https://github.com/naszilla/tabzilla) - Meta-learning analysis comparing neural nets vs boosted trees
- [TabReD](https://github.com/yandex-research/tabred) - Benchmark addressing pitfalls in tabular deep learning evaluation
- [TableShift](https://github.com/mlfoundations/tableshift) - Distribution shift benchmark for tabular data
- [EncoderBenchmarking](https://github.com/DrCohomology/EncoderBenchmarking) - Benchmark of categorical encoders for feature engineering
- [pytabkit](https://github.com/dholzmueller/pytabkit) - Pre-tuned defaults for GBDTs and MLPs with benchmarking tools
- [OpenML Benchmarking Suites](https://www.openml.org/s/218) - Standardized machine learning benchmarks
- [MLPerf Training](https://mlcommons.org/en/training-normal-11/) - Industry-standard ML benchmarks

### Comparison Studies

- [Deep Neural Networks vs Gradient Boosted Trees](https://arxiv.org/abs/2207.08815) - Empirical comparison study
- [AutoML Benchmark](https://arxiv.org/abs/2207.12560) - Comparing automated ML systems
- [When Do Neural Nets Outperform Boosted Trees?](https://arxiv.org/abs/2305.02997) - TabZilla meta-learning analysis
- [Data-Centric Tabular Evaluation](https://arxiv.org/abs/2407.02112) - How dataset properties affect model selection

---

## Related Awesome Lists

- [Awesome Gradient Boosting Papers](https://github.com/benedekrozemberczki/awesome-gradient-boosting-papers) - Academic papers on gradient boosting
- [Awesome Gradient Boosting](https://github.com/talperetz/awesome-gradient-boosting) - Resources for data scientists
- [Awesome Tabular Deep Learning](https://github.com/LAMDA-Tabular/Tabular-Survey) - Comprehensive survey on tabular representation learning (specialized, transferable, and foundation models)
- [Awesome Tabular LLMs](https://github.com/SpursGoZmy/Awesome-Tabular-LLMs) - Large language models for tabular data understanding and reasoning
- [Awesome Decision Tree Research](https://github.com/benedekrozemberczki/awesome-decision-tree-papers) - Decision tree papers
- [Awesome Machine Learning](https://github.com/josephmisiti/awesome-machine-learning) - General ML resources
- [Awesome AutoML](https://github.com/hibayesian/awesome-automl-papers) - AutoML papers and resources

---

## Workshops

Specialized workshops on tabular data and tree-based methods:

- [AI for Tabular Data @ EurIPS 2025](https://sites.google.com/view/eurips25-ai-td/home) - Representation learning, generative AI, and foundation models for tables (Dec 6, 2025, Copenhagen)
- [Table Representation Learning Workshop @ NeurIPS 2024](https://table-representation-learning.github.io/) - Latest advances in tabular ML
- [Table Representation Learning Workshop @ NeurIPS 2023](https://neurips.cc/virtual/2023/workshop/66546)
- [Table Representation Learning Workshop @ NeurIPS 2022](https://neurips.cc/virtual/2022/workshop/49995)
- [Table Representation Learning Workshop @ ACL 2025](https://table-representation-learning.github.io/ACL2025/) - 4th TRL workshop (July 31, 2025, Vienna, Austria)
- [Foundation Models for Structured Data @ ICML 2025](https://icml-structured-fm-workshop.github.io/) - TabPFN, TabICL, TabForestPFN for tabular; Chronos, TimesFM for time series (July 18, 2025, Vancouver)

---

## 2026 Conferences

Top ML/AI conferences in 2026 where gradient boosting research is commonly presented:

| Conference | Full Name | Location | Dates | Website |
|------------|-----------|----------|-------|---------|
| **AAAI 2026** | 40th AAAI Conference on Artificial Intelligence | Singapore | January 20–27, 2026 | [aaai.org](https://aaai.org/conference/aaai/aaai-26/) |
| **ICLR 2026** | 14th International Conference on Learning Representations | Rio de Janeiro, Brazil | April 23–27, 2026 | [iclr.cc](https://iclr.cc/Conferences/2026) |
| **AISTATS 2026** | 29th International Conference on Artificial Intelligence and Statistics | Tangier, Morocco | May 2–5, 2026 | [aistats.org](https://virtual.aistats.org/Conferences/2026/Dates) |
| **CVPR 2026** | IEEE/CVF Conference on Computer Vision and Pattern Recognition | Denver, Colorado, USA | June 3–7, 2026 | [cvpr.thecvf.com](https://cvpr.thecvf.com/Conferences/2026) |
| **ICML 2026** | 43rd International Conference on Machine Learning | Seoul, South Korea | July 6–11, 2026 | [icml.cc](https://icml.cc/Conferences/2026) |
| **KDD 2026** | 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining | Jeju, South Korea | August 9–13, 2026 | [kdd2026.kdd.org](https://kdd2026.kdd.org/) |
| **IJCAI-ECAI 2026** | 35th International Joint Conference on Artificial Intelligence | Bremen, Germany | August 15–21, 2026 | [ijcai.org](https://www.ijcai.org/future_conferences) |
| **ECCV 2026** | 19th European Conference on Computer Vision | Malmö, Sweden | September 8–12, 2026 | [eccv.ecva.net](https://eccv.ecva.net/Conferences/2026) |
| **NeurIPS 2026** | 40th Conference on Neural Information Processing Systems | Sydney, Australia (Main) / Atlanta & Paris (Satellites) | December 6–12, 2026 | [neurips.cc](https://neurips.cc/) |

> **Note:** Conference dates and locations are subject to change. Please check official websites for the most up-to-date information.

---

## Contributing

Your contributions are always welcome! Please read the [contribution guidelines](CONTRIBUTING.md) first.

### How to Contribute

1. **Add a paper**: Use the [paper template](.github/ISSUE_TEMPLATE/add_paper.yml) or submit a PR
2. **Add a resource**: Use the [resource template](.github/ISSUE_TEMPLATE/add_resource.yml)  
3. **Report broken links**: Use the [broken link template](.github/ISSUE_TEMPLATE/broken_link.yml)

If you have any questions about this list, don't hesitate to [open an issue](https://github.com/jxucoder/awesome-gradient-boosting-machines/issues/new).

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

<p align="center">
  <sub>If you find this list useful, please consider giving it a ⭐️ star!</sub>
</p>
