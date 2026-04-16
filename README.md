# Network Intrusion Detection Pipeline: Technical Documentation

## Table of Contents
1. [Overview](#1-overview)
2. [System Architecture](#2-system-architecture)
3. [Data Preprocessing Pipeline](#3-data-preprocessing-pipeline)
4. [Modeling & Ensemble Strategy](#4-modeling--ensemble-strategy)
5. [Inference Optimization & Quantization](#5-inference-optimization--quantization)
6. [Repository Structure & Usage](#6-repository-structure--usage)

---

## 1. Overview

This repository implements a full Intrusion Detection System (IDS) machine learning pipeline, from raw network traffic ingestion to the generation of deployable model artifacts. The project is designed around two primary practical objectives:

1. **High detection quality** on heavily imbalanced attack classes.
2. **Production-friendly inference latency** in CPU-bound environments.

The pipeline comprehensively covers data preprocessing, baseline model training, soft-voting ensemble modeling, and subsequent ONNX int8 dynamic quantization for inference acceleration.

---

## 2. System Architecture

The system is organized as a staged ML architecture comprising five primary layers:

1. **Data Layer**: Ingestion of `data.csv` to output `data_preprocessed_final.csv` via the `data_preprocessing.ipynb` pipeline.
2. **Feature and Target Layer**: Numeric feature cleaning, identifier purging, outlier handling, and PCA compression. Target labels are consolidated into robust grouping (`AttackFamily`).
3. **Ensemble and Optimization Layer**: `ensemble_modeling.ipynb` orchestrates Hyperparameter Optimization (HPO), performs soft-voting ensembling across candidate probabilistic models (CatBoost, XGBoost), and utilizes a load-first execution strategy to prevent redundant training.
4. **Inference Acceleration Layer**: Export to ONNX (FP32), dynamic int8 quantization, and latency benchmarking.
5. **Artifact Layer**: Reusable model persistence (`models/*.pkl`) and run metadata (`artifacts/ensemble_metadata.json`).

### Architecture Diagram
This diagram illustrates the end-to-end IDS pipeline flow, from raw packet-flow records to reusable artifacts and inference outputs.

![System Architecture](media/arch.jpg)

### Hyperparameter Tuning Visual References
The following visuals represent the hyperparameter tuning operations performed by the two core learners utilized in the ensemble layer.

**CatBoost Tuning Convergence:**
![CatBoost Visual](media/cat.png)

**XGBoost Tuning Convergence:**
![XGBoost Visual](media/xg.png)

---

## 3. Data Preprocessing Pipeline

The preprocessing stage (`data_preprocessing.ipynb`) is designed to produce a clean, lower-dimensional numeric dataset suitable for immediate training.

| Phase | Methodology | Rationale |
| :--- | :--- | :--- |
| **Label Consolidation** | Normalizes noisy raw labels and maps them to a robust `AttackFamily` target. | Reduces fragmentation, improving class-level signal stability on minority occurrences. |
| **Leakage Control** | Removes network identifiers (IPs, Ports, Timestamps). | Prevents environment-specific memorization and ensures cross-domain generalization. |
| **Data Imputation** | Replaces `inf`/`-inf` and handles missing values robustly. | Ensures stable numeric matrices required by tree-based and linear learning algorithms. |
| **Feature Cleanup** | Drops zero-variance features and exact duplicate rows. | Removes computational bloat and prevents boundary bias from repeated identical samples. |
| **Outlier Scaling** | Applies robust scaling and IQR-based filtering. | Mitigates the heavy-tailed nature of network features, stabilizing PCA boundaries. |
| **Class Balancing** | Utilizes class-aware model weighting rather than aggressive oversampling. | Preserves true traffic distributions, minimizing overfitting risks associated with synthetic data. |
| **PCA Compression** | Reduces feature dimensionality while preserving maximal variance. | Accelerates training/inference cycles and reduces background noise. |

---

## 4. Modeling & Ensemble Strategy

### Baseline Training Protocol
The baseline modeling stage establishes reliable, comparable candidates prior to ensemble formation. 
- **Evaluation Splits**: Employs stratified train/validation splitting to guarantee minority attack family representation across all folds.
- **Objective Metric**: Model selection strictly prioritizes validation **macro F1** over global accuracy to prevent majority-class bias.
- **Artifact Generation**: Persists binary models (`.pkl`), exact feature column schemas, and label encoders to maintain perfect inference parity.

### Ensemble Workflow
The ensembling stage aggregates predictive power from the core models.
- **Load-First Execution**: The system checks for existing binaries (`models/catboost.pkl`, `models/xgboost.pkl`). If available and valid, the pipeline bypasses expensive optimization. If missing, Optuna-based tuning is invoked automatically.
- **Soft-Voting Construction**: Prediction probabilities from participating calibrated models are averaged to yield the final classification.
- **Fallback Safety**: If single models fail to deserialize, the ensemble gracefully falls back or reconfigures based on valid available models.

### Latest Run Summary
Final model macro-F1 outcomes from the current operational run:
- **CatBoost** (`final/catboost_f1`): **0.99568**
- **XGBoost** (`final/xgboost_f1`): **0.99617**

---

## 5. Inference Optimization & Quantization

To resolve the challenge of CPU inference latency upon deployment, the pipeline includes a dedicated optimization step for XGBoost artifacts.

### Optimization Pipeline
1. **FP32 Export**: The trained booster is converted into a standard ONNX graph format.
2. **Dynamic INT8 Quantization**: Target operators and weights are down-cast into integer formats, heavily reducing memory bandwidth constraints.
3. **Benchmarking**: Execution latency is measured iteratively across Native, ONNX FP32, and ONNX int8 runtimes using identical feature schemas to guarantee fair comparisons.

### Tradeoff Assessment & Deployment
- **ONNX FP32**: Optimal for broad cross-environment compatibility.
- **ONNX INT8**: Optimal for raw throughput and environments with limited cache bandwidth.
- **Quality Guardrails**: Expected margin-of-error in F1 score is tracked. Deployment selection balances the empirical latency improvements against maximum acceptable accuracy regressions on minority classes.

---

## 6. Repository Structure & Usage

### File Contracts
* `data.csv`: Source network traffic dataset.
* `data_preprocessing.ipynb`: Pipeline for data cleansing, feature engineering, and PCA.
* `data_preprocessed_final.csv`: Machine-learning-ready output from preprocessing.
* `ensemble_modeling.ipynb`: Orchestrates Optuna tuning, ensemble creation, and quantization.
* `models/*.pkl` / `*.joblib`: Stored models and schema definitions.
* `artifacts/ensemble_metadata.json`: Immutable audit log capturing latency benchmarks and ensemble configurations.

### Dependencies
**Core Modules**: Python 3.x, `pandas`, `numpy`, `scikit-learn`  
**Modeling & Evaluation**: `catboost`, `xgboost`, `optuna`  
**Deployment Infrastructure**: `onnxruntime`, `skl2onnx`

### Execution Order
For a full pipeline regeneration from scratch:
1. Run `data_preprocessing.ipynb` to generate `data_preprocessed_final.csv`.
2. Run `ensemble_modeling.ipynb` to consume the data, tune models, construct the ensemble, and produce quantized variants.
