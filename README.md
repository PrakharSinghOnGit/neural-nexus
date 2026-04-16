# Network Intrusion Detection Pipeline

This repository implements a full IDS modeling pipeline from raw network traffic to deployable model artifacts. The project is designed around two practical goals:

1. High detection quality on imbalanced attack classes
2. Production-friendly inference latency on CPU systems

The pipeline covers preprocessing, baseline model training, ensemble modeling, and optional ONNX int8 quantization.

## System architecture

### Diagram

![Alt text](arch.jpg)

The system is organized as a staged ML architecture:

1. Data layer

- Input: `data.csv`
- Output: `data_preprocessed_final.csv`
- Notebook: `data_preprocessing.ipynb`

2. Feature and target layer

- Cleans numeric features, removes leakage-prone columns, handles outliers, and applies PCA compression
- Produces two target views:
  - `Label` for fine-grained labels
  - `AttackFamily` for robust grouped classification

3. Training layer

- Notebook: `training.ipynb`
- Trains multiple baseline models with class-aware weighting
- Selects best model by validation macro F1 and exports artifacts

4. Ensemble and optimization layer

- Notebook: `ensemble_modeling.ipynb`
- Prefers loading existing model files from `models/*.pkl`
- Runs hyperparameter tuning and retraining only if model files are missing or not loadable
- Performs soft-voting ensemble when enough probabilistic models are available

5. Inference acceleration layer

- Converts XGBoost model to ONNX (FP32)
- Applies dynamic int8 quantization
- Benchmarks native vs ONNX FP32 vs ONNX int8 latency

6. Artifact layer

- `models/*.pkl` for reusable trained models and schema helpers
- `artifacts/ensemble_metadata.json` for run summary and latency metrics
- Optional ONNX binaries for deployment

## Preprocessing in detail: what, how, and why

### 1) Label normalization and consolidation

What we do:

- Normalize noisy raw labels into a controlled label set
- Build `AttackFamily` as a grouped target for more stable learning on rare classes

Why:

- Raw labels often contain variants and formatting noise
- Grouping related attacks reduces fragmentation and improves class-level signal
- Keeping both `Label` and `AttackFamily` preserves traceability and flexibility

### 2) Leakage control and identifier removal

What we do:

- Drop columns like flow identifiers, IPs, and timestamps where applicable

Why:

- These fields can cause environment-specific memorization
- Models that rely on identifiers usually fail to generalize to new traffic

### 3) Numeric coercion and invalid-value handling

What we do:

- Convert features to numeric types
- Replace `inf` and `-inf`
- Handle missing values with robust filling

Why:

- Tree and linear models require stable numeric inputs
- Invalid values can silently break training quality
- Robust imputation keeps data usable without excessive sample loss

### 4) Duplicate and low-information feature cleanup

What we do:

- Remove duplicate rows
- Remove zero-variance features

Why:

- Duplicates bias learned decision boundaries
- Constant features add computation without predictive value

### 5) Outlier handling and scaling

What we do:

- Apply outlier treatment (IQR/robust strategy in preprocessing)
- Use robust scaling where relevant

Why:

- Network metrics are typically heavy-tailed
- Controlling outliers improves stability for both optimization and PCA

### 6) Class imbalance strategy

What we do:

- Use class weighting instead of brute-force oversampling as the default strategy

Why:

- Preserves the true traffic distribution
- Avoids huge synthetic dataset inflation
- Usually gives better minority-class treatment with less overfitting risk

### 7) PCA compression

What we do:

- Run PCA on cleaned features and keep enough components to preserve most variance

Why:

- Reduces feature dimensionality and noise
- Speeds up training and inference
- Produces a compact model-ready dataset (`data_preprocessed_final.csv`)

## Model training and ensemble logic

### Baseline training (`training.ipynb`)

- Uses stratified train/validation/test splitting
- Evaluates multiple models with class-aware training
- Selects best model by validation macro F1
- Saves model metadata and artifacts

### Ensemble workflow (`ensemble_modeling.ipynb`)

Load-first behavior:

- Attempts to load:
  - `models/catboost.pkl`
  - `models/xgboost.pkl`
  - `models/feature_cols.pkl`
  - `models/label_encoder.pkl`
- If at least one model loads, tuning and retraining are skipped
- If no model is loadable, it runs Optuna-based tuning and retrains, then saves fresh `.pkl` files

Evaluation behavior:

- Computes per-model accuracy and weighted F1
- Builds soft-voting ensemble when at least two probabilistic models are available

## Quantization and latency optimization (Innovation)

For XGBoost models, the notebook can:

1. Export model to ONNX FP32
2. Quantize to ONNX int8
3. Benchmark average inference latency

The generated metadata file records these values and helps compare quality vs speed tradeoffs.

## Repository files and contracts

- `data_preprocessing.ipynb`: preprocessing, feature engineering, PCA
- `training.ipynb`: baseline model training and selection
- `ensemble_modeling.ipynb`: model reuse/tuning, ensemble, quantization
- `data.csv`: raw source dataset
- `data_preprocessed_final.csv`: cleaned and compressed training dataset
- `models/*.pkl`: persisted models and schema artifacts
- `artifacts/ensemble_metadata.json`: run summary with metrics and latency

## Run order

1. Run `data_preprocessing.ipynb`
2. Run `training.ipynb`
3. Run `ensemble_modeling.ipynb`

If `models/*.pkl` already exist, the ensemble notebook will reuse them and skip expensive retuning by design.

## Dependencies

Required:

- Python 3
- pandas, numpy, scikit-learn

Optional (feature-dependent):

- catboost
- xgboost
- optuna
- onnxruntime
- skl2onnx
