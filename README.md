# Network Intrusion Detection Pipeline

This repository implements a full IDS modeling pipeline from raw network traffic to deployable model artifacts. The project is designed around two practical goals:

1. High detection quality on imbalanced attack classes
2. Production-friendly inference latency on CPU systems

The pipeline covers preprocessing, baseline model training, ensemble modeling, and optional ONNX int8 quantization.

## System architecture

### Architecture diagram

This diagram shows the end-to-end IDS pipeline flow, from raw packet-flow records to reusable model artifacts and accelerated inference outputs.

![System Architecture](media/arch.jpg)

### Model visual references

The following visuals represent the two core learners used in the ensemble layer. They are included to make the training stack and deployment artifacts easier to understand at a glance.

CatBoost model visual:

![CatBoost Visual](media/cat.png)

XGBoost model visual:

![XGBoost Visual](media/xg.png)

The system is organized as a staged ML architecture:

1. Data layer

- Input: `data.csv`
- Output: `data_preprocessed_final.csv`
- Notebook: `data_preprocessing.ipynb`

2. Feature and target layer

- Cleans numeric features, removes leakage-prone columns, handles outliers, and applies PCA compression
- Produces two target views:
  - `AttackFamily` for robust grouped classification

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

### Baseline training

The baseline stage is designed to produce reliable, comparable candidates before ensembling.

Data split and evaluation protocol:

- Uses stratified train/validation splitting so minority attack families remain represented in each split
- Keeps class balance visible across folds to avoid optimistic performance estimates
- Uses macro-oriented scoring in model selection so rare classes are not ignored by majority-heavy accuracy

Candidate model flow:

- Trains independent learners with class-aware settings
- Tracks per-model metrics rather than only the final winner
- Prioritizes models that keep minority recall stable while maintaining acceptable precision

Model selection criteria:

- Primary metric: validation macro F1
- Secondary checks: weighted F1, class-wise recall, and confusion concentration on hard attack families
- A model is not preferred if it improves only majority classes while degrading rare-attack detection

Artifacts produced during this stage:

- Trained model binaries (`.pkl`)
- Feature-column schema used during fit
- Label encoder mapping for target decoding
- Evaluation outputs used by the ensemble stage

### Ensemble workflow

Load-first behavior:

- Attempts to load:
  - `models/catboost.pkl`
  - `models/xgboost.pkl`
  - `models/feature_cols.pkl`
  - `models/label_encoder.pkl`
- If at least one model loads, tuning and retraining are skipped
- If no model is loadable, it runs Optuna-based tuning and retrains, then saves fresh `.pkl` files

Evaluation behavior:

- Computes per-model accuracy, weighted F1, and class-sensitive diagnostics
- Builds soft-voting ensemble when at least two probabilistic models are available

Why load-first is important:

- Prevents repeated expensive tuning when validated models already exist
- Reduces accidental model drift between notebook runs
- Makes experimentation faster for users iterating on analysis and reporting

Ensemble construction details:

- Uses probability averaging across participating models
- Keeps single-model fallback behavior when ensemble prerequisites are not met
- Ensures feature columns are aligned with saved schema before prediction

Reliability and failure handling:

- If a model file exists but cannot be deserialized, the pipeline excludes it and continues safely
- If all model loads fail, tuning and retraining are automatically re-enabled
- Label encoder and feature schema are treated as required contracts for consistent inference output

Practical outcome:

- Reusable local artifacts for fast reruns
- Better robustness than a single learner on heterogeneous attack families
- Cleaner handoff to quantized inference benchmarking

## Quantization and latency optimization (Innovation)

This stage focuses on reducing CPU inference latency without discarding model quality.

Pipeline steps:

1. Export the trained XGBoost model to ONNX FP32
2. Generate an int8-quantized ONNX variant using dynamic quantization
3. Run latency benchmarking across native model, ONNX FP32, and ONNX int8
4. Store benchmark and configuration outputs in artifact metadata for reproducibility

What quantization changes internally:

- Converts eligible floating-point operators and weights to lower-precision integer-friendly representations
- Reduces memory bandwidth pressure during inference
- Improves CPU throughput in many real-world deployment scenarios

Benchmark methodology:

- Repeated forward-pass timing over representative feature batches
- Compares average latency and relative speedup factor
- Uses the same feature schema across all three runtime paths for fair comparison

Quality and safety checks:

- Validate that prediction outputs remain numerically stable after quantization
- Check that class ranking behavior does not degrade for minority attack families
- Keep native model path available as a fallback when quantized behavior is not acceptable

Deployment interpretation:

- ONNX FP32 is typically the compatibility baseline for cross-runtime serving
- ONNX int8 is the performance-focused option for CPU-constrained environments
- The metadata report helps choose the best operating point for quality-latency tradeoff

Limitations to keep in mind:

- Not every operator receives equal speedup from quantization
- Gains depend on hardware, batch size, and runtime provider
- Accuracy impact is usually small but must be validated on your target traffic distribution

## Repository files and contracts

- `data_preprocessing.ipynb`: preprocessing, feature engineering, PCA
- `ensemble_modeling.ipynb`: model reuse/tuning, ensemble, quantization
- `data.csv`: raw source dataset

## Run order

1. Run `data_preprocessing.ipynb`
2. Run `ensemble_modeling.ipynb`

## Dependencies

Required:

- Python 3
- pandas, numpy, scikit-learn
- catboost
- xgboost
- optuna
- onnxruntime
- skl2onnx
