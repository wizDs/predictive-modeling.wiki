# Core abstractions: training and inference (acquisition runners)

Scope: the **acquisition** runners that train a model (`model_train.Default`) and infer with it (`prediction_runners.predictors.Default`). Out of scope: churn runners, and the historical-predictions / stacked / extrapolation family (`model_train_historical_preds`, `StackedDefault`).

Code lives under the `churney` namespace in `src/`. The Vertex AI entrypoints are `apps/estuary/main_model_train.py` and `main_model_infer.py`.

## 1. Big picture

```mermaid
flowchart LR
    subgraph Entry["apps/estuary (Vertex AI jobs)"]
        MT[main_model_train.py]
        MI[main_model_infer.py]
    end
    subgraph Spec["Pydantic specs (churney.interfaces)"]
        TI[TrainInputInterface → ResolvedTrainInputInterface]
        II[InferInputInterface → ResolvedInferInputInterface]
    end
    subgraph Runners["Runners (template-method ABCs)"]
        TR[model_train.Default]
        PR[predictors.Default]
    end
    subgraph Parts["Pluggable parts (churney.shared)"]
        FP[FeatureProc]
        TM[TabularModel]
        PP[PostProc]
    end
    subgraph IO["Persistence and state"]
        RW[Reader / Writer protocols]
        ST[State services - BigQuery]
        PS[prediction_storage - BigQuery]
    end
    MT --> TI --> TR
    MI --> II --> PR
    TR --> FP & TM
    PR --> FP & TM & PP
    TR & PR --> RW & ST & PS
```

Four ideas carry the whole design:

1. A **Pydantic spec** says *what* to run.
2. An **abstract runner** fixes the *order* of steps in `run()`.
3. **Pluggable parts** (preprocessor, model, post-processor) are built from config by factories in `churney.shared.get_model`.
4. All side effects (GCS, BigQuery, Vertex) go through an injected **environment**.

## 2. Core abstractions

### 2.1 Specs (`src/interfaces/.../modeling_interfaces.py`, `model_components/`)

| Abstraction | Role |
|---|---|
| `TrainInputInterface` → `ResolvedTrainInputInterface` | Original job input, then the same with dataset names, run paths and state tables resolved. Runners only see the resolved form, and it is stored alongside the model. |
| `InferInputInterface` → `ResolvedInferInputInterface` | Same for inference: dataset prefix, lookahead hours, `post_processor`, `store_infer`. |
| `ModelMatchId` | Key that ties a trained model to the infer job that should use it. |
| `model_interface.ModelType` | Union of model configs (`CatboostRegressor`, `LightGBMRegressor`, `CatboostZeroInflatedModel`, …), all extending `BasicModel`. |
| `pre_proc_interface.PreProcessType` | Union of preprocessor configs. |
| `post_proc_interface.PostProcessorType` | Union of post-processor configs (includes `ChainPostProcessor`). |

Config types are plain data. The runtime class is created by `get_model.model_from_type`, `preprocess_from_type`, `postprocess_from_type` (and `any_model_from_type`).

### 2.2 Pluggable parts (`src/shared`)

```mermaid
classDiagram
    class FeatureProc {
        <<abstract>>
        +fit(x)
        +process_x(x)
        +process_y_train(x, y)
        +process_prediction(x, pred)
        +get_target(y, target_name)
        +known_ltv_at_feature_hour(x)
        +required_column_names(...)
        +store / load
    }
    class TabularModel {
        <<abstract>>
        +fit(x_train, y_train, x_val, y_val, weights)
        +predict(x) DataFrame
        #_fit(...)
        #_predict(x)
        +get_feature_importance()
        +get_fitting_params()
        +store / load
    }
    class PostProc {
        <<abstract>>
        +transform(df) final
        #_transform(df)
        +expected_schema
        +output_type
        +check_compatibility(columns)
    }
    TabularModel <|-- CatboostRegressor
    TabularModel <|-- LightGBMRegressor
    FeatureProc <|-- BasicFeatureProc
    FeatureProc <|-- PCAFeatureProc
    PostProc <|-- Multiplier
    PostProc <|-- Binning
    PostProc <|-- ChainPostProcessor
```

(Abbreviated. See `shared/models/`, `shared/feature_proc/feature_proc_zoo/`, `shared/post_proc/post_proc_zoo/`.)

### 2.3 Runners

**`Trainer`** (`model_train/trainers/trainer.py`) is generic over ten type variables (`ModelState, Model, Preprocessor, Data, Prediction, Evaluate, Metrics, Log, ColumnInformation, Output`). `run()` is fixed:

```mermaid
flowchart TD
    A[read_data → train, test, column_information] --> B[get_preprocesser]
    B --> C[train_preprocesser - fit on train only]
    C --> D[get_model]
    D --> E[train_model]
    E --> F[get_predictions on test]
    F --> G[evaluate]
    G --> H[get_param_log, get_metrics]
    H --> I[log - Vertex HPT and Experiments]
    I --> J[create_model_state_data]
    J --> K[write_model - GCS]
    K --> L[write_train_state - BigQuery]
    L --> M[persist_predictions - BigQuery]
    M --> N[output]
```

**`Predictor`** (`prediction_runners/predictors/predictor.py`) is generic over six type variables. `run()` is fixed:

```mermaid
flowchart TD
    A[read_model_state - BigQuery] --> B[read_model - GCS]
    B --> C[read_data]
    C --> D[predict]
    D --> E[post_process]
    E --> F[write_predictions - GCS, picked up by Sender]
    F --> G[write_infer_state - BigQuery]
    G --> H{do_persist_predictions?}
    H -- yes --> I[persist processed and raw predictions, create currency view]
    H -- no --> J[output]
    I --> J
```

Concrete: `model_train.Default` and `predictors.Default` (marked `@final`).

### 2.4 Environment, IO and state

| Abstraction | Role |
|---|---|
| `Reader[In, Out]`, `Writer[In]` (`shared/reader_writer.py`) | Structural `Protocol`s. The only contract between runners and storage. |
| `DefaultGCSModelReaderWriter` | Writes and reads `(train_input, preprocess, model)` as one artifact on GCS. |
| `prediction_reader_writers.DefaultGCS` | Writes final user predictions to GCS for the Sender. |
| `TrainerEnvironment`, `PredictorEnvironment` (`state_services/environment.py`) | Dependency-injection containers: clients, reader/writer factories, state-service factories. |
| `ModelStateService` → `ModelReleaseTableSchema` | One row per trained model: original and resolved train input, GCS path, metrics, id. |
| `InferStateService` → `InferStateTableSchema` | One row per infer run. |
| `DatasetStateService`, `PrepareStateService` | Which dataset and prepare run a model was trained and inferred on. |
| `PredictionStorageService` | BigQuery prediction tables: `VALIDATION_AFTER_TRAIN`, `LIVE_RAW_MODEL`, `LIVE_POST_PROCESSED_MODEL`. |
| `FeaturesTargetsPL` | The data container: `user_ids`, `features`, `targets`. |

### 2.5 How train and infer meet

They never call each other. They share state tables and a GCS artifact:

```mermaid
sequenceDiagram
    participant T as Trainer
    participant G as GCS
    participant MS as Model-release table
    participant P as Predictor
    participant IS as Infer-state table
    T->>G: write_model (train_input + preprocessor + model)
    T->>MS: write ModelReleaseTableSchema (keyed by model_match_id)
    P->>MS: read(model_match_id, dataset table, infer dataset)
    P->>G: read_model
    P->>IS: write InferStateTableSchema
```

## 3. Important properties for a new project

### 3.1 Contracts and invariants

**Prediction schema**
- Columns come from `interfaces.prediction_table.Column`: `USER_ID`, `PLTV`, `INCREMENTAL_PLTV`, `KNOWN_LTV_AT_FEATURE_HOUR`, `TARGET`.
- The relation `pltv = incremental_pltv + known_ltv_at_feature_hour` holds in both trainer and `infer_tabular.infer`.
- The model predicts **incremental** pLTV. The preprocessor un-scales it (`process_prediction`) and supplies the known LTV.

**Artifact**
- The stored artifact is the triple `train_input`, `preprocess`, `model`.
- Inference never rebuilds the preprocessor or model from config. It loads the fitted objects.
- The resolved train input is stored in the model-release table row too.

**Two things must match between train and infer**
- `ModelMatchId`: infer finds its model by it.
- `user_centric_lookahead_hours_tuple`: `read_model` raises `ValueError` if the model's value differs from the infer job's.

**Datasets**
- Infer requires a `PrefixDataset`, resolved through the dataset state table. Anything else raises.
- Training requires non-empty train and test sets, otherwise `read_data` raises with the filters in the message.

### 3.2 Model (`TabularModel`) rules

- Implement `_fit`, `_predict`, `get_fitting_params`, `store`, `load`. Public `fit`/`predict` are templates. Don't override them.
- `fit` asserts the model is not already fitted. `predict` asserts it is.
- Declare supported column types with `support_numeric/bool/categorical/text`. Unsupported column kinds are dropped by `get_columns`.
- `cap_predictions=True` clips predictions to the training min/max. This matters for tree models.
- If the training target is constant, `fit` flips one value so training still runs.
- `empty_init()` must work with empty column lists, since loading constructs an empty instance and then calls `load`.
- `predict` must return a DataFrame containing `INCREMENTAL_PLTV` for the regression path.
- `model_train.Default` raises if the model from config is not a `TabularModel`.

### 3.3 Preprocessor (`FeatureProc`) rules

- Fitted on the training split only (`train_preprocesser`).
- It owns target extraction, sample weights, validation splitting, un-scaling of predictions and the known LTV, not just feature transforms.
- `required_column_names` tells the model which columns survive preprocessing. Build the model after the preprocessor is fitted.
- `store` raises if not fitted, and `load` raises if already fitted.

### 3.4 Post-processor (`PostProc`) rules

- Implement `_transform`, `expected_schema`, `output_type`. `transform` is `@final` and checks the input columns against `expected_schema` first.
- Runs only at inference, never during training.
- In `Default.post_process`, the output is rebuilt with only `USER_ID` and `PLTV`. Anything else you compute is dropped.
- Raw predictions are persisted separately from processed ones.

### 3.5 Runner rules

- Put ordering in the ABC's `run()`. Concrete classes only implement steps.
- Steps take **keyword-only** arguments.
- Training log side effects: Vertex HPT metric if `hpt_eval_metric` is set, and Vertex Experiments if `log_in_vertex_ai_experiments` and a run name are set.
- `create_model_state_data` currently always writes `state="released"`. There is no gating on evaluation (marked TODO in code).
- Inference writes to GCS only if `store_infer` is set (otherwise it logs a warning). It writes to BigQuery only if `store_infer_to_bigquery` is true.
- GCS column names for the Sender differ from internal ones (`Column.gcs_name()`).
- The trainer currently uses the test split for validation during fitting (TODO `DS-754`).

### 3.6 Environment and IO rules

- Every runner takes an environment. Do not create BigQuery or Storage clients inside runner code. If you must, always pass the project.
- Reader and writer implementations are chosen by literal fields on the input (`model_reader_writer_type`, `prediction_reader_writer_type`, currently only `"Default"`). The entrypoint dispatches with `match` and `assert_never`, so adding a literal forces you to handle it everywhere.
- Every BigQuery call goes through `core.bigquery` with a `query_type` that is unique in the codebase.

### 3.7 Repo conventions that affect new code

- Python 3.11, mypy strict, Black at 120 characters.
- Import modules, not objects, in the order set in `AGENTS.md`.
- Use `Sequence`/`Mapping` for type hints.
- `@dataclass(kw_only=True, frozen=True)`.
- Exhaustive `match`/`assert_never` over unions and enums.
- No global random seeds. Pass generators in.
- Private (`_`-prefixed) by default for module-level helpers.
- Each package has its own `pyproject.toml`, and `src/` path dependencies need `develop = true`.

## 4. Checklist for a new project

1. **Define the specs.** Create the config models (`BasicModel` subclasses, preprocessor and post-processor configs). Add each to its union type. Keep them pure data and serializable.
2. **Implement the parts.** Subclass `TabularModel`, `FeatureProc` and `PostProc`. Add a branch for each in the `get_model.*_from_type` functions.
3. **Choose the runner.** Reuse `model_train.Default` and `predictors.Default` if your model is a `TabularModel` and the data is `FeaturesTargetsPL`. Otherwise subclass `Trainer` / `Predictor` and pick the generic type variables.
4. **Decide the artifact.** Reuse `DefaultGCSModelReaderWriter`, or implement `Reader`/`Writer` and add a literal and factory case in `main_model_*.py`.
5. **Wire state.** Make sure the `ModelMatchId`, model-release table, dataset state table and infer-state table ids are produced by your schedule or config.
6. **Check train/infer agreement.** Same lookahead hours, same dataset prefix scheme, and a post-processor whose `expected_schema` matches what your model outputs.
7. **Add tests.** Cover each pluggable part, and drive each runner with a fake environment (in-memory readers and writers).
8. **Run** `poetry run mypy --explicit-package-bases .`, `black`, and `pytest` in each touched package.

## 5. Related code to read first

| Topic | File |
|---|---|
| Train entrypoint and dispatch | `apps/estuary/main_model_train.py` |
| Infer entrypoint and dispatch | `apps/estuary/main_model_infer.py` |
| Trainer ABC and default | `src/model_train/.../trainers/trainer.py`, `default.py` |
| Predictor ABC and default | `src/prediction_runners/.../predictors/predictor.py`, `default.py` |
| Model, preprocessor and post-processor ABCs | `src/shared/.../tabular_model.py`, `feature_proc/feature_proc.py`, `post_proc/post_proc.py` |
| Factories | `src/shared/.../get_model.py` |
| Specs | `src/interfaces/.../modeling_interfaces.py`, `model_components/` |
| Infer glue | `src/modeling_tabular/.../infer/infer_tabular.py` |
| Environment and state | `src/state_services/.../environment.py`, `model_state_service.py` |
