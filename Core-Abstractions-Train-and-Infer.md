# Core abstractions: training and inference (acquisition runners)

Scope: everything involved in **training a model** and **inferring with a model** for the *acquisition* (pLTV) runners. Churn runners are out of scope.

All code lives under the `churney` namespace in `src/`; the Vertex AI entrypoints are in `apps/estuary/`.

## 1. Big picture

```mermaid
flowchart LR
    subgraph Entry["apps/estuary (Vertex AI jobs)"]
        MT[main_model_train.py]
        MI[main_model_infer.py]
    end

    subgraph Config["Pydantic job specs (churney.interfaces)"]
        TI[TrainInputInterface<br/>TrainInputWithHistoricalPreds…<br/>…AndPartialFollowup]
        II[InferInputInterface<br/>StackedInferInputInterface]
    end

    subgraph Runners["Runners (template-method ABCs)"]
        TR[model_train.Default<br/>model_train_historical_preds.Default<br/>…DefaultTrainerWithPartialFollowups<br/>ExtrapolationTrainer]
        PR[prediction_runners.predictors.Default<br/>…StackedDefault]
    end

    subgraph Parts["Pluggable parts (churney.shared)"]
        FP[FeatureProc<br/>pre-processor]
        TM[TabularModel /<br/>TabularModelWithPartialFollowup]
        PP[PostProc]
    end

    subgraph IO["Persistence & state"]
        RW[Reader / Writer protocols<br/>DefaultGCSModelReaderWriter]
        ST[State services<br/>BigQuery state tables]
        PS[prediction_storage<br/>BigQuery prediction tables]
    end

    MT --> TI --> TR
    MI --> II --> PR
    TR --> FP & TM
    PR --> FP & TM & PP
    TR & PR --> RW & ST & PS
```

The design is the same on both sides:

1. A **Pydantic spec** describes *what* to run (`churney.interfaces.modeling_interfaces`).
2. An **abstract runner** fixes the *order* of steps in a `run()` method (template-method pattern).
3. A concrete runner implements each step by composing **pluggable parts** (preprocessor, model, post-processor) built by factory functions in `churney.shared.get_model`.
4. All side effects (GCS, BigQuery, Vertex) go through an injected **`Environment`**, so runners stay testable.

## 2. Spec layer: Pydantic inputs

Defined in `src/interfaces/churney/interfaces/modeling_interfaces.py` and `model_components/`.

| Concept | Types | Role |
|---|---|---|
| Train input (original) | `TrainInputInterface`, `TrainInputWithHistoricalPredsInterface`, `TrainInputWithHistoricalPredsAndPartialFollowupInterface` | What the scheduler submits. Chosen by `parse_original_input` / a discriminator. |
| Train input (resolved) | `ResolvedTrainInputInterface`, `ResolvedTrainInputWithHistoricalPreds…` | Same, but with dataset names, run paths, state tables resolved. This is what runners consume and what gets stored with the model. |
| Infer input | `InferInputInterface`, `StackedInferInputInterface` (+ `Resolved…`) | Dataset prefix, lookahead hours, post-processor, `store_infer`, optional `ExtrapolationInferInput`. |
| Model identity | `ModelMatchId`, `ModelMatchIdWithDependence` (`BaseModelMatchId`) | Key linking a trained model to the infer job that should use it. `…WithDependence` adds `depend_on_model_ids` for stacked models. |
| Model config | `model_interface.ModelType` (union: `CatboostRegressor`, `CatboostZeroInflatedModel`, `CatboostClassifier`, `LightGBMRegressor`, `ClusteringModel`, `DummyModel`, …) | Hyper-parameters per model. All extend `BasicModel`, which also declares `output_schema()`. |
| Partial-followup model config | `model_partial_followup_interface.StackedLvl2WithExtrapolationModel` | Level-2 model config. |
| Preprocessor config | `pre_proc_interface.PreProcessType` (`BasicFeatureProc`, `BasicFeatureScaler`, `BasicFeatureProcRelative`, `UnitValueRelativeFeatureProc`, `PCAFeatureProc`) | |
| Post-processor config | `post_proc_interface.PostProcessorType` (`PassThrough`, `Binning`, `Multiplier`, `TotalCap`, `PiecewiseLinearModifier`, `ChainPostProcessor`, …) | |
| Extrapolation config | `extrapolation_interface.LegacyExtrapolationModel`, `ExtrapolationModelV2`, `HeuristicFunctionType` | |

**Pattern:** the config types are plain data. The matching runtime class is looked up in `churney.shared.get_model`:

- `model_from_type(model_type, basic_column)` → `TabularModel`
- `partial_followup_model_from_type(...)` → `TabularModelWithPartialFollowup`
- `any_model_from_type(...)` → either of the above
- `preprocess_from_type(...)` → `FeatureProc`
- `postprocess_from_type(...)` → `PostProc`

## 3. Pluggable parts (`src/shared`)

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
        +store(path_dir, suffix)
        +load(path_dir, suffix)
    }
    class TabularModel {
        <<abstract>>
        +fit(x_train, y_train, x_val, y_val, weights...)
        +predict(x) DataFrame
        #_fit(...)
        #_predict(x)
        +get_feature_importance()
        +get_fitting_params()
        +store(path_dir, suffix)
        +load(path_dir, suffix)
    }
    class TabularModelWithPartialFollowup {
        <<abstract>>
        +fit(...)
        +predict(x)
        +get_additional_infer_columns()
    }
    class PostProc {
        <<abstract>>
        +transform(df) DoubleArray
        #_transform(df)
        +expected_schema()
        +check_compatibility(columns)
        +interface_type()
    }
    class AbstractExtrapolationModel {
        <<abstract>>
        +fit(data)
        +predict(data)
    }
    TabularModel <|-- CatboostRegressor
    TabularModel <|-- LightGBMRegressor
    TabularModel <|-- CatboostZeroInflatedModel
    TabularModel <|-- CatboostClassifier
    TabularModelWithPartialFollowup <|-- StackedLvl2WithExtrapolationModel
    FeatureProc <|-- BasicFeatureProc
    FeatureProc <|-- PCAFeatureProc
    PostProc <|-- ChainPostProcessor
    PostProc <|-- Multiplier
    PostProc <|-- Binning
```

(Class lists are abbreviated; see `shared/models/`, `shared/feature_proc/feature_proc_zoo/`, `shared/post_proc/post_proc_zoo/`.)

Key points:

- **`TabularModel`** is a template: public `fit`/`predict` do validation, column selection, constant-target handling and prediction capping, then delegate to `_fit`/`_predict`. Which column types a model supports is declared by the `support_numeric/bool/categorical/text` flags.
- **`FeatureProc`** is fitted on training data only, and also owns target handling (`get_target`), sample weights, un-scaling predictions (`process_prediction`) and the known LTV at the feature hour. It is serialized together with the model.
- **`PostProc`** only runs at inference time. It maps raw model output to the final `PLTV` value that gets sent downstream. `ChainPostProcessor` composes several.
- **Prediction schema contract:** columns are defined in `interfaces.prediction_table.Column` (`USER_ID`, `PLTV`, `INCREMENTAL_PLTV`, `KNOWN_LTV_AT_FEATURE_HOUR`, `TARGET`, …). Models, post-processors and `expected_schema()` / `check_compatibility()` are all written against it.
- `pltv = incremental_pltv + known_ltv_at_feature_hour`.

## 4. Training runners

### 4.1 Base: `model_train.trainers.trainer.Trainer`

Generic over `ModelState, Model, Preprocessor, Data, Prediction, Evaluate, Metrics, Log, ColumnInformation, Output`. `run()` is the fixed pipeline:

```mermaid
flowchart TD
    A[read_data<br/>train, test, column_information] --> B[get_preprocesser]
    B --> C[train_preprocesser]
    C --> D[get_model]
    D --> E[train_model]
    E --> F[get_predictions on test set]
    F --> G[evaluate]
    G --> H[get_param_log + get_metrics]
    H --> I[log<br/>Vertex HPT + Experiments]
    I --> J[create_model_state_data]
    J --> K[write_model<br/>GCS]
    K --> L[write_train_state<br/>BigQuery model-release table]
    L --> M[persist_predictions<br/>BigQuery validation-after-train]
    M --> N[output]
```

Concrete: `model_train.Default` (`FeatureProc` + `TabularModel`, single train/test split).

### 4.2 Historical-predictions family: `model_train_historical_preds`

A second `Trainer` ABC (`model_train_historical_preds/trainers/trainer.py`). Instead of one split it **backfills predictions fold by fold**, so that later stages can use out-of-sample predictions from earlier models.

```mermaid
flowchart TD
    R[read_data → full data] --> X[extend_dataset_with_predictions<br/>add level-1 model predictions as features]
    X --> F[get_folds → DataFold: train / val / test]
    F --> S[for each fold: _process_single_fold<br/>preprocess → get_model → train → predict]
    S --> LM[LatestModel: last fold = live model]
    LM --> W[write_predictions all folds → GCS]
    LM --> P[persist_predictions validation → BigQuery]
    LM --> E[evaluate → metrics → model state → write_model → write_train_state]
```

Concepts:

- `DataFold`, `FoldResult`, `LatestModel`, `LatestModelWithModelsPerFold`: dataclasses carrying fold state.
- `folding.FoldStrategy` (`LiveFoldStrategy`, `BackfillFoldStrategy`, `CheatFoldStrategy`, all based on `DatetimeBlock`) decide how time is cut into folds.
- Concrete trainers:

| Trainer | Model type | Purpose |
|---|---|---|
| `Default` | `TabularModel` | Level-1 model with backfilled historical predictions |
| `DefaultTrainerWithPartialFollowups` | `TabularModelWithPartialFollowup` | Level-2 / stacked model. Loads level-1 predictions (`_load_level_1_predictions`) and builds partial-followup targets. |
| `ExtrapolationTrainer` | `LegacyExtrapolationModel` / heuristic function | Not a `Trainer` subclass. Fits the extrapolation (long-horizon) model on the predictions from the above. |

### 4.3 Dispatch

`apps/estuary/main_model_train.py` parses `--pydantic_json` via `modeling_interfaces.parse_original_input`, resolves the input (`train_tabular.resolve_train_input_*`), builds a `TrainerEnvironment`, and picks the runner by input type:

| Input type | Runner |
|---|---|
| `TrainInputInterface` | `model_train.Default` |
| `TrainInputWithHistoricalPredsInterface` | `model_train_historical_preds.Default` |
| `TrainInputWithHistoricalPredsAndPartialFollowupInterface` | `model_train_historical_preds.DefaultTrainerWithPartialFollowups` |

All branches use exhaustive matching with `assert_never`.

## 5. Inference runners

### 5.1 Base: `prediction_runners.predictors.predictor.Predictor`

Generic over `ModelState, Model, Data, Predictions, ProcessedPredictions, Output`.

```mermaid
flowchart TD
    A[read_model_state<br/>BigQuery model-release table] --> B[read_model<br/>GCS → preprocess + model + train_input]
    B --> C[read_data<br/>features for the infer window]
    C --> D[predict]
    D --> E[post_process<br/>PostProc.transform]
    E --> F[write_predictions<br/>GCS, picked up by the Sender]
    F --> G[write_infer_state<br/>BigQuery infer-state table]
    G --> H{do_persist_predictions?}
    H -- yes --> I[persist_processed_predictions<br/>+ persist_model_predictions<br/>+ create_model_predictions_currency_view]
    H -- no --> J[output]
    I --> J
```

Concrete predictors:

| Predictor | Input | Behaviour |
|---|---|---|
| `Default` | `ResolvedInferInputInterface` | Read model → `infer_tabular.infer(preprocesser, model, data)` → post-process. |
| `StackedDefault` | `ResolvedStackedInferInputInterface` | If the model has `depend_on_model_ids`, first runs each level-1 model and extends the dataset with their predictions (`_extend_dataset_with_predictions`). Then runs the level-2 model. If `extrapolation_input` is set, loads the heuristic extrapolation model, optionally combines it with a short-horizon model's predictions, and returns the extrapolated pLTV. |

Both are `@final`. `main_model_infer.py` picks one by matching on the resolved input type.

### 5.2 Model-match handshake

Train and infer never reference each other directly. They meet at state tables:

```mermaid
sequenceDiagram
    participant T as Trainer
    participant MS as Model-release table (BQ)
    participant G as GCS
    participant P as Predictor
    participant IS as Infer-state table (BQ)
    T->>G: write_model (preprocessor + model + train_input)
    T->>MS: write ModelReleaseTableSchema (model_match_id, gcs path, metrics)
    P->>MS: read(model_match_id, dataset table, infer dataset)
    MS-->>P: ModelReleaseTableSchema
    P->>G: read_model
    P->>IS: write InferStateTableSchema
```

`ModelMatchId` is the join key. At read time `Default.read_model` also checks that the model's lookahead hours equal the infer job's.

## 6. Environment, IO and state

| Abstraction | Location | Purpose |
|---|---|---|
| `Reader[ReadInput, ReadOutput]`, `Writer[WriteInput]` | `shared/reader_writer.py` | Structural `Protocol`s. The only contract between runners and storage. |
| `ModelReaderWriter` | `model_reader_writers/model_reader_writer.py` | Combined reader and writer for models. |
| `DefaultGCSModelReaderWriter` | `model_reader_writers/default_gcs.py` | Writes `WriteInput(train_input, preprocess, model)` as a tarball to GCS. Reads back `ReadOutput(train_input, preprocess, model)`. |
| `prediction_reader_writers.DefaultGCS` | `prediction_reader_writers/` | Writes the final user predictions (user id and pLTV) to GCS for the Sender. |
| `Environment`, `TrainerEnvironment`, `PredictorEnvironment` | `state_services/environment.py` | Dependency-injection containers: BigQuery and Storage clients, factories for the model reader/writer, prediction writer and state services. The `model_reader_writer_type` and `prediction_reader_writer_type` fields (currently only `"Default"`) pick the factory. |
| `ModelStateService` | `state_services/model_state_service.py` | `ModelReleaseTableSchema`: original and resolved train input, `model_gcs_path`, metrics, state=`released`, id. |
| `InferStateService` | `state_services/infer_state_service.py` | `InferStateTableSchema` per infer run. |
| `DatasetStateService` / `PrepareStateService` | `state_services/` | Which dataset or prepare run a model was trained and inferred on. |
| `PredictionStorageService` | `prediction_storage` | BigQuery tables for predictions. Types: `VALIDATION_AFTER_TRAIN`, `LIVE_RAW_MODEL`, `LIVE_POST_PROCESSED_MODEL`. |

Data containers: `modeling_tabular.shared.model_types.FeaturesTargetsPL` (`user_ids`, `features`, `targets`) and `…PartialFollowupPL`.

## 7. Supporting packages

| Package | Role |
|---|---|
| `src/modeling_tabular` | Glue between runners and models: `train_tabular` (input resolution, `get_features_targets`, `get_proc_train_val`, param logging), `infer_tabular` (`resolve_infer_input`, `infer`), HPT. |
| `src/dataset_pipeline` | Builds the tabular datasets (`TabularCombinedDataset`) and filtering (`CombinedCond`) that `read_data` consumes. |
| `src/shared` | Models, feature processors, post-processors, type inference, heuristic functions, extrapolation. |
| `src/interfaces` | Pydantic specs shared with schedules, Pulumi and the Sender. |
| `src/schedules`, `src/pulumi_utils` | Build the train and infer inputs per client and wire them into Cloud Workflows. |

## 8. How to extend

| I want to… | Do this |
|---|---|
| Add a new model | Add a config class to `interfaces/model_components/model_interface.py` (extend `BasicModel`, add it to `ModelType`). Implement a `TabularModel` subclass in `shared/models/`. Add a branch in `get_model.model_from_type`. |
| Add a post-processor | Config in `post_proc_interface.py` (add to `PostProcessorType`). Subclass `PostProc` in `post_proc_zoo/`. Add a branch in `get_model.postprocess_from_type`. |
| Add a preprocessor | Same pattern with `pre_proc_interface.py`, `FeatureProc` and `preprocess_from_type`. |
| Change what a run does | Implement or override a step in the concrete `Trainer`/`Predictor`. Don't edit the `run()` order unless every subclass should change. |
| Support a new storage backend | Implement `Reader`/`Writer` for the new location, add a literal to `model_reader_writer_type`, add a factory case in `main_model_*.py`. |

## 9. Observations

- There are **two parallel `Trainer` ABCs** (`model_train` and `model_train_historical_preds`) with the same method vocabulary but different data and fold shapes. Predictors share a single ABC.
- `DataCollection` is defined separately in each trainer module (train/test vs. a single dataset).
- Trainer and predictor `evaluate` logic is duplicated (see the TODO `DS-755` in the code).
- Trainers still use the test set for validation during fitting (TODO `DS-754`).
- `Default` and `StackedDefault` predictors duplicate `_get_features_targets` and the persistence helpers.
