# Time to Next Purchase

**[Read the original training script](train_model_return_pycaret.py)**

This script prepares a cohort of observed returns, builds features and trains a PyCaret regression model with XGBoost. The target is time to another purchase. The observed-return filter limits how the model can be interpreted for customers without a recorded return.

## Source and reproducibility

The file above is an unchanged historical source snapshot, including exploratory branches and comments. It requires the original data environment and supporting modules that are not bundled here. It contains database access calls. Review the source before running it. No customer dataset, credentials or trained model files are included.

## Model workflow

This repository and [the companion model](https://github.com/artllex/CustomerReturnPrediction) share the same historical data preparation and deployment workflow.

| Stage | Source |
| --- | --- |
| Feature engineering | [SQL view](datagetter/sql_model_v2.sql) and [data loading](datagetter/data_getter.py) |
| Training | [Pipeline and feature selection](data_classes/pipeline.py) and [time-ordered folds](data_classes/time_ordered_k_fold.py) |
| Scoring | [Prediction and SQL update utilities](data_classes/model_utility_funcs.py) |
| Scheduling | [Airflow DAG for both models](data_classes/DAG.py) |
| Environment | [Configuration](data_classes/config/config.py) and [connections](data_classes/config/connections.py) |

[Time prediction and monitoring](data_classes/model_time_transform.py) includes forecast dates, SQL updates and rolling PSI. This is a separate historical script from the missing DAG entry point.

The view is the available return-model dataset definition. The training scripts import a missing `sql_query.py`, so the exact query used for each experiment cannot be verified. The time-ordered splitter uses the complement of each validation block, which may include later observations.

The DAG schedules two independent Kubernetes tasks at 09:00 in the scheduler's timezone. Its entry points `predict_return_model.py` and `predict_time_model.py` and the Airflow environment helpers are absent. The DAG and both configuration files are publication copies with infrastructure settings externalized. The other linked source files retain their original contents.

The DAG expects `AIRFLOW_TOOLS_DIR`, `MODEL_REPO_NAME`, `MODEL_OWNER`, `MODEL_IMAGE` and the Airflow variable `model_repository_url`. The connection adapters use environment variables for paths and database access. This archive contains database writes. Review the configuration before running any code.

### Related standalone components

[Imputer](https://github.com/artllex/Imputer) · [OutlierScaler](https://github.com/artllex/OutlierScaler) · [PowerStabilizer](https://github.com/artllex/PowerStabilizer) · [ClassResampler](https://github.com/artllex/ClassResampler) · [EncoderSelector](https://github.com/artllex/EncoderSelector) · [CollinearityCleaner](https://github.com/artllex/CollinearityCleaner) · [PSI](https://github.com/artllex/PopulationStabilityIndex)

## Separate synthetic example

The [runnable example](examples/README.md) is a later, simplified reconstruction. Run its commands from the `examples` directory. Its tests and metrics apply only to generated data. They do not validate the historical model.
