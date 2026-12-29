# Time to Next Purchase

**[Read the original training script](train_model_return_pycaret.py)**

This script prepares a cohort of observed returns, builds features and trains a PyCaret regression model with XGBoost. The target is time to another purchase. The observed-return filter limits how the model can be interpreted for customers without a recorded return.

## Source and reproducibility

The file above is an unchanged historical source snapshot, including exploratory branches and comments. It requires the original data environment and supporting modules that are not bundled here. It contains database access calls. Review the source before running it. No customer dataset, credentials or trained model files are included.

## Separate synthetic example

The [runnable example](examples/README.md) is a later, simplified reconstruction. Run its commands from the `examples` directory. Its tests and metrics apply only to generated data. They do not validate the historical model.
