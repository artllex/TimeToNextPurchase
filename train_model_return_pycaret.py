#%% # IMPORT MODULES
import pandas as pd
import numpy as np
# pipeline
from sklearn.model_selection import StratifiedKFold
from pycaret.regression import (
    setup, compare_models, create_model, stack_models, plot_model, add_metric,
    dashboard, get_leaderboard, evaluate_model, get_config, pull, models,
    interpret_model, finalize_model, predict_model, save_model, tune_model, 
    save_model, load_model)
from sklearn.model_selection import StratifiedGroupKFold
from data_classes.time_ordered_k_fold import TimeOrderedKFold
from data_classes.encoder_selector import EncoderSelector
from data_classes.pipeline import PipelineUtilities
from sklearn.preprocessing import TargetEncoder
from sklearn.inspection import PartialDependenceDisplay
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt
import seaborn as sns
# classes
from datagetter.data_getter import DataGetter
from data_classes.dataset_class import DataSet
from data_classes.imputer import Imputer
from data_classes.colinearity import CollinearityCleaner
from data_classes.feature_adder import FeatureAdder
from data_classes.model_runner import ModelRunner
# MODEL SKLEARN
from sklearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from sklearn.metrics import (roc_auc_score, accuracy_score, precision_score, 
                             recall_score, f1_score, precision_recall_curve)
from sklearn.metrics import median_absolute_error, make_scorer
import optuna
import shap
import joblib
# config
import config.config_m_reg as config
from config.connections import Connections
import datagetter.sql_query as sql_query
csv_filename = 'datagetter/dataset.csv'

dataset = config.dataset
engine = Connections.polaczenie_hurtownia_master()
sql_query.full_dataset = sql_query.full_dataset.replace(
    "main_date < GETDATE()",
    "main_date BETWEEN '2020-01-01' AND GETDATE()"
)

#%%
print("GET DATA")
DataSet.clean_reports_folder("reports", use=config.pipe["save_plots"])
df = DataGetter.get_data(
    **config.common_params,
    engine=engine,
    sql=sql_query.full_dataset,
    csv_filename=csv_filename)
#   ustawienia kolumn - pre-feature generation
df = DataGetter.dtype_conv_w_map(df, config.dtype_mapping)
df = DataGetter.dtype_conv_str_to_cat(df, columns=['user_description'])
#%%
#   generowanie kolumn
df = FeatureAdder.add_bok_features_if_needed(df, config, csv_filename, engine)
df = FeatureAdder.add_airport_features_if_needed(df, config, csv_filename, engine)
df = FeatureAdder.encode_certain_features(df, dataset)
df = FeatureAdder.calculate_target_days(df) # model Dawida
#   ustawienia kolumn - post-feature generation
df = DataGetter.dtype_conv_w_map(df, config.dtype_mapping)
#   filtry
id_col = 'household_id'
date_col = 'main_date'
df = df.loc[~df['status_id'].isin([104, 1, 6, 0])]
df = df.sort_values(by=[id_col, date_col])
df['next_purchase_time'] = (df.groupby(id_col)[date_col]
                            .diff().shift(-1).dt.days)
df['next_purchase_time'] = df['next_purchase_time'].fillna(9999)
if True:
    df = df.loc[df['next_purchase_time'] >= 30]
else:
    if "row_multi" in df.columns:
        df = df.query("row_multi == 1")
        df = df.drop(columns=["row_multi"])
df = DataGetter.filter_by_target_days_and_date(df)
df = df.loc[((df['main_date'] < pd.to_datetime('2019-01-01'))
             |(df['main_date'] >= pd.to_datetime('2020-09-01')))]
#df = df.query("nth_purch_potential == 1")
#   ustawienia kolumn - post-feature generation
df = DataGetter.dtype_conv_w_map(df, config.dtype_mapping)
#   wstępne czyszczenie
df = Imputer.fill_miss_tail_w_avg(df, config.cols_fill_tail, 'main_date')
df = Imputer.fill_miss_w_avg(df, cols=config.cols_to_fill)
df = DataGetter.convert_missing_to_nan(df, config)
#   drop cols
df = DataGetter.drop_cols(df, cols=list(dict.fromkeys(config.drop_cols)))
df, _ = DataGetter.low_var_cols(df, remove=True)
cols_to_del = [el for el in df if '_today' in el 
               or '_yr' in el or 'blocked_period' in el 
               or '_next_order_' in el or '_row' in el
               or 'row_' in el or 'after_order' in el
               or 'next_purchase' in el or 'next_order' in el]
df = DataGetter.drop_cols(df, cols=list(cols_to_del))
#   select cols 
if dataset.get("predefined_features"):
    all_cols = ([dataset["target_col"]] + config.alt_cols 
                + config.date_cols + config.features + config.other_cols)
    df = df[list(dict.fromkeys(all_cols))]
#   sampling
df = DataGetter.apply_turbo_sampling(df, dataset, config.seed)
# 90 dniowe koszyki dni do powrotu
reti_bins = np.array([27.478, 120., 210., 300., 390., 450., 550.])
df['target_bins'] = pd.cut(df['target_days'], bins=reti_bins).astype('str')
#   przegląd zbioru
DataGetter.validate_cols(df, config.dtype_mapping.keys()) # viz
DataGetter.check_missing_data(df)                         # viz
DataGetter.print_class_distribution(df, dataset["target_col"])
#dtale.show(df.head())                                     # viz

# %%
print("SPLIT DATASET")
other_cols=['household_id', 'order_id']
ds = DataSet(df, target_col=dataset["target_col"] 
               , alt_cols=config.alt_cols
               , other_cols=config.other_cols + ['target_bins']
               , date_cols=['main_date'])
DataSet.split_test_set(ds, config)
if "cv_folds" in dataset:
    skf = (StratifiedKFold(
        dataset["cv_folds"], shuffle=True, random_state=config.seed))
    tokf = TimeOrderedKFold(n_splits=dataset["cv_folds"])
    sgkf = (StratifiedGroupKFold(
        dataset["cv_folds"], shuffle=True, random_state=config.seed))
    cv = skf
    ds.cv_generic(cv, X=ds.df)
else: 
    cv = None
    sgkf = None
#   list of cols & colinearity
list_num_cols = ds.X.select_dtypes(['int', 'float']).columns.tolist()
list_cat_cols = ds.X.select_dtypes(['object', 'category']).columns.tolist()
list_num_neg_cols = DataGetter.check_negative_values(df)
DataGetter.print_class_distribution(df=pd.concat([ds.X, ds.y], axis=1), 
                                    target_col=dataset["target_col"])
CollinearityCleaner.rm_colinear_cols(ds, config, list_num_cols, list_cat_cols, 
                                     config.f_selection["colinearity_analyser"])

#%%
print("CREATE PIPELINE")
enc_selector = (EncoderSelector(config.pipe["cat_cardinality"], list_cat_cols)
                .fit(ds.X))
target_enc = TargetEncoder(target_type=dataset["target_type"], smooth='auto', 
                           shuffle=True, random_state=config.seed)
pipeline = PipelineUtilities()
pipe = pipeline.build_pipeline(
    imp_custom_mapping=config.imp_custom_mapping,
    list_num_negative_cols=list_num_neg_cols,
    list_num_cols=list_num_cols,
    list_cat_cols=list_cat_cols,
    target_enc_cols=enc_selector.target_encoding_cols_,
    onehot_enc_cols=enc_selector.onehot_encoding_cols_,
    target_col=ds.target_col,
    pipe_params=config.pipe, 
    random_state=config.seed,
    verbose=config.verbose,
    target_type=dataset["target_type"])
pipe    # viz

#%%
print("DATA FOR ANY TYPE OF MODEL")
ds, list_cat_cols = pipeline.prepare_before_pycaret(
    ds, pipeline, pipe, list_cat_cols, config.pipe["b4pycaret"])
#   train data
train_df = pd.concat([
    ds.y if ds.trans_y is None or not config.pipe["b4pycaret"] else ds.trans_y, 
    ds.X if not config.pipe["b4pycaret"] else ds.trans_X
    ], axis=1)
train_df[ds.target_col] = train_df[ds.target_col].astype(int)
#   test data
test_df = pd.concat([
    ds.y_test_all,
    ds.X_test_all
    ], axis=1)
test_df[ds.target_col] = test_df[ds.target_col].astype(int)
#   feature selection
if config.f_selection["feature_selection"]:
    if config.f_selection["RFE_method"] == "loop": 
        n_features_list = list(range(1, 200, 1))
        rfe_models, rfe_metrics, selected_features = (
            PipelineUtilities.try_all_n_features(
            n_features_list, train_df, test_df, ds, config, df, list_cat_cols, 
            sgkf, cv, pipeline, PipelineUtilities, target_enc, 
            config.pipe["cat_cardinality"], use_cv_selection=False))
        pycaret_selection = False
    elif config.f_selection["RFE_method"] == "single":
        find_best_n_with_cv = True
        train_df_rfe, test_df_rfe, selected_features = (
            pipeline.select_features_rfe_with_lgbm(
                train_df, test_df, ds, config, execute=True,
                n_features_to_select=config.f_selection["n_features"], 
                use_cv_selection=find_best_n_with_cv))
        pycaret_selection = False
    elif config.f_selection["RFE_method"] == "pycaret":
        pycaret_selection = True
    raise SystemExit
else:
    train = train_df
    test = test_df
    pycaret_selection = False
#   restore cols
if config.restore:
    cols_to_add = [col for col in config.restore if col not in train.columns]
    train = train.join(df[cols_to_add], how='left')
    test = test.join(df[cols_to_add], how='left')
#   data_cols
date_cols = [col for col in (ds.date_cols or []) if col in ds.df.columns]
if date_cols:
    train = train.join(df[date_cols], how='left')
    test = test.join(df[date_cols], how='left')
#   rest of variables
fold_strategy = sgkf if config.pipe["b4pycaret"] else cv
fold_groups = ds.fold_map if config.pipe["b4pycaret"] else None
cat_features = [col for col in list_cat_cols if col in train.columns.tolist()]
# special filters
if False:
    train = train.join(df[['phone_action_1', 'email_action_5']], how='left')
    if True:
        train = train.loc[train['phone_action_1'].notna()]
    else:
        train = train.loc[train['email_action_5'].notna()]
    train = train.drop(columns=['phone_action_1', 'email_action_5'])
    test = test.join(df[['phone_action_1', 'email_action_5']], how='left')
    if True:
        test = test.loc[test['phone_action_1'].notna()]
    else:
        test = test.loc[test['email_action_5'].notna()]
    test = test.drop(columns=['phone_action_1', 'email_action_5'])
# sklearn df
X_train = train.drop(columns=[ds.target_col] + ds.date_cols)
y_train = train[ds.target_col]
X_test = test.drop(columns=[ds.target_col] + ds.date_cols)
y_test = test[ds.target_col]

#%%
if cv is not None:
    for fold_num in range(dataset["cv_folds"]):
        val_idx = ds.fold_map[ds.fold_map == fold_num].index
        val_dates = ds.df.loc[val_idx, "main_date"]
        is_sorted = val_dates.is_monotonic_increasing
        print(f"Fold {fold_num + 1}")
        print(f"Min date: {val_dates.min()}, Max date: {val_dates.max()}")
        print(f"Sorted: {is_sorted}")
        print("-" * 40)

#%%
pycaret_selection = True
print("PYCARET")
exp = setup(data=train,
            test_data=test,
            ignore_features=['main_date', 'order_id'],
            target=ds.target_col,
            preprocess=True,
            custom_pipeline=None if config.pipe["b4pycaret"] else pipe,
            custom_pipeline_position=0,
            imputation_type=None,
            # cross validation:
            fold_strategy=fold_strategy,
            fold_groups=fold_groups,
            fold=ds.fold_map.nunique(),
            # categorical columns:
            categorical_features=cat_features,
            max_encoding_ohe=config.pipe["cat_cardinality"],
            encoding_method=target_enc,
            #feature selection
            feature_selection=pycaret_selection,
            feature_selection_method='classic',
            n_features_to_select=config.f_selection["n_features"],
            # dimension reduction:
            low_variance_threshold=0,
            pca=config.pipe["PCA"],
            pca_method=config.pipe["PCA_method"],
            pca_components=config.pipe["PCA_components"],
            # experiment:
            experiment_name="Return Time Model",
            memory=config.cache_dir,
            session_id=config.seed,
            verbose=config.verbose
            )
PipelineUtilities.print_y_train_distribution(exp)
add_metric('mae_med', 'mae_med', median_absolute_error, greater_is_better=False)

#%%
#   # Compare all models
if False:
    best_models_names = pipeline.get_top3_model_aliases_m_reg(
        #include_models=config.models_m_reg["compare_include"], n=3)
        include_models=['lr', 'en', 'et', 'rf', 'lightgbm', 'br'], n=3, 
        sort='neg_mae_med')
    raise SystemExit

#%% MODELS:
#   # 1. Base models
bprm = {
    'model_name': 'XGBRegressor',
    'objective': 'reg:absoluteerror',
    'quantile_alpha': 0.5,
    'eval_metric': 'mae',
    'n_estimators': 14,
    'max_depth': 2,
    'max_leaves': 1000,
    'max_bin': 1554,
    'grow_policy': 'lossguide',
    'learning_rate': 0.4751881860193973,
    'gamma': 0.5903892857283257,
    'min_child_weight': 0.23738279264717196,
    'max_delta_step': 0.5668453502903746,
    'subsample': 0.568174796884429,
    'colsample_bytree': 0.7864246830020198,
    'reg_alpha': 0.47015887207320656,
    'reg_lambda': 0.7314785659608455
    }

base_model = create_model('xgboost', **bprm)
pred = predict_model(base_model)
metric = exp.pull().copy()

selected_features = base_model.feature_names_in_.tolist()
print("Wybrane cechy:", selected_features)

#%%
if True:
    final_model = finalize_model(base_model)
    final_model
    if False:
        save_model(final_model, 'time_model')
