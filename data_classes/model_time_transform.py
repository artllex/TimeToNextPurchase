
#%% # IMPORT MODULES
import numpy as np
import pandas as pd
import os
import pickle
from pathlib import Path
# pipeline
from pycaret.regression import (load_model)
# classes
from datagetter.data_getter import DataGetter
from data_classes.imputer import Imputer
from data_classes.feature_adder import FeatureAdder
from data_classes.model_utility_funcs import (
    CommonModelTransformFunctions, ReturnTimeModelTransformFunctions
    )
# config
import config.config_m_reg as config
import datagetter.sql_query as sql_query
from config.connections import Connections
from datetime import datetime
from dateutil.relativedelta import relativedelta
from data_classes.psi import psi_class
from sqlalchemy.types import (Date, NVARCHAR, Float, Integer)


# ŚCIEŻKI WZGLĘDEM PLIKU
def base_dir() -> Path:
    # Jeśli uruchomione jako skrypt
    if '__file__' in globals():
        return Path(__file__).resolve().parent
    # Fallback (np. notebook)
    return Path(os.getcwd()).resolve()

BASE_DIR = base_dir()
MODEL_PATH = BASE_DIR / "model_objects" / "time_model"
DATASET = BASE_DIR / "datagetter" / "dataset.csv"
BASELINE = BASE_DIR / "model_objects" / "psi_baselines_time.pkl"

csv_filename = DATASET

dataset = config.dataset
engine = Connections.polaczenie_hurtownia_master()

model = load_model(MODEL_PATH)

fresh_dataset = True
if fresh_dataset:
    config.common_params = {
        'use_csv': False,
        'export_dataset': False
        }
    if_exists="append"
else:
    if_exists="replace"

csv_filename = (
    None
    if fresh_dataset else DATASET)
sql_dataset = (
    sql_query.fresh_history_dataset 
    if fresh_dataset else sql_query.full_dataset)

#%%
if fresh_dataset:
    df_current_db = DataGetter.get_data(
        engine=engine,
        sql=config.sql_query_current_db
        )
else:
    df_current_db = DataGetter.get_data(
        engine=engine,
        sql=config.sql_query_current_db_top_1
        )
    df_current_db = df_current_db.head(0)
    
#%%
print("GET DATA")
df = DataGetter.get_data(
    **config.common_params,
    engine=engine,
    sql=sql_dataset,
    csv_filename=csv_filename
    )
print(df.head())

#   ustawienia kolumn - pre-feature generation
df = DataGetter.dtype_conv_w_map(df, config.dtype_mapping)
df = DataGetter.dtype_conv_str_to_cat(df, columns=['user_description'])
#%%
#   generowanie kolumn
add_features_if_needed = [df, config, csv_filename, engine]
df = FeatureAdder.add_bok_features_if_needed(*add_features_if_needed)
df = FeatureAdder.add_airport_features_if_needed(*add_features_if_needed)
df = FeatureAdder.encode_certain_features(df, dataset)
df = FeatureAdder.calculate_target_days(df) # model Dawida
#   ustawienia kolumn - post-feature generation
df = DataGetter.dtype_conv_w_map(df, config.dtype_mapping)
#   filtry
df = df.loc[~df['status_id'].isin([104, 1, 6, 0])]
if fresh_dataset:
    today = pd.to_datetime(datetime.today().date())
    eighteen_mth_ago = today - relativedelta(months=18)
    df = df.loc[(df['main_date'] >= eighteen_mth_ago) & 
                (df['main_date'] <= today)]
#   ustawienia kolumn - post-feature generation
df = DataGetter.dtype_conv_w_map(df, config.dtype_mapping)
#   wstępne czyszczenie
df = Imputer.fill_miss_tail_w_avg(df, config.cols_fill_tail, 'main_date')
df = Imputer.fill_miss_w_avg(df, cols=config.cols_to_fill)
df = DataGetter.convert_missing_to_nan(df, config)
#   drop cols
df = DataGetter.drop_cols(df, cols=list(dict.fromkeys(config.drop_cols)))
cols_to_del = [el for el in df if '_today' in el 
            or '_yr' in el or 'blocked_period' in el 
            or '_next_order_' in el or '_row' in el
            or 'row_' in el or 'after_order' in el
            or 'next_purchase' in el or 'next_order' in el]
df = DataGetter.drop_cols(df, cols=list(cols_to_del))
#   select cols 
if False:   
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
DataGetter.validate_cols(df, config.features +            # viz
                        [dataset["target_col"]] + config.date_cols)
DataGetter.check_missing_data(df)                         # viz
DataGetter.print_class_distribution(df, dataset["target_col"])
#dtale.show(df.head())     

df_other_cols = df.drop(columns=config.features)
df = df[config.features]

#%%
results = ReturnTimeModelTransformFunctions.generate_time_pred_results(
    model=model,
    df=df,
    df_other_cols=df_other_cols,
    dataset=dataset
    )
results, df_current_db = (
    CommonModelTransformFunctions.align_order_id_dtypes(results, df_current_db)
    )
results = pd.concat([results, df], axis=1).reset_index(drop=True)

new_rows = results[~results['order_id'].isin(df_current_db['order_id'])]
common_rows = results[results['order_id'].isin(df_current_db['order_id'])]
rows_to_update = common_rows[common_rows['pred_label_at_first'].notna()]
rest_of_18m_rows = common_rows[~common_rows["order_id"]
                            .isin(rows_to_update["order_id"])]

#%%
sql_dtype_mapping = {
    "main_date": Date(),
    "household_id": Integer(),
    "order_id": Integer(),
    "target_days": Integer(),
    "pred_label": Float(),
    "pred_date": Date(),
    "pred_label_at_first": Float(),
    "pred_date_at_first": Date(),
    "reportAt_diff": Float(),
    "row": Float(),
    "nth_purch_potential": Float(),
    "city_lud": Float(),
    "client_age": Float(),
    "pax": Float(),
    "tripDuration": Float(),
    "hotel_category_avg_woy": Float(),
    "reportAt_diff_last_end": Float(),
    "TTV_tr_avg_woy": Float(),
    "reportAt_diff_purch": Float(),
    "TTV_tr_std_woy": Float(),
    "status_id": Integer(),
    "dayToStart": Float(),
    "createdAt_diff": Float(),
    "price": Float(),
    "country_name": Integer(),
    "TO_name": Integer(),
    "salesGroup_id": Integer(),
    "Destination_id": Integer(),
    "airlines_id": Integer(),
    "clients_buying_7d": Float(),
    "pct_anulowanych": Float(),
    "SYM": Integer(),
    "startAt_mth_cos": Float(),
    "startAt_woy": Float(),
    "participant_occurrences": Float(),
    "user_description": Integer(),
    "nearest_sales_group_id": Integer(),
    "day_number": Float(),
    "price_per_pax": Float(),
    "avg_return_prev_year_monthly": Float(),
    "avg_return_prev_year_weekly": Float()
    }
CommonModelTransformFunctions.save_df_to_sql(
    df=new_rows, 
    engine=engine, 
    method=Connections.mssql_bulk_insert, 
    schema="analizy.summary", 
    table="return_time_model_results",
    if_exists=if_exists,
    dtype=sql_dtype_mapping
    )

#%%
CommonModelTransformFunctions.bulk_update_with_staging(
    engine=engine,
    method=Connections.mssql_bulk_insert,
    df_updates=rows_to_update,
    table_name="analizy.summary.return_time_model_results",
    columns_to_update=[
        "main_date",
        "household_id",
        "target_days",
        "pred_label",
        "pred_date",
        "pred_label_at_first",
        "pred_date_at_first",
        "reportAt_diff", 
        "row", 
        "nth_purch_potential", 
        "city_lud", 
        "client_age",
        "pax", 
        "tripDuration", 
        "hotel_category_avg_woy",
        "reportAt_diff_last_end", 
        "TTV_tr_avg_woy", 
        "reportAt_diff_purch",
        "TTV_tr_std_woy", 
        "status_id", 
        "dayToStart", 
        "createdAt_diff", 
        "price",
        "country_name", 
        "TO_name", 
        "salesGroup_id", 
        "Destination_id",
        "airlines_id", 
        "clients_buying_7d", 
        "pct_anulowanych", 
        "SYM",
        "startAt_mth_cos", 
        "startAt_woy", 
        "participant_occurrences",
        "user_description", 
        "nearest_sales_group_id", 
        "day_number",
        "price_per_pax", 
        "avg_return_prev_year_monthly",
        "avg_return_prev_year_weekly"
    ]
)
#%%
CommonModelTransformFunctions.bulk_update_with_staging(
    engine=engine,
    method=Connections.mssql_bulk_insert,
    df_updates=rest_of_18m_rows,
    table_name="analizy.summary.return_time_model_results",
    columns_to_update=[
        "main_date",
        "household_id",
        "target_days",
        "pred_label",
        "pred_date", 
        "reportAt_diff", 
        "row", 
        "nth_purch_potential", 
        "city_lud", 
        "client_age",
        "pax", 
        "tripDuration", 
        "hotel_category_avg_woy",
        "reportAt_diff_last_end", 
        "TTV_tr_avg_woy", 
        "reportAt_diff_purch",
        "TTV_tr_std_woy", 
        "status_id", 
        "dayToStart", 
        "createdAt_diff", 
        "price",
        "country_name", 
        "TO_name", 
        "salesGroup_id", 
        "Destination_id",
        "airlines_id", 
        "clients_buying_7d", 
        "pct_anulowanych", 
        "SYM",
        "startAt_mth_cos", 
        "startAt_woy", 
        "participant_occurrences",
        "user_description", 
        "nearest_sales_group_id", 
        "day_number",
        "price_per_pax", 
        "avg_return_prev_year_monthly",
        "avg_return_prev_year_weekly"
    ]
)

#%% Measures: PSI 
print("GET DATA FOR MEASURES")
results = DataGetter.get_data(
    engine=engine,
    sql=sql_query.time_results_for_measures)
results_df = results[df.columns]
results_df = CommonModelTransformFunctions.align_column_dtypes(results_df, df)
results_df = pd.concat([results['main_date'], results_df], axis=1)
pipeline = model
ohe = pipeline.named_steps["onehot_encoding"]
onehot_cols = list(ohe.transformer.get_feature_names_out())

#%%
psi = psi_class()
with open(BASELINE, "rb") as f:
    psi.baselines = pickle.load(f)
cols_to_check = list(psi.baselines.keys())
current_combined_df = CommonModelTransformFunctions.prepare_combined_df(
    X=results_df,
    pipeline=pipeline,
    onehot_cols=['status_id'],
    onehot_trans_cols=onehot_cols,
    pycaret_model=model
    )
current_combined_df['main_date']
current_combined_df = (
    current_combined_df[['main_date'] + list(cols_to_check)].copy()
    )
current_combined_df["main_date"] = pd.to_datetime(
    current_combined_df["main_date"], errors="coerce"
    )
current_combined_df["month"] = (
    current_combined_df["main_date"].dt.to_period("M").astype(str)
    )

#%%
if False:
    summary_df, results = psi.psi_against_all_baselines(current_combined_df)
    summary_df = summary_df.sort_values("psi_total", ascending=False).round(4)
else:
    psi_windows_df, psi_tables = psi_class.calculate_psi_over_windows(
        current_combined_df=current_combined_df,
        psi=psi,
        baseline_source="existing",
        bucket_type="quantiles", # lub "doane"/"fd"/10
        buckets=20,
        group_col="month",
        window_size=3,
        as_percent=False,
        return_tables=True,
        verbose=True
    )

psi_long = (
    psi_windows_df
    .rename(columns={
        "column": "variable",
        "psi_total": "value"
    })
    .assign(
        segment="ALL",
        model_name="return_time_model",
        measure_name="PSI"
    )
    .assign(
        window_start=lambda df: pd.to_datetime(df["window_start"]),
        window_end=lambda df: pd.to_datetime(df["window_end"])
    )
    .sort_values(
        ["window_end", "window_start", "segment", "measure_name", "variable"]
    )
    .reset_index(drop=True)
    [
        ["window_start", "window_end", "segment", "model_name", 
        "measure_name", "variable", "value", "n_rows_window", 
        "n_unique_baseline", "n_bins", "binning", "type"]
    ]
)

#%%
measures_long = psi_long
sql_dtype_mapping = {
    "window_start": Date(),
    "window_end": Date(),
    "segment": NVARCHAR(50),
    "model_name": NVARCHAR(100),
    "measure_name": NVARCHAR(50),
    "variable": NVARCHAR(100),
    "value": Float(),
    "n_rows_window": Integer(),
    "n_unique_baseline": Integer(),
    "n_bins": Integer(),
    "binning": Integer(),
    "type": NVARCHAR(20)
    }
DataGetter.execute_sql(engine, sql_query.delete_from_time_measures_sql)
CommonModelTransformFunctions.save_df_to_sql(
    df=measures_long,
    engine=engine,
    method=Connections.mssql_bulk_insert,
    schema="analizy.time",
    table="return_time_model_measures",
    if_exists=if_exists,
    dtype=sql_dtype_mapping
)

# %%