# Author: Arkadiusz Pajda <arkadiusz.pajda.97@onet.pl>
# License: BSD 3 clause

import numpy as np
import pandas as pd
import re
import matplotlib.pyplot as plt
from functools import partial
from typing import Optional, List
from lightgbm import LGBMClassifier
from sklearn.feature_selection import RFECV, RFE
from sklearn.metrics import roc_auc_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    TargetEncoder, OneHotEncoder, Normalizer)
from sklearn.model_selection import StratifiedKFold
from data_classes.imputer import Imputer
from data_classes.scaler import OutlierScaler
from data_classes.stabilizer import PowerStabilizer
from data_classes.resampler import ClassResampler
from data_classes.to_dataframe import to_dataframe
from sklearn.preprocessing import FunctionTransformer
from pycaret.classification import predict_model, pull
from datagetter.data_getter import DataGetter
from pycaret.classification import (compare_models, models, setup,
                                    calibrate_model, plot_model)



class PipelineUtilities:
    def __init__(self):
        self.pipe = None

    def build_pipeline(
            self,
            imp_custom_mapping,
            list_num_negative_cols,
            list_num_cols,
            list_cat_cols,
            target_enc_cols,
            onehot_enc_cols,
            target_col,
            pipe_params=None, 
            random_state=None,
            verbose=True, 
            target_type='auto'
            ):
        """
        Buduje i zwraca kompletny pipeline przetwarzania danych.

        Parametry:
            imp_custom_mapping (dict, optional): Słownik typów kolumn.
            list_num_negative_cols (list): Lista kolumn zawierających 
            wartości ujemne (do PowerStabilizer).
            target_enc_cols (list): Lista kolumn do target encoding.
            onehot_enc_cols (list): Lista kolumn do onehot encoding.
            target_col: Kolumna zmiennej celu.
            pipe_params (dict, opcjonalnie): 
            Słownik z ustawieniami pipeline'u. 

        Zwraca:
            Pipeline: Skonstruowany pipeline.
        """
        if verbose:
            print("Zainicjowano Pipeline.")
        
        if pipe_params is None:
            pipe_params = {
                "use_imputer": True,
                "use_num_scaler": True, 
                "sample_size_scaler": 10000, 
                "use_num_stabilizer": True,
                "use_num_standardizer": False,
                "use_cat_target_enc": False,
                "use_cat_onehot_enc": False, 
                "use_low_var_cleaner": True,
                "use_resampler": True,
                "k_neighbors_smote": 5, 
                "save_plots": True
                }

        #   Imputer:
        if pipe_params["use_imputer"]:
            imputer = Imputer(
                list_num_cols=list_num_cols,
                list_cat_cols=list_cat_cols,
                imp_custom_mapping=imp_custom_mapping,
                n_iter=1,
                n_iter_pmm=3,
                seed=random_state,
                max_rows=1000,
                top_n_predictors=2,
                verbose=verbose,
                save_plots=pipe_params["save_plots"],
                save_path="reports/imputer.html"
                )
            
        #   Resampler:
        #   SMOTE resampling expects use of imblearn's pipeline
        if pipe_params["use_resampler"]:
            resampler = ClassResampler(
                sampling_strategy='minority', 
                target_col=target_col, 
                k_neighbors=pipe_params["k_neighbors_smote"],
                random_state=random_state,
                cat_cols=None
                )
            
        #   Scaler:
        if pipe_params["use_num_scaler"]:
            scaler = OutlierScaler(
                distr_list=None,
                lower_scale_percentiles=[0.05],
                lower_scale_factors=[0.4],
                lower_clip_percentiles=[0.01],
                upper_scale_percentiles=[0.95],
                upper_scale_factors=[0.4],
                upper_clip_percentiles=[0.99],
                method="both",
                save_plots=pipe_params["save_plots"],
                save_path="reports/outlier_scaler.html",
                sample_size=pipe_params["sample_size_scaler"],
                random_state=random_state,
                verbose=verbose
                )
            
        #   Stabilizer:
        if pipe_params["use_num_stabilizer"]:
            stabilizer = PowerStabilizer(
                negative_cols=list_num_negative_cols,
                distribution_names=None,
                save_plots=pipe_params["save_plots"],
                save_path="reports/power_stabilizer.html",
                verbose=verbose
                )

        #   Standardizer:
        if pipe_params["use_num_standardizer"]:
            standardizer = Normalizer()

        # CatColumnTransformer:
        cat = []
        #   OneHot:
        if (pipe_params["use_cat_onehot_enc"]):
            onehot_enc = OneHotEncoder(handle_unknown='ignore')
            cat.append(('onehot_encoder', onehot_enc, onehot_enc_cols))
        #   Target:
        if (pipe_params["use_cat_target_enc"]):
            target_enc = TargetEncoder(target_type=target_type, smooth='auto', 
                                        shuffle=True, 
                                        random_state=random_state)
            cat.append(('target_encoder', target_enc, target_enc_cols))
            
        # Pipeline steps:
        steps = []
        if pipe_params["use_imputer"]:
            steps.append(('imputer', imputer))
        if pipe_params["use_num_scaler"]:
            steps.append(('outlier_scaler', scaler))
        if pipe_params["use_num_stabilizer"]:
            steps.append(('stabilizer', stabilizer))
        if pipe_params["use_num_standardizer"]:
            steps.append(('standardizer', standardizer))
        if (
            pipe_params["use_cat_target_enc"] or 
            pipe_params["use_cat_onehot_enc"]
            ):
            col_tran = ( 
                ColumnTransformer(
                      transformers=cat
                    , remainder='passthrough')
                )
            steps.append(('col_transformer', col_tran))

            df_converter = FunctionTransformer(
                partial(to_dataframe, transformer=col_tran), validate=False
            )
            steps.append(('to_dataframe', df_converter))

            cat_fin_imputer = FunctionTransformer(Imputer.fill_missing_values
                                                  , validate=False)
            steps.append(('cat_fin_imputer', cat_fin_imputer))

        if pipe_params["use_low_var_cleaner"]:
            low_var_cleaner = (
                FunctionTransformer(PipelineUtilities.low_var_cols
                                    , validate=False)
                )
            steps.append(('low_var_cleaner', low_var_cleaner))
        if pipe_params["use_resampler"]:
            steps.append(('resampler', resampler))
        self.pipe = Pipeline(steps=steps)
        
        return self.pipe
    
    @staticmethod
    def prepare_before_pycaret(
        ds, 
        pipeline, 
        pipe, 
        list_cat_cols, 
        execute=False
        ):
        """
        Przygotowuje dane przed uruchomieniem PyCaret, 
        jeśli ustawienie `b4_pycaret` jest aktywne.
        
        Wykonywane kroki:
        - dopasowanie i transformacja danych z pipeline
        - imputacja braków
        - usunięcie cech o niskiej wariancji
        - aktualizacja listy zmiennych kategorycznych

        Parametry:
        - ds: obiekt danych z trans_X i metodami transformacyjnymi
        - config: obiekt konfiguracyjny z `pipe["b4_pycaret"]`
        - pipeline: obiekt z metodą `pipe_fit_transform_folds`
        - pipe: definicja pipeline
        - list_cat_cols: lista kolumn kategorycznych (mutable)
        - execute: aktywacja funkcji

        Zwraca:
        - ds: zaktualizowany obiekt danych
        - list_cat_cols: zaktualizowana lista kolumn kategorycznych
        """
        if not execute:
            return ds, list_cat_cols
            
        pipeline.pipe_fit_transform_folds(ds, pipe)
        ds.trans_X = Imputer.fill_missing_values(ds.trans_X)
        ds.trans_X, low_var_cols = DataGetter.low_var_cols(ds.trans_X)
        list_cat_cols = [col for col in list_cat_cols 
                            if col not in low_var_cols]
        
        return ds, list_cat_cols

    def _update_report_paths(self, pipe, current_fold, total_folds):
        """
        Aktualizuje ścieżki zapisu raportów dla imputer'a, 
        outlier_scaler'a oraz stabilizer'a.
        
        Parametry:
        pipe - pipeline zawierający kroki 'imputer' 
        oraz 'col_transformer' z 'num_transformer'
        current_fold - numer bieżącego folda (np. 1, 2, ...)
        total_folds - łączna liczba foldów
        """

        if 'imputer' in pipe.named_steps:
            imputer = pipe.named_steps['imputer']
            imputer._base_save_path = ("reports/imputer_" 
                                        f"Fold_{current_fold}_of_" 
                                        f"{total_folds}_date.html")
            imputer._timestamped_save_path = None

        if 'outlier_scaler' in pipe.named_steps:
            outlier_scaler = pipe.named_steps['outlier_scaler']
            outlier_scaler._base_save_path = ("reports/outlier_scaler_" 
                                                f"Fold_{current_fold}_of_" 
                                                f"{total_folds}_date.html")
            outlier_scaler._timestamped_save_path = None

        if 'stabilizer' in pipe.named_steps:
            stabilizer = pipe.named_steps['stabilizer']
            stabilizer._base_save_path = ("reports/power_stabilizer_" 
                                            f"Fold_{current_fold}_of_" 
                                            f"{total_folds}_date.html")
            stabilizer._timestamped_save_path = None

    def pipe_fit_transform_folds(self, ds, pipe=None):
        """
        Przetwarza dane z podziałem na foldy, 
        stosując pipeline do każdego folda.
        Wynik scalany jest w ds.trans_X, 
        a fold_map uaktualniany (jeśli występuje).
        
        Parametry:
        ds - obiekt zawierający:
        ds.fold_map - seria z informacjami o foldach,
        ds.X - dane wejściowe,
        ds.y - dane wyjściowe.
        pipe - obiekt pipeline, który ma metodę fit_transform 
        oraz (opcjonalnie) krok 'col_transformer' 
        z metodą get_feature_names_out().
        """
        if pipe is None:
            if self.pipe is None:
                raise ValueError("Pipeline has not been built." 
                                 " Call build_pipeline() first.")
            pipe_to_use = self.pipe
        else:
            pipe_to_use = pipe

        print("DOPASOWANIE PIPELINE'U NA ZBIORZE DANYCH\n" + "=" * 60)
        y_folds = []
        trans_folds_list = []
        new_fold_maps = []
        unique_folds = ds.fold_map.unique()
        total_folds = len(unique_folds)
        cum_rows = 0

        for fold_num in unique_folds:
            current_fold = list(unique_folds).index(fold_num) + 1
            print(f"Fold: ({current_fold}/{total_folds})\n")

            self._update_report_paths(pipe_to_use, current_fold, total_folds)

            idx = ds.fold_map[ds.fold_map == fold_num].index
            X_fold = ds.X.loc[idx]
            y_fold = ds.y.loc[idx]
            
            result = pipe_to_use.fit_transform(X=X_fold, y=y_fold)
            try:
                X_cols = (pipe_to_use.named_steps["col_transformer"]
                          .get_feature_names_out())
                X_cols = [re.sub(r"^.*__", "", col) for col in X_cols]
            except (KeyError, AttributeError):
                X_cols = X_fold.columns.tolist()
            if isinstance(result, tuple): # 'resampler' zwraca krotkę
                X_res, y_res = result
                new_idx = pd.RangeIndex(cum_rows, cum_rows + X_res.shape[0], 1)
                cum_rows += X_res.shape[0]
                try: # pobiera nazwy kolumn, których użył resampler
                    resampler = pipe_to_use.named_steps['resampler']
                    cols = resampler.resampled_feature_names_
                except (KeyError, AttributeError):
                    cols = X_cols # fallback

                arr = np.asarray(X_res)
                trans_fold_df = pd.DataFrame(arr, new_idx, cols)
                fold_map_updated = pd.Series([fold_num] * X_res.shape[0], new_idx)
                y_resampled = pd.DataFrame(y_res.values, new_idx, y_res.columns)
                y_folds.append(y_resampled)
            else:
                if isinstance(result, pd.DataFrame):
                    trans_fold_df = result.copy()
                    trans_fold_df.index = idx
                else:
                    _arr = np.asarray(result)
                    trans_fold_df = pd.DataFrame(_arr, idx, X_cols)

                fold_map_updated = pd.Series([fold_num] * len(idx), index=idx)

            trans_folds_list.append(trans_fold_df)
            new_fold_maps.append(fold_map_updated)
        
        ds.trans_X = pd.concat(trans_folds_list, axis=0)
        if y_folds:
            ds.trans_y = pd.concat(y_folds, axis=0)
        if new_fold_maps:
            ds.fold_map = pd.concat(new_fold_maps, axis=0)

    def pipe_fit_transform(self, ds, pipe=None):
        """
        Przetwarza dane, stosując pipeline.
        Wynik scalany jest w ds.trans_X_all.
        
        Parametry:
        ds - obiekt zawierający:
        ds.X - dane wejściowe,
        pipe - obiekt pipeline, który ma metodę fit_transform 
        oraz (opcjonalnie) krok 'col_transformer' 
        z metodą get_feature_names_out().
        """
        if pipe is None:
            if self.pipe is None:
                raise ValueError("Pipeline has not been built." 
                                 " Call build_pipeline() first.")
            pipe_to_use = self.pipe
        else:
            pipe_to_use = pipe
        
        print("DOPASOWANIE PIPELINE'U NA ZBIORZE DANYCH\n" + "=" * 60)

        self._update_report_paths(pipe_to_use, "all", "folds")

        idx = ds.X.index
        
        result = pipe_to_use.fit_transform(X=ds.X, y=ds.y.values.ravel())
        
        try: # Próba pobrania nazw kolumn z kroku 'col_transformer'
            X_cols = (pipe_to_use.named_steps["col_transformer"]
                      .get_feature_names_out())
            X_cols = [re.sub(r"^remainder__", "", col) for col in X_cols]
        except (KeyError, NameError, AttributeError):
            X_cols = ds.X.columns.tolist()
        
        if isinstance(result, tuple): # 'resampler' zwraca krotkę
            X_res, y_res = result
            new_idx = pd.RangeIndex(0, X_res.shape[0], 1)
            ds.trans_y_all = pd.DataFrame(y_res.values, new_idx, y_res.columns)
            ds.trans_X_all = pd.DataFrame(X_res, columns=X_cols, index=new_idx)
        else:
            ds.trans_X_all = pd.DataFrame(result, columns=X_cols, index=idx)

        return ds.trans_X_all, ds.trans_y_all
    
    @staticmethod
    def evaluate_model_by_group(
        pred_df=None,
        target_col=None,
        df=None,
        groupby_col=None,
        metric="MAE",
        group_by_month=False,
        verbose=False,
        plot=False,
        chart_title=None,
        start_group=0,
        end_group=None,
        pred_col="prediction_label",
        score_col="prediction_score"
        ):

        from sklearn.metrics import mean_absolute_error, roc_auc_score, recall_score

        results = []

        # Wyciągnięcie interesujących kolumn
        cols = [col for col in [pred_col, target_col, score_col] if col in pred_df.columns]
        data = pred_df[cols].join(df[groupby_col], how='left')

        # Grupowanie
        if group_by_month:
            group_keys = pd.to_datetime(data[groupby_col], errors='coerce').dt.strftime('%Y-%m')
        else:
            group_keys = data[groupby_col]

        unique_sorted_keys = sorted(group_keys.dropna().unique())
        selected_keys = unique_sorted_keys[start_group:end_group]

        for group_val in selected_keys:
            group = data[group_keys == group_val]
            y_true = group[target_col]
            y_pred = group[pred_col]
            y_score = group[score_col] if score_col in group.columns else None

            # METRYKA
            if metric.lower() == "mae":
                metric_value = mean_absolute_error(y_true, y_pred)
            elif metric.upper() == "AUC":
                if y_score is not None:
                    metric_value = roc_auc_score(y_true, y_score)
                else:
                    metric_value = float('nan')
            elif metric.lower() == "recall":
                metric_value = recall_score(y_true, y_pred)
            else:
                raise ValueError(f"Nieznana metryka: {metric}. Obsługiwane: MAE, AUC, Recall")

            if verbose:
                print(f"{group_val}: {metric} = {metric_value:.4f}, n = {len(group)}")

            results.append({
                groupby_col: group_val,
                metric: metric_value,
                "count": len(group)
            })

        df_results = pd.DataFrame(results)

        # Sortowanie i wykres
        if group_by_month:
            try:
                df_results['date'] = pd.to_datetime(df_results[groupby_col], format='%Y-%m')
                df_results.sort_values(by='date', inplace=True)
                x_values = df_results['date']
            except Exception as e:
                print("Błąd konwersji na datę:", e)
                df_results.sort_values(by=groupby_col, inplace=True)
                x_values = df_results[groupby_col]
        else:
            df_results.sort_values(by=groupby_col, inplace=True)
            x_values = df_results[groupby_col]

        if plot:
            if chart_title is None:
                chart_title = f"{metric} według grup"

            fig, ax = plt.subplots(figsize=(10, 6))

            ax.plot(x_values, df_results[metric], marker='o', color='tab:blue', label=metric)
            ax.set_xlabel(groupby_col.capitalize())
            ax.set_ylabel(metric, color='tab:blue')
            ax.tick_params(axis='y', labelcolor='tab:blue')
            if metric.lower() != "mae":
                ax.set_ylim(0, 1)
            ax.set_title(chart_title)
            ax.grid(True)

            ax2 = ax.twinx()
            ax2.bar(x_values, df_results["count"], alpha=0.3, color='tab:gray', width=0.6, label='Liczebność')
            ax2.set_ylabel('Liczebność', color='tab:gray')
            ax2.tick_params(axis='y', labelcolor='tab:gray')

            for x, n in zip(x_values, df_results["count"]):
                ax2.text(x, n + max(df_results["count"]) * 0.02, f"{n}", ha='center', fontsize=9, color='tab:gray')

            fig.autofmt_xdate()
            fig.tight_layout()
            plt.show()

        return df_results

    @staticmethod
    def evaluate_model_by_group_old(
        pred_df=None,
        target_col=None,
        df=None,
        groupby_col=None,
        metric="AUC",
        group_by_month=False,
        verbose=False,
        plot=False,
        chart_title=None,
        start_group=0,
        end_group=None
    ):
        if groupby_col not in df.columns:
            print(f"⚠️ Kolumna '{groupby_col}' nie istnieje w zbiorze.")

        results = []

        data = pred_df[['prediction_label', 'prediction_score'] + 
                    [target_col]].join(df[groupby_col], how='left')

        if group_by_month:
            group_keys = pd.to_datetime(data[groupby_col], errors='coerce').dt.strftime('%Y-%m')
        else:
            group_keys = data[groupby_col]

        unique_sorted_keys = sorted(group_keys.dropna().unique())
        selected_keys = unique_sorted_keys[start_group:end_group]

        for group_val in selected_keys:
            group = data[group_keys == group_val]
            y_true = group[target_col]
            y_pred = group['prediction_label']
            y_score = group['prediction_score']

            if metric == "AUC":
                unique_classes = np.unique(y_true)
                if len(unique_classes) < 2:
                    if verbose:
                        print(f"⚠️ Pominięto grupę '{group_val}': tylko jedna klasa w y_true.")
                    continue
                metric_value = roc_auc_score(y_true, y_score)
            elif metric.lower() == "recall":
                metric_value = recall_score(y_true, y_pred)
            else:
                raise ValueError(f"Nieznana metryka: {metric}. " 
                                 "Obsługiwane: AUC, Recall")

            if verbose:
                print(f"{group_val}: {metric} = {metric_value:.4f}, "
                      "n = {len(group)}")

            results.append({
                groupby_col: group_val,
                metric: metric_value,
                "count": len(group)
            })

        df_results = pd.DataFrame(results)

        # Sortowanie i przygotowanie do wykresu
        if group_by_month:
            try:
                df_results['date'] = pd.to_datetime(df_results[groupby_col], 
                                                    format='%Y-%m')
                df_results.sort_values(by='date', inplace=True)
                x_values = df_results['date']
            except Exception as e:
                print("Błąd konwersji na datę:", e)
                df_results.sort_values(by=groupby_col, inplace=True)
                x_values = df_results[groupby_col]
        else:
            df_results.sort_values(by=groupby_col, inplace=True)
            x_values = df_results[groupby_col]

        # Wykres
        if plot:
            if chart_title is None:
                chart_title = f"{metric} według grup"

            fig, ax = plt.subplots(figsize=(10, 6))

            ax.plot(x_values, df_results[metric], marker='o', color='tab:blue', label=metric)
            ax.set_xlabel(groupby_col.capitalize())
            ax.set_ylabel(metric, color='tab:blue')
            ax.tick_params(axis='y', labelcolor='tab:blue')
            ax.set_ylim(0, 1)
            ax.set_title(chart_title)
            ax.grid(True)

            ax2 = ax.twinx()
            ax2.bar(x_values, df_results["count"], alpha=0.3, color='tab:gray', width=0.6, label='Liczebność')
            ax2.set_ylabel('Liczebność', color='tab:gray')
            ax2.tick_params(axis='y', labelcolor='tab:gray')

            for x, n in zip(x_values, df_results["count"]):
                ax2.text(x, n + max(df_results["count"]) * 0.02, f"{n}", ha='center', fontsize=9, color='tab:gray')

            fig.autofmt_xdate()
            fig.tight_layout()
            plt.show()

        return df_results

    @staticmethod
    def low_var_cols(
        df, 
        num_threshold=0.0, 
        cat_threshold=1, 
        remove=True, 
        verbose=False
        ) -> Optional[List[str]]:
        """
        Znajduje kolumny o niskiej zmienności w DataFrame 
        dla danych numerycznych i kategorycznych.
        
        Dla kolumn numerycznych:
        - Kolumna jest uznawana za niskozmienną, 
        jeśli jej wariancja jest <= num_threshold.
        Dla kolumn kategorycznych:
        - Kolumna jest uznawana za niskozmienną, 
        jeśli liczba unikalnych wartości jest <= cat_threshold.
        
        Parametry:
        df - Pandas DataFrame.
        num_threshold - Próg wariancji dla kolumn 
        numerycznych (domyślnie 0.0).
        cat_threshold - Próg liczby unikalnych wartości 
        dla kolumn kategorycznych (domyślnie 1).
        remove - Jeśli True, usuwa kolumny o niskiej 
        zmienności i zwraca zmodyfikowany DataFrame. 
        Jeśli False, zwraca listę nazw kolumn o niskiej zmienności.
        verbose - Jeśli True, wypisuje informację o kolumnach.
        
        Zwraca:
        Jeśli remove==True, zwraca DataFrame 
        bez kolumn o niskiej zmienności.
        Jeśli remove==False, zwraca listę 
        nazw kolumn, które są niskozmienne.
        """
        numeric_df = df.select_dtypes(include=['number'])
        num_variances = numeric_df.var()
        low_var_num_cols = (num_variances[num_variances <= num_threshold]
                            .index.tolist())

        cat_df = df.select_dtypes(include=['object', 'category'])
        low_var_cat_cols = (cat_df.nunique()[cat_df.nunique() <= cat_threshold]
                            .index.tolist())

        low_var_cols = low_var_num_cols + low_var_cat_cols

        if verbose:
            if low_var_cols:
                if remove:
                    print("Usunięto kolumny o niskiej zmienności:"
                          , ", ".join(low_var_cols))
                else:
                    print("Znaleziono kolumny o niskiej zmienności:"
                          , ", ".join(low_var_cols))
            else:
                print("Brak kolumn o niskiej zmienności.")

        if remove:
            return df.drop(columns=low_var_cols)
        else:
            return low_var_cols
    
    @staticmethod
    def get_top3_model_aliases(include_models=None, n=3, execute=True):
        """
        Porównuje modele i zwraca aliasy nazw 3 najlepszych 
        modeli wg metryk PyCaret.

        Parametry:
        - include_models: lista nazw modeli do porównania 
        (domyślnie popularne klasyfikatory)
        - n: liczba modeli do wybrania (domyślnie 3)
        - execute: bool – czy wykonać porównanie 
        (False wyłącza działanie)

        Zwraca:
        - best_models_names: lista aliasów najlepszych modeli 
        (lub None, jeśli execute=False)
        """
        if not execute:
            return None

        include_models = (include_models or 
                          ['lr', 'et', 'rf', 'lightgbm', 'ridge', 'xgboost'])

        _ = compare_models(include=include_models, n_select=n)
        results = pull()
        models_map = models()
        name_to_alias = dict(zip(models_map['Name'], models_map.index))
        best_models_names = [name_to_alias[name] for name in results['Model']]
        del results, models_map, name_to_alias

        return best_models_names
    
    @staticmethod
    def get_top3_model_aliases_m_reg(
        include_models=None, 
        n=3, 
        execute=True, 
        sort='R2'
        ):
        """
        Porównuje modele i zwraca aliasy nazw 3 najlepszych 
        modeli wg metryk PyCaret.

        Parametry:
        - include_models: lista nazw modeli do porównania 
        (domyślnie popularne klasyfikatory)
        - n: liczba modeli do wybrania (domyślnie 3)
        - execute: bool – czy wykonać porównanie 
        (False wyłącza działanie)
        - sort: sortowanie modeli wg miary 

        Zwraca:
        - best_models_names: lista aliasów najlepszych modeli 
        (lub None, jeśli execute=False)
        """
        from pycaret.regression import (compare_models, pull, models)
        if not execute:
            return None

        include_models = (include_models or 
                            ['lr', 'et', 'rf', 'lightgbm', 'ridge', 'xgboost'])

        _ = compare_models(include=include_models, n_select=n, sort=sort)
        results = pull()
        models_map = models()
        name_to_alias = dict(zip(models_map['Name'], models_map.index))
        best_models_names = [name_to_alias[name] for name in results['Model']]
        del results, models_map, name_to_alias

        return best_models_names
    
    @staticmethod 
    def select_features_rfe_with_lgbm(
        train_df, 
        test_df, 
        ds, 
        config, 
        n_features_to_select=33, 
        execute=True,
        n_unique=32,
        use_cv_selection=True
        ):
        """
        Przeprowadza selekcję cech z użyciem RFE i LightGBM, 
        przygotowując dane do dalszego modelowania.
        
        Parametry:
        - train_df: DataFrame treningowy
        - test_df: DataFrame testowy
        - ds: obiekt zawierający nazwę kolumny celu (ds.target_col)
        - config: obiekt konfiguracyjny (wymaga config.seed)
        - n_features_to_select: liczba cech do wybrania 
        (domyślnie 33)
        - execute: aktywacja funkcji

        Zwraca:
        - pycaret_df_sel: DataFrame treningowy po selekcji cech
        - pycaret_df_test_sel: DataFrame testowy po selekcji cech
        """
        if not execute:
            return None, None

        for col in train_df.select_dtypes(include='object').columns:
            nunique = train_df[col].nunique()

            if nunique <= n_unique:
                train_df[col] = train_df[col].astype("category")
                if col in test_df.columns:
                    test_df[col] = test_df[col].astype("category")
            else:
                print(f"Target encoding for {col} ({nunique} unikalnych)")

                # 🔧 Upewnij się, że dane są tekstowe i bez NA
                train_df[col] = train_df[col].astype(str).fillna("missing")
                if col in test_df.columns:
                    test_df[col] = test_df[col].astype(str).fillna("missing")

                # Sklearnowy encoder
                encoder = TargetEncoder(target_type="binary", smooth='auto', 
                                        shuffle=True, 
                                        random_state=config.seed)
                X_train_col = train_df[[col]]
                y_train = train_df[ds.target_col]

                train_df[col] = (encoder.fit(X_train_col, y_train)
                                 .transform(X_train_col))

                if col in test_df.columns:
                    X_test_col = test_df[[col]]
                    test_df[col] = encoder.transform(X_test_col)

        # Dane wejściowe do selekcji cech
        X_rfe = train_df.drop(columns=[ds.target_col])
        y_rfe = train_df[ds.target_col].astype(int)

        # Model bazowy
        custom_lgbm_model = LGBMClassifier(
            random_state=config.seed,
            force_col_wise=True,
            is_unbalance=True,
            n_estimators=50, # ograniczenie liczby drzew
            max_depth=6,     # płytkie drzewa = mniejszy overfit
            min_child_samples=300, # minimalny rozmiar liścia
            learning_rate=0.1,
            subsample=0.8, # losowanie przykładów (redukcja var)
            colsample_bytree=0.8 # losowanie zmiennych (redukcja corr)
        )
        custom_lgbm_model.fit(X=X_rfe, y=y_rfe)

        # Recursive Feature Elimination
        cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, 
                                      random_state=config.seed)
        
        if use_cv_selection:
            rfe_selector = RFECV(
                estimator=custom_lgbm_model,
                step=1,
                min_features_to_select=1,
                cv=cv_strategy,
                scoring='roc_auc',
                n_jobs=-1,
                verbose=0
            )
        else: 
            rfe_selector = RFE(
                estimator=custom_lgbm_model,
                step=1,
                n_features_to_select=n_features_to_select,
                verbose=0)
        rfe_selector.fit(X_rfe, y_rfe)

        # Wybrane cechy
        sel_features = X_rfe.columns[rfe_selector.support_]
        print(f"Wybrane cechy: {list(sel_features)}")

        # Wspólne cechy między train i test
        common_features = [col for col in sel_features 
                        if col in test_df.columns]

        # Zbiory danych po selekcji
        pycaret_df_sel = train_df[[ds.target_col] + list(common_features)]
        pycaret_df_test_sel = test_df[[ds.target_col] + list(common_features)]

        return pycaret_df_sel, pycaret_df_test_sel, list(sel_features)
    
    @staticmethod
    def try_all_n_features(
            n_features_list, 
            train_df, 
            test_df, 
            ds, 
            config, 
            df, 
            list_cat_cols, 
            sgkf, 
            skf, 
            pipeline, 
            PipelineUtilities, 
            target_enc,
            n_unique,
            use_cv_selection
            ):
        metric_list = []
        model_list = []
        selected_features_all = []

        for n in n_features_list: 
            train_df_rfe = None
            test_df_rfe = None
            train = None
            test = None
            date_cols = None
            exp = None
            fold_strategy = None
            fold_groups = None
            cat_features = None
            et_base = None
            print(f"Features in use: {n}")
            
            if config.f_selection["feature_selection"]:
                train_df_rfe, test_df_rfe, selected_features = (
                    pipeline.select_features_rfe_with_lgbm(
                    train_df, test_df, ds, config,
                    execute=True,
                    n_features_to_select=n,
                    n_unique=n_unique,
                    use_cv_selection=use_cv_selection
                )
            )
            else:
                train_df_rfe, test_df_rfe, selected_features = None, None, []

            # Final training and testing sets
            train = train_df_rfe if train_df_rfe is not None else train_df
            test = test_df_rfe if test_df_rfe is not None else test_df

            # Add date columns if present
            date_cols = [col for col in (ds.date_cols or []) 
                         if col in ds.df.columns]
            if date_cols:
                train = train.join(df[date_cols], how='left')
                test = test.join(df[date_cols], how='left')

            #   restore cols
            if config.restore:
                cols_to_add = [col for col in config.restore 
                               if col not in train.columns]
                train = train.join(df[cols_to_add], how='left')
                test = test.join(df[cols_to_add], how='left')
            
            #   rest of variables
            fold_strategy = sgkf if config.pipe["b4pycaret"] else skf
            fold_groups = ds.fold_map if config.pipe["b4pycaret"] else None
            cat_features = [col for col in list_cat_cols 
                            if col in train.columns.tolist()]

            # Setup PyCaret experiment
            train[ds.target_col] = train[ds.target_col].astype(int)
            test[ds.target_col] = test[ds.target_col].astype(int)
            exp = setup(
                data=train,
                test_data=test,
                ignore_features=['main_date'],
                target=ds.target_col,
                preprocess=True,
                imputation_type='simple',
                fold_strategy=fold_strategy,
                fold_groups=fold_groups,
                fold=ds.fold_map.nunique(),
                categorical_features=cat_features,
                max_encoding_ohe=config.pipe["cat_cardinality"],
                encoding_method=target_enc,
                fix_imbalance=config.pipe["fix_imbalance"],
                low_variance_threshold=0,
                pca=config.pipe["PCA"],
                pca_method=config.pipe["PCA_method"],
                pca_components=config.pipe["PCA_components"],
                memory=config.cache_dir,
                session_id=config.seed,
                experiment_name="Return Model",
                verbose=config.verbose
            )

            # Train model
            et_base = exp.create_model('et',
                                        min_samples_leaf=300, 
                                        min_samples_split=300, 
                                        probability_threshold=0.5)
            _ = predict_model(et_base, probability_threshold=0.5)

            # Pobierz metryki PRZED kalibracją
            metric_pre = exp.pull().copy()
            metric_pre['calibrated'] = False
            metric_pre['selected_features'] = ', '.join(selected_features)

            # Calibration
            if False:
                calibrated = calibrate_model(et_base)
                _ = predict_model(calibrated, probability_threshold=0.5)
                metric_post = exp.pull().copy()
                metric_post['calibrated'] = True
                metric_post['selected_features'] = ', '.join(selected_features)
                print("Calibration plot after calibration.")         # viz
                plot_model(calibrated, plot = 'calibration')         # viz
            else:
                metric_post = None
            print("Calibration plot before calibration.")        # viz
            plot_model(et_base, plot = 'calibration')            # viz

            # Evaluate by group (AUC and Recall over time)
            for metric in ["AUC", "Recall"]:
                _ = PipelineUtilities.evaluate_model_by_group(
                    et_base, test,
                    groupby_col="main_date",
                    metric=metric,
                    group_by_month=True,
                    verbose=False,
                    plot=True,
                    chart_title=(f"{metric} wg main_date" 
                                 " (w próbce testowej 10% zbioru)")
                )

            # Save and store metrics
            metrics = pd.concat([metric_pre, metric_post], axis=0).reset_index(drop=True)
            selected_features_str = ",".join(selected_features)
            metrics.loc[0, "selected_features"] = selected_features_str
            metrics.loc[1, "selected_features"] = "" # lub np. np.nan

            # zapisz do pliku
            metrics.to_csv(f"results/metrics_{n}_features.csv", index=False)
            metric_list.append(metrics.copy())
            model_list.append(et_base)
            selected_features_all.append(selected_features)

        return model_list, metric_list, selected_features_all
    
    @staticmethod
    def print_y_train_distribution(exp, label="y_train"):
        """
        Zwraca liczebność klas i % w y_train z eksperymentu PyCaret.
        Liczba kolumn pobierana z X_train.
        """
        y_train = exp.get_config(label)
        x_train = exp.get_config("X_train")
        
        class_counts = y_train.value_counts().sort_index()
        total = class_counts.sum()

        result_df = (
            class_counts.rename_axis(y_train.name)
            .reset_index(name='count')
            .assign(percentage=lambda d: d['count'] / total * 100).round(2)
            .set_index(y_train.name)
        )

        # Dodanie SUMY z pustym procentem
        result_df.loc['SUMA'] = [result_df['count'].sum(), '']

        print("Unique target classes:")
        print(result_df.round({'percentage': 2}))
        print(f"\nLiczba kolumn w zbiorze: {x_train.shape[1]}")

    
# Przykład użycia:
if __name__ == "__main__":
    import numpy as np
    import pandas as pd
    from data_classes.pipeline import PipelineUtilities

    np.random.seed(42)
    
    # Sample DataFrame with target, numeric and categorical columns.
    data = pd.DataFrame({
        'target': np.random.randint(0, 2, size=100),
        'num_col_A': np.random.normal(loc=100, scale=15, size=100),
        'cat_col_B': np.random.choice(['X', 'Y', 'Z'], size=100),
        'num_col_C': np.random.randint(-10, 10, size=100), 
        'cat_col_D': np.random.choice(['A', 'B', 'C', 'D', 'E', 'F'], size=100)
    })

    # Simulating a DataSet-like object.
    class DummyDS:
        pass

    ds = DummyDS()
    ds.X = data.drop('target', axis=1)
    ds.y = data['target']
    ds.target_col = 'target'
    
    # Creating a fold_map.
    ds.fold_map = pd.Series(
        np.random.randint(1, 6, size=ds.X.shape[0]), index=ds.X.index
        )
    
    # Identify numeric columns with negative values.
    list_num_neg_cols = ['num_col_C']
    list_num_cols = (ds.X.select_dtypes(include=['int', 'float'])
                     .columns.tolist())
    list_cat_cols = (ds.X.select_dtypes(include=['object', 'category'])
                     .columns.tolist())
    
    # Use EncoderSelector to choose encoding columns.
    from data_classes.encoder_selector import EncoderSelector
    encoder_selector = EncoderSelector(4, list_cat_cols).fit(ds.X)
    
    # Configuration dictionary.
    config = {
        'imp_custom_mapping': {
            'num_col_A': 'numeric',
            'cat_col_B': 'categorical',
            'num_col_C': 'numeric', 
            'cat_col_D': 'categorical'
        },
        'pipeline': {
            "use_imputer": True,
            "use_num_scaler": False, 
            "sample_size_scaler": 10000, 
            "use_num_stabilizer": False,
            "use_num_standardizer": False,
            "use_cat_target_enc": True,
            "use_cat_onehot_enc": True,
            "use_low_var_cleaner": True,
            "use_resampler": True,
            "k_neighbors_smote": 3, 
            "save_plots": False
            },
        'verbose': True
    }

    # Build the pipeline.
    pipeline_util = PipelineUtilities()
    pipe = pipeline_util.build_pipeline(
        imp_custom_mapping=config['imp_custom_mapping'],
        list_num_negative_cols=list_num_neg_cols,
        target_enc_cols=encoder_selector.target_encoding_cols_,
        onehot_enc_cols=encoder_selector.onehot_encoding_cols_,
        target_col=ds.target_col,
        verbose=config['verbose'],
        pipe_params=config['pipeline']
    )
    
    print("\nConstructed pipeline:")
    print(pipe)
  
    # Apply the pipeline.
    pipeline_util.pipe_fit_transform_folds(ds, pipe)
    
    print("\nTransformed data (first 5 rows):")
    print(ds.trans_X.head())