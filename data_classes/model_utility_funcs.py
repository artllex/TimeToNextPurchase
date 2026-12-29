import pandas as pd
import numpy as np
from sqlalchemy import text
from datetime import datetime, timedelta
from pycaret.regression import (predict_model)

# COMMON FUNCTIONS 

class CommonModelTransformFunctions:
    def __init__(self):
        pass
    
    @staticmethod
    def align_column_dtypes(results_df, df_current_db):
        """
        Konwertuje kolumnę 'order_id' w obu DataFrame na int.
        """
        results_df = results_df.copy()
        df_current_db = df_current_db.copy()

        results_df["order_id"] = results_df["order_id"].astype(int)
        df_current_db["order_id"] = df_current_db["order_id"].astype(int)

        return results_df, df_current_db
    
    @staticmethod
    def bulk_update_with_staging(
        engine,
        method,
        df_updates,
        table_name,
        columns_to_update
    ):
        """
        Wykonuje masowy UPDATE tabeli docelowej
        za pomocą staging table i pojedynczego JOIN.

        Parametry:
        - engine: SQLAlchemy engine
        - method: metoda szybkiego insertu
        - df_updates: DataFrame z danymi do aktualizacji
        - table_name: pełna nazwa tabeli (np. 'analizy.summary.return_time_model_results')
        - columns_to_update: lista nazw kolumn, które mają być zaktualizowane
        """
        if df_updates.empty:
            print("Brak rekordów do aktualizacji.")
            return

        staging_table_name = "return_time_model_staging"
        staging_schema = "analizy.summary"

        # Wgrywa staging table
        df_updates.to_sql(
            name=staging_table_name,
            con=engine,
            schema=staging_schema,
            if_exists="replace",
            index=False,
            method=method
        )
        print(f"Wgrano {len(df_updates)} rekordów do staging table.")

        # Buduje dynamiczne SET
        set_clause = ",\n                ".join(
            [f"t.{col} = s.{col}" for col in columns_to_update]
        )

        # Buduje zapytanie SQL
        update_query = text(f"""
            UPDATE t
            SET
                {set_clause}
            FROM {table_name} t
            INNER JOIN {staging_schema}.{staging_table_name} s
                ON t.order_id = s.order_id;
        """)

        # Wykonanie UPDATE i DROP TABLE
        with engine.begin() as conn:
            conn.execute(update_query)
            conn.execute(text(f"DROP TABLE {staging_schema}.{staging_table_name};"))

        print("Masowa aktualizacja zakończona, staging table usunięta.")


# CLASSIFICATION MODEL 

class ReturnModelTransformFunctions:
    def __init__(self):
        pass
    
    @staticmethod
    def generate_prediction_results(
        model, 
        df, 
        df_other_cols, 
        dataset, 
        threshold=0.5
    ):
        """
        Wykonuje predykcję modelu, buduje DataFrame 
        z wynikami i przypisuje pred_label_at_first
        dla rekordów z ostatniego tygodnia.
        
        Parametry:
        - model: wytrenowany model sklearn.
        - df_features: DataFrame z cechami wejściowymi.
        - df_other_cols: DataFrame z innymi kolumnami (np. datami, ID).
        - dataset: słownik z kluczem 'target_col'.
        - threshold: próg klasyfikacji (domyślnie 0.5).
        
        Zwraca:
        - DataFrame `results` z predykcjami i oznaczeniami.
        """
        # Predykcje
        df = df.copy()
        df["pred_score"] = model.predict_proba(df)[:, 1]
        df["pred_label"] = (df["pred_score"] >= threshold).astype(int)

        results = pd.concat([
            df_other_cols["main_date"].dt.date.rename("main_date"),
            df_other_cols[["household_id", "order_id"]],
            df_other_cols[dataset["target_col"]
                        ].astype(int).rename(dataset["target_col"]),
            df[["pred_label", "pred_score"]]
        ], axis=1)

        # Przypisanie pred_label_at_first rekordom z obecnego tygodnia
        today = datetime.today().date()
        one_week_ago = today - timedelta(days=7)
        results["pred_label_at_first"] = None
        mask = ((results["main_date"] >= one_week_ago) & 
                (results["main_date"] <= today))
        results.loc[mask, "pred_label_at_first"] = results.loc[mask, "pred_label"]

        return results

    @staticmethod
    def save_results_to_sql(results, engine, if_exists="append"):
        """Zapisuje DataFrame do tabeli analizy.summary.return_model_results."""
        results.to_sql(
            name="return_model_results",
            con=engine,
            schema="analizy.summary",
            if_exists=if_exists,
            index=False
        )
        print(
            "Wynik zapisano w tabeli "
            "'analizy.summary.return_model_results'."
        )
        engine.dispose()

    @staticmethod
    def update_current_week_predictions(engine, df_updates):
        """
        Aktualizuje masowo return_time_model_results
        za pomocą staging table i pojedynczego UPDATE.
        """
        if df_updates.empty:
            print("Brak rekordów do aktualizacji.")
            return

        # Wgraj staging table
        df_updates.to_sql(
            name="return_model_staging",
            con=engine,
            schema="analizy.summary",
            if_exists="replace",
            index=False
        )
        print(f"Wgrano {len(df_updates)} rekordów do staging table.")

        # Wykonaj UPDATE z JOIN
        update_query = text("""
            UPDATE t
            SET
                t.main_date = s.main_date,
                t.household_id = s.household_id,
                t.next_purchase_in_18m = s.next_purchase_in_18m,
                t.pred_label = s.pred_label,
                t.pred_score = s.pred_score,
                t.pred_label_at_first = s.pred_label_at_first
            FROM analizy.summary.return_model_results t
            INNER JOIN analizy.summary.return_model_staging s
                ON t.order_id = s.order_id;
        """)

        with engine.begin() as conn:
            conn.execute(update_query)

        print("Masowa aktualizacja zakończona.")
        
    @staticmethod
    def update_remaining_18m_rows(engine, df_updates):
        """
        Aktualizuje masowo return_time_model_results
        za pomocą staging table i pojedynczego UPDATE.
        """
        if df_updates.empty:
            print("Brak rekordów do aktualizacji.")
            return

        # Wgraj staging table
        df_updates.to_sql(
            name="return_model_staging",
            con=engine,
            schema="analizy.summary",
            if_exists="replace",
            index=False
        )
        print(f"Wgrano {len(df_updates)} rekordów do staging table.")

        # Wykonaj UPDATE z JOIN
        update_query = text("""
            UPDATE t
            SET
                t.main_date = s.main_date,
                t.household_id = s.household_id,
                t.next_purchase_in_18m = s.next_purchase_in_18m,
                t.pred_label = s.pred_label,
                t.pred_score = s.pred_score
            FROM analizy.summary.return_model_results t
            INNER JOIN analizy.summary.return_model_staging s
                ON t.order_id = s.order_id;
        """)

        with engine.begin() as conn:
            conn.execute(update_query)

        print("Masowa aktualizacja zakończona.")

# REGRESSION MODEL 

class ReturnTimeModelTransformFunctions:
    def __init__(self):
        pass

    @staticmethod
    def generate_return_predictions(model, df, df_other_cols, dataset):
        """
        Generuje predykcje dni do powrotu i flagi 'at_first' dla bieżącego tygodnia.

        Parametry:
        - model: wytrenowany model PyCaret (lub inny zgodny z predict_model)
        - df: DataFrame z cechami do predykcji
        - df_other_cols: DataFrame z kolumnami pomocniczymi (daty, ID)
        - dataset: dict zawierający klucz 'target_col'

        Zwraca:
        - DataFrame results z predykcjami, oczekiwaną datą powrotu
        oraz flagami dla bieżącego tygodnia
        """

        # Predykcja liczby dni
        preds = predict_model(model, data=df)['prediction_label']
        exp_date = df_other_cols['main_date'] + pd.to_timedelta(np.floor(preds), unit='d')

        # Sklejenie DataFrame
        results = pd.concat([
            df_other_cols['main_date'].dt.date.rename('main_date'),
            df_other_cols[['household_id', 'order_id']],
            df_other_cols[dataset['target_col']].fillna(9999).astype(int).rename(dataset['target_col']),
            preds.rename('pred_label'),
            exp_date.dt.date.rename('pred_date')
        ], axis=1)

        # Flagowanie predykcji w ostatnim tygodniu
        today = datetime.today().date()
        one_week_ago = today - timedelta(days=7)

        results['pred_label_at_first'] = None
        results['pred_date_at_first'] = None

        mask = (results['main_date'] >= one_week_ago) & (results['main_date'] <= today)

        results.loc[mask, 'pred_label_at_first'] = results.loc[mask, 'pred_label']
        results.loc[mask, 'pred_date_at_first'] = results.loc[mask, 'pred_date']

        return results
    
    @staticmethod
    def save_results_to_sql(results, engine, if_exists="append"):
        """Zapisuje DataFrame do tabeli analizy.summary.return_time_model_results."""
        results.to_sql(
            name="return_time_model_results",
            con=engine,
            schema="analizy.summary",
            if_exists=if_exists,
            index=False
        )
        print(
            "Wynik zapisano w tabeli "
            "'analizy.summary.return_time_model_results'."
        )
        engine.dispose()

    @staticmethod
    def update_current_week_predictions(engine, df_updates):
        """
        Aktualizuje masowo return_time_model_results
        za pomocą staging table i pojedynczego UPDATE.
        """
        if df_updates.empty:
            print("Brak rekordów do aktualizacji.")
            return

        # Wgraj staging table
        df_updates.to_sql(
            name="return_time_model_staging",
            con=engine,
            schema="analizy.summary",
            if_exists="replace",
            index=False
        )
        print(f"Wgrano {len(df_updates)} rekordów do staging table.")

        # Wykonaj UPDATE z JOIN
        update_query = text("""
            UPDATE t
            SET
                t.main_date = s.main_date,
                t.household_id = s.household_id,
                t.target_days = s.target_days,
                t.pred_label = s.pred_label,
                t.pred_date = s.pred_date,
                t.pred_label_at_first = s.pred_label_at_first,
                t.pred_date_at_first = s.pred_date_at_first
            FROM analizy.summary.return_model_results t
            INNER JOIN analizy.summary.return_time_model_staging s
                ON t.order_id = s.order_id;
        """)

        with engine.begin() as conn:
            conn.execute(update_query)

        print("Masowa aktualizacja zakończona.")
        
    @staticmethod
    def update_remaining_18m_rows(engine, df_updates):
        """
        Aktualizuje masowo return_time_model_results
        za pomocą staging table i pojedynczego UPDATE.
        """
        if df_updates.empty:
            print("Brak rekordów do aktualizacji.")
            return

        # Wgraj staging table
        df_updates.to_sql(
            name="return_time_model_staging",
            con=engine,
            schema="analizy.summary",
            if_exists="replace",
            index=False
        )
        print(f"Wgrano {len(df_updates)} rekordów do staging table.")

        # Wykonaj UPDATE z JOIN
        update_query = text("""
            UPDATE t
            SET
                t.main_date = s.main_date,
                t.household_id = s.household_id,
                t.target_days = s.target_days,
                t.pred_label = s.pred_label,
                t.pred_date = s.pred_date
            FROM analizy.summary.return_time_model_results t
            INNER JOIN analizy.summary.return_time_model_staging s
                ON t.order_id = s.order_id;
        """)

        with engine.begin() as conn:
            conn.execute(update_query)

        print("Masowa aktualizacja zakończona.")


