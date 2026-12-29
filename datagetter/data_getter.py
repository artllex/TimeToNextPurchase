# Author: Arkadiusz Pajda <arkadiusz.pajda.97@onet.pl>
# License: BSD 3 clause

import pandas as pd
from pandas.api.types import is_string_dtype, is_categorical_dtype
import os
from sqlalchemy import create_engine
from typing import Optional, List, Dict, Tuple, Any
import inspect
import time
import matplotlib.pyplot as plt


class DataGetter:
    def __init__(self):
        pass
    
    @staticmethod
    def validate_cols(
        df: pd.DataFrame, 
        required_columns: list, 
        raise_error: bool = False
    ):
        """Sprawdza, czy DataFrame zawiera wymagane kolumny."""
        if isinstance(required_columns, str):
            try:
                required_columns = globals()[required_columns]
            except KeyError:
                raise ValueError(
                    f"Nie udało się znaleźć zmiennej {required_columns}." 
                    " Proszę upewnić się, że zmienna istnieje."
                    )
        required_columns = list(required_columns).copy()
        
        if not isinstance(required_columns, list):
            raise ValueError("required_columns powinno być listą, " 
                            f"a nie {type(required_columns)}")

        missing_cols = set(required_columns) - set(df.columns)
        if missing_cols:
            message = f"Brakuje kolumn: {missing_cols}"
            if raise_error:
                raise AssertionError(message)
            else:
                print("Ostrzeżenie:", message)
        else:
            print("Walidacja kolumn zakończona sukcesem.")

    @staticmethod    
    def _load_csv_data(
        csv_filename: str, 
        engine: Optional[str] = 'pyarrow'
        ) -> pd.DataFrame:
        """
        Wczytuje dane z pliku CSV.

        Parametry:
            csv_filename (str): Ścieżka do pliku CSV.
            engine (Optional[str]): Silnik używany do parsowania 
            pliku CSV (np. 'pyarrow', 'c', 'python').
            Domyślnie 'pyarrow' dla lepszej wydajności.

        Zwraca:
            pd.DataFrame: DataFrame zawierający dane z pliku CSV.

        Dodatkowo wypisuje w konsoli czas ładowania w sekundach.
        """
        start = time.time()
        df = pd.read_csv(csv_filename, encoding='utf-8', engine=engine)
        end = time.time()
        print(f"Czas ładowania pliku: {end - start:.4f} sekundy")
        return df

    @staticmethod
    def _load_local_data(hosty_baz_path: str,
                         sql_file_path: str,
                         config_indices: Dict[str, Tuple[int, int]],
                         sql_query: Optional[str] = None) -> pd.DataFrame:
        print("Praca w środowisku lokalnym.")
        bazy = pd.read_csv(hosty_baz_path, sep=';')
        try:
            user = bazy.iat[config_indices['user'][0], 
                            config_indices['user'][1]]
            password = bazy.iat[config_indices['password'][0], 
                                config_indices['password'][1]]
            host = bazy.iat[config_indices['host'][0], 
                            config_indices['host'][1]]
            port = int(bazy.iat[config_indices['port'][0], 
                                config_indices['port'][1]])
            database = bazy.iat[config_indices['database'][0], 
                                config_indices['database'][1]]
        except KeyError as e:
            raise ValueError(f"Brak klucza w config_indices: {e}")
        except IndexError as e:
            raise ValueError(
                f"Błąd indeksowania w pliku lokalnym hosty_baz_path: {e}"
                )
        engine = create_engine(
            f"mssql+pyodbc://{user}:{password}@{host}:{port}/{database}"
            f"?driver=ODBC+Driver+18+for+SQL+Server&TrustServerCertificate=yes"
        )
        if sql_query is None:
            with open(sql_file_path, 'r', encoding='utf-8') as file:
                sql_query = file.read()
        try:
            df = pd.read_sql(sql_query, engine)
            print(df.head())
        except Exception as e:
            raise RuntimeError(f"Błąd podczas wykonywania zapytania SQL: {e}")
        finally:
            engine.dispose()
        return df

    @staticmethod
    def _load_server_data(
        hosty_baz_path: str,
        sql_file_path: str,
        config_indices: Dict[str, Tuple[int, int]],
        sql_query: Optional[str] = None
        ) -> pd.DataFrame:
        print("Praca w środowisku serwerowym.")
        if not os.path.exists(hosty_baz_path):
            raise FileNotFoundError(
                "Plik konfiguracyjny serwera " 
                f"nie został znaleziony: {hosty_baz_path}"
                )
        bazy = pd.read_csv(hosty_baz_path, sep=';')
        try:
            user = bazy.iat[config_indices['user'][0], 
                            config_indices['user'][1]]
            password = bazy.iat[config_indices['password'][0], 
                                config_indices['password'][1]]
            host = bazy.iat[config_indices['host'][0], 
                            config_indices['host'][1]]
            port = int(bazy.iat[config_indices['port'][0], 
                                config_indices['port'][1]])
            database = bazy.iat[config_indices['database'][0], 
                                config_indices['database'][1]]
        except KeyError as e:
            raise ValueError(f"Brak klucza w config_indices: {e}")
        except IndexError as e:
            raise ValueError(
                f"Błąd indeksowania w pliku serwerowym hosty_baz_path: {e}"
                )
        engine = create_engine(
            f"mssql+pymssql://{user}:{password}@{host}:{port}/{database}"
        )
        if sql_query is None:
            with open(sql_file_path, 'r', encoding='utf-8') as file:
                sql_query = file.read()
        try:
            df = pd.read_sql(sql_query, engine)
            print(df.head())
        except Exception as e:
            raise RuntimeError(f"Błąd podczas wykonywania zapytania SQL: {e}")
        finally:
            engine.dispose()
        return df

    @staticmethod
    def get_data(
        use_csv: bool = True,
        export_dataset: bool = False,
        engine: Optional[str] = 'pyarrow',
        csv_filename: str = 'datagetter/dataset.csv',
        sql_query: Optional[str] = None,
        required_columns: Optional[List[str]] = None,
        raise_error: bool = False,
        hosty_baz_path: Optional[str] = None,
        sql_file_path: Optional[str] = None,
        environment: Optional[str] = None,
        config_indices: Optional[Dict[str, Tuple[int, int]]] = None
    ) -> pd.DataFrame:
        """
        Pobiera dane z lokalnego pliku CSV lub z bazy SQL.

        Parameters:
        - use_csv (bool): Jeśli True, wczytuje dane z CSV.
        Jeśli False, dane są pobierane z bazy SQL.
        - export_dataset (bool): Zapisuje wczytane dane do pliku CSV.
        - engine (Optional[str]): Silnik używany do parsowania 
            pliku CSV (np. 'pyarrow', 'c', 'python').
            Domyślnie 'pyarrow' dla lepszej wydajności.
        - csv_filename (str): Ścieżka do pliku CSV.
        - sql_query (str, optional): Zapytanie SQL. 
        Jeśli None, zostanie odczytane z pliku.
        - required_columns (list, optional): Lista wymaganych kolumn.
        - raise_error (bool): Czy podnosić błąd, jeśli brakuje kolumn.
        - hosty_baz_path (str, optional): Ścieżka do pliku 
        konfiguracyjnego hostów bazowych (używana przy SQL).
        - sql_file_path (str, optional): Ścieżka do pliku 
        z zapytaniem SQL (używana przy SQL).
        - environment (str, optional): 'local' lub 'server'. 
        Jeśli None, najpierw próbuje konfiguracji serwerowej, 
        a w razie niepowodzenia – lokalnej.
        - config_indices (dict, optional): Indeksy konfiguracji SQL.
        
        Returns:
        - pd.DataFrame: Wczytany DataFrame.
        """
        if use_csv:
            df = DataGetter._load_csv_data(csv_filename, engine=engine)
        else:
            if environment is not None:
                env = environment.lower()
                if env == 'local':
                    df = DataGetter._load_local_data(
                        hosty_baz_path, sql_file_path, 
                        config_indices, sql_query
                        )
                elif env == 'server':
                    df = DataGetter._load_server_data(
                        hosty_baz_path, sql_file_path, 
                        config_indices, sql_query
                        )
                else:
                    raise ValueError(
                        "Environment must be 'local' or 'server'."
                        )
            else:
                try:
                    df = DataGetter._load_server_data(
                        hosty_baz_path, sql_file_path, 
                        config_indices, sql_query
                        )
                except Exception as e:
                    print("Ładowanie danych w trybie " 
                          "serwerowym nie powiodło się:", e)
                    print("Próbuję konfiguracji lokalnej.")
                    df = DataGetter._load_local_data(
                        hosty_baz_path, sql_file_path, 
                        config_indices, sql_query
                        )
        if export_dataset:
            df.to_csv(csv_filename, index=False, encoding='utf-8')
        req_cols = required_columns if required_columns is not None else []
        if req_cols:
            DataGetter.validate_cols(df, req_cols, raise_error=raise_error)
        return df

    @staticmethod 
    def dtype_conv_w_map(df, dtype_mapping) -> pd.DataFrame:
        """
        Ustawia typ kolumny zgodnie ze słownikiem dtype_mapping.
        Dla pozostałych kolumn wykonywana jest konwersja 
        na typ numeryczny.
        
        Parametry:
            df (pd.DataFrame): Oryginalny DataFrame.
            dtype_mapping (dict): Słownik mapujący nazwy kolumn 
            na docelowe typy danych. 
            Przykład: {'col1': 'int64', 'col2': 'float'}
        
        Zwraca:
            pd.DataFrame: DataFrame z przekonwertowanymi kolumnami.
        """        
        mapped_cols = set(dtype_mapping.keys())
        not_mapped_cols = df.columns.difference(mapped_cols)
        

        df.loc[:, not_mapped_cols] = (df.loc[:, not_mapped_cols]
                                      .apply(pd.to_numeric, errors='coerce'))
        
        common_cols = mapped_cols.intersection(df.columns)
        for col in common_cols:
            target_dtype = dtype_mapping[col]
            if target_dtype in ['int', 'int64']:
                numeric_series = pd.to_numeric(df[col], errors='coerce')
                df[col] = numeric_series.round().astype("Int64")
            else:
                df[col] = df[col].astype(target_dtype)
        
        return df

    @staticmethod
    def dtype_conv_int_to_float(df: pd.DataFrame) -> pd.DataFrame:
        """
        Konwersja kolumn typu integer na float64 in place.
        """
        int_cols = df.select_dtypes(include=['integer']).columns
        df[int_cols] = df[int_cols].astype('float64', copy=False)
        return df
    
    @staticmethod
    def check_negative_values(df: pd.DataFrame) -> Dict[str, Any]:
        """
        Checks all columns in the DataFrame for negative values.
        Returns a dictionary where each key is a column name 
        and the value is a dictionary containing the check result. 
        For non-numeric columns, an error message is provided.
        """
        negative_check_result = {}
        for column in df.columns:
            if not pd.api.types.is_numeric_dtype(df[column]):
                negative_check_result[column] = {
                    "error": f"Column '{column}' is not numeric" 
                    " and cannot be checked for negative values."
                }
            else:
                has_negative = (df[column] < 0).any()
                negative_check_result[column] = {
                    "has_negative": has_negative
                }
        return negative_check_result
    
    @staticmethod
    def missing_data(df: pd.DataFrame) -> pd.DataFrame:
        """
        Wylicza procentowy i bezwzględny rozkład 
        brakujących danych dla każdej kolumny.
        
        Args:
            df (pd.DataFrame): DataFrame, 
            w którym mają być wyliczone braki danych.
        
        Returns:
            pd.DataFrame: Tabela z kolumnami 
            'Missing Percentage [%]' oraz 'Missing Count'.
        """
        missing_percent = (df.isnull().mean() * 100).astype(int)
        missing_count = df.isnull().sum()
        missing_table = (
            pd.DataFrame({
                'Missing Percentage [%]': missing_percent,
                'Missing Count': missing_count
                })
        )
        return missing_table
    
    @staticmethod
    def check_missing_data(df: pd.DataFrame, df_name: str = None):
        """
        Generuje i wypisuje tabelę podsumowującą 
        braki danych w DataFrame.
        
        Jeśli w którejś kolumnie są braki, wypisuje komunikat 
        o problemie i zwraca tabelę z brakującymi danymi.
        Alternatywnie wypisuje komunikat "All OK: No missing data."
        
        Args:
            df (pd.DataFrame): DataFrame do analizy braków danych.
            df_name (str, optional): Nazwa DataFrame, 
            jeśli nie podana, jest wyciągana automatycznie 
            z kontekstu wywołania funkcji.
        
        Returns:
            pd.DataFrame lub None: Tabela z brakami danych, 
            jeśli są, lub None.
        """
        
        if df_name is None:
            frame = inspect.currentframe().f_back
            for name, value in frame.f_globals.items():
                if value is df:
                    df_name = name
                    break
            else:
                df_name = 'DataFrame'
        
        missing = DataGetter.missing_data(df)
        missing = (missing[missing['Missing Count'] > 0]
                   .sort_values(by='Missing Count', ascending=False))
        
        if not missing.empty:
            missing_columns = ', '.join(missing.index)
            message = ("Model cannot be created due to missing data in" 
                       f" {df_name} DataFrame.\n" 
                       f"Missing data in columns: {missing_columns}\n")
            print(message)
            return missing
        
        print(f"All OK: No missing data in '{df_name}' DataFrame.\n")
        return None
    
    @staticmethod
    def low_var_cols(
        df, 
        num_threshold=0.0, 
        cat_threshold=1, 
        remove=True, 
        verbose=True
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
            return (df.drop(columns=low_var_cols), low_var_cols)
        else:
            return low_var_cols

    @staticmethod
    def dtype_conv_str_to_cat(df, columns=None, exclude=None):
        """
        Funkcja przetwarza kolumny zawierające wartości tekstowe, 
        konwertując je na typ 'category' i zamieniając kategorie 
        na kody liczbowe, z możliwością pominięcia wybranych kolumn.

        Args:
            df (pd.DataFrame): DataFrame, na którym ma być 
                wykonana transformacja.
            columns (list, opcjonalnie): Lista nazw kolumn 
                do przetworzenia. Jeśli None, wybierane 
                są automatycznie kolumny tekstowe.
            exclude (list, opcjonalnie): Lista kolumn, które 
                mają zostać pominięte w przetwarzaniu.

        Returns:
            pd.DataFrame: Zmodyfikowany DataFrame 
            z przekonwertowanymi kolumnami.
        """
        if exclude is None:
            exclude = []

        if columns is None:
            columns = [
                col for col in df.columns 
                if is_string_dtype(df[col]) 
                and not is_categorical_dtype(df[col]) 
                and col not in exclude
            ]
        else:
            columns = [col for col in columns if col not in exclude]

        for col in columns:
            if col in df.columns:
                df[col] = df[col].astype('category').cat.codes.astype('int64')
            else:
                print(f"Uwaga: kolumna '{col}' nie została znaleziona w DataFrame!")

        return df
    
    @staticmethod
    def drop_cols(df, cols):
        """
        Usuwa kolumny z DataFrame, tylko jeśli istnieją. 
        Dla brakujących kolumn wypisuje ostrzeżenie.

        Parameters:
        - df (pd.DataFrame): wejściowy DataFrame
        - cols (list): lista kolumn do usunięcia

        Returns:
        - pd.DataFrame: zaktualizowany DataFrame 
        bez nieistniejących kolumn
        """
        existing_cols = df.columns.tolist()

        to_drop = [col for col in cols if col in existing_cols]
        missing = [col for col in cols if col not in existing_cols]

        df = df.drop(columns=to_drop)

        if missing:
            print("Ostrzeżenie: Poniższe kolumny nie istnieją w DataFrame " 
                  f"i nie zostały usunięte: {missing}")

        return df
    
    @staticmethod
    def apply_turbo_sampling(df, dataset, seed):
        """
        Ogranicza liczbę kolumn i/lub wierszy w df na podstawie 
        ustawień w dataset.

        Parametry:
        - df: DataFrame do przetworzenia
        - dataset: obiekt zawierający ustawienia 
        - seed: ustawienia random_state

        Ustawienia dataset:
        - sample_cols: bool – czy ograniczać kolumny
        - n_cols: int – ile kolumn zachować (domyślnie 10)
        - sample_rows: bool – czy samplować wiersze
        - n_rows: int – ile wierszy samplować

        Zwraca:
        - df: przetworzony DataFrame
        """
        if dataset.get("sample_cols", False):
            n_cols = dataset.get("n_cols", 10)
            df = df.iloc[:, :n_cols]

        if dataset.get("sample_rows", False):
            n_rows = dataset.get("n_rows", len(df))
            df = (
                df.sample(n_rows, random_state=seed)
                .reset_index(drop=True)
                .copy()
            )

        return df
    
    @staticmethod
    def apply_configured_filters(df, dataset):
        """
        Filtrowanie DataFrame na podstawie zapytań 
        `df_query_0`, ..., `df_query_3` z dataset.
        Po wybranych filtrach usuwa kolumny pomocnicze: 
        'row_multi' i 'row_multi_purch'.

        Parametry:
        - df: DataFrame do filtrowania
        - dataset: obiekt z konfiguracją filtrów

        Zwraca:
        - df: przefiltrowany DataFrame
        """
        if "df_query_0a" in dataset:
            df = df.query(dataset["df_query_0a"])
        if "df_query_0b" in dataset:
            df = df.query(dataset["df_query_0b"])
        
        if "df_query_status" in dataset:
            df = df.loc[~df['status_id'].isin([104, 1, 6, 0])]

        if "df_query_1" in dataset and "row_multi" in df.columns:
            df = df.query(dataset["df_query_1"])
            df = df.drop(columns=["row_multi"])

        if "df_query_2" in dataset and "row_multi_purch" in df.columns:
            df = df.query(dataset["df_query_2"])
            df = df.drop(columns=["row_multi_purch"])

        if "df_query_3" in dataset:
            df = df.query(dataset["df_query_3"])

        return df

    @staticmethod
    def plot_target_pct_per_group(
        df,
        target_col=None,
        group_by=None,
        group_by_month=False,
        filters: dict = None,
        x_range: tuple = None
    ):
        """
        Tworzy wykres % klientów powracających względem jednej grupującej kolumny.

        Parametry:
        - df: pd.DataFrame – dane źródłowe
        - target_col: str – kolumna z flagą powrotu klienta (1 = wrócił, 0 = nie)
        - group_by: str – kolumna do grupowania (np. 'main_date', 'channel', 'region')
        - group_by_month: bool – czy konwertować kolumnę group_by na miesiące (dla dat)
        - filters: dict|None – np. {"country": "Polska", "channel": "online"}
        - x_range: tuple|None – np. (1, 10) lub ('2022-01', '2023-01')
        """
        if group_by not in df.columns:
            print(f"⚠️ Kolumna '{group_by}' nie istnieje w zbiorze.")
            
        df_viz = df.copy()

        # Filtrowanie rekordów wg słownika
        if filters:
            for col, val in filters.items():
                df_viz = df_viz[df_viz[col] == val]

        # Przekształcenie daty na miesiące
        if group_by_month:
            df_viz[group_by] = pd.to_datetime(df_viz[group_by]).dt.to_period("M")

        # Grupowanie i agregacja
        agg_series = df_viz.groupby(group_by)[target_col].mean()

        # Filtrowanie zakresu X
        if x_range:
            agg_series = agg_series.loc[x_range[0]:x_range[1]]

        # Wybór typu wykresu w zależności od typu kolumny
        group_dtype = df_viz[group_by].dtype
        plot_kind = ("bar" if pd.api.types.is_object_dtype(group_dtype) or 
                     pd.api.types.is_categorical_dtype(group_dtype) else "line")

        # Wykres
        if plot_kind == 'line':
            agg_series.plot(
                kind='line',
                title=f"Udział % targetu wg {group_by}",
                marker='o',
                figsize=(7, 3),
                grid=True
            )
        else:
            agg_series.plot(
                kind='bar',
                title=f"Udział % targetu wg {group_by}",
                figsize=(7, 3),
                grid=True
            )

        plt.ylabel("Średni udział % targetu")
        plt.xlabel(group_by)
        plt.tight_layout()
        plt.show()

    @staticmethod
    def print_class_distribution(df, target_col):
        """
        Wypisuje liczebność klas, ich udział procentowy i sumę.
        Pokazuje też liczbę kolumn w zbiorze.
        """
        class_counts = df[target_col].value_counts().sort_index()
        total = class_counts.sum()

        result_df = (
            class_counts.rename_axis(target_col)
            .reset_index(name='count')
            .assign(percentage=lambda d: d['count'] / total * 100).round(2)
            .set_index(target_col)
        )

        # Dodanie wiersza SUMA z pustym procentem
        result_df.loc['SUMA'] = [result_df['count'].sum(), '']

        print("Unique target classes:")
        print(result_df.round({'percentage': 2}))
        print(f"\nLiczba kolumn w zbiorze: {df.shape[1]}")

    @staticmethod
    def convert_missing_to_nan(df, config):
        """
        - Utrzymuje typy danych dla kolumn tekstowych (np. order_id)
        - Przekształca kolumny numeryczne na float64
        """
        df_dates = df[config.date_cols].copy()

        df_no_date_cols = df.drop(columns=config.date_cols).copy()

        # Zamień wartości numeryczne na float64
        num_cols = df_no_date_cols.select_dtypes(include=['number']).columns
        df_no_date_cols[num_cols] = df_no_date_cols[num_cols].astype("float64")

        filtered_keys = [
            col for col, dtype in config.dtype_mapping.items()
            if dtype in ['object', 'category']
        ]
        for col in filtered_keys:
            if col in df_no_date_cols.columns:
                df_no_date_cols[col] = df_no_date_cols[col].astype("object")

        df_cleaned = pd.concat([df_no_date_cols, df_dates], axis=1)

        return df_cleaned
    
    @staticmethod
    def filter_by_target_days_and_date(
        df, 
        min_days=28, 
        max_days=550, 
        cutoff_date='2023-12-01'
        ):
        """
        Filtrowanie danych na podstawie liczby dni 
        targetu oraz daty.

        Parametry:
            df (pd.DataFrame): Dane wejściowe zawierające 
            kolumny 'target_days', 'main_date', 'month'.
            min_days (int): Minimalna liczba dni 
            targetu (domyślnie 28).
            max_days (int): Maksymalna 
            liczba dni targetu (domyślnie 550).
            cutoff_date (str lub pd.Timestamp): Maksymalna 
            data dla 'main_date' (domyślnie '2023-12-01').

        Zwraca:
            pd.DataFrame: Przefiltrowany DataFrame 
            bez kolumny 'month'.
        """
        df = df.copy()
        df = df.loc[(df['target_days'] >= min_days) & (
            df['target_days'] <= max_days)]
        df = df.loc[df['main_date'] < pd.to_datetime(cutoff_date)]
        df = df.drop(columns=['month'], errors='ignore')
        return df
    
    @staticmethod
    def get_engine(config):
        """
        Tworzy SQLAlchemy engine na podstawie konfiguracji środowiska.
        """
        engine = None
        try:
            print("Próba połączenia w środowisku SERWERA...")
            bazy = pd.read_csv(config.server_hosty_baz_path, sep=';')
            user = bazy.iat[config.server_config_indices['user'][0],
                            config.server_config_indices['user'][1]]
            password = bazy.iat[config.server_config_indices['password'][0],
                                config.server_config_indices['password'][1]]
            host = bazy.iat[config.server_config_indices['host'][0],
                            config.server_config_indices['host'][1]]
            port = bazy.iat[config.server_config_indices['port'][0],
                            config.server_config_indices['port'][1]]
            database = bazy.iat[config.server_config_indices['database'][0],
                                config.server_config_indices['database'][1]]
            engine = create_engine(
                f"mssql+pyodbc://{user}:{password}@{host}:{port}/{database}"
                "?driver=ODBC+Driver+18+for+SQL+Server&TrustServerCertificate=yes"
            )
        except Exception as e:
            print(f"Błąd połączenia z serwerem: {e}")
            print("Próba połączenia w środowisku LOKALNYM...")
            bazy = pd.read_csv(config.local_hosty_baz_path, sep=';')
            user = bazy.iat[config.local_config_indices['user'][0],
                            config.local_config_indices['user'][1]]
            password = bazy.iat[config.local_config_indices['password'][0],
                                config.local_config_indices['password'][1]]
            host = bazy.iat[config.local_config_indices['host'][0],
                            config.local_config_indices['host'][1]]
            port = bazy.iat[config.local_config_indices['port'][0],
                            config.local_config_indices['port'][1]]
            database = bazy.iat[config.local_config_indices['database'][0],
                                config.local_config_indices['database'][1]]
            engine = create_engine(
                f"mssql+pyodbc://{user}:{password}@{host}:{port}/{database}"
                "?driver=ODBC+Driver+18+for+SQL+Server&TrustServerCertificate=yes"
            )
        return engine



#%%
try: # server:
    df_current_db = DataGetter.get_data(
        **config.common_params,
        sql_query=config.sql_query_current_db,
        csv_filename=csv_filename,
        hosty_baz_path=config.server_hosty_baz_path,
        config_indices=config.server_config_indices)
     # local:
except Exception as e:
    print(e)
    df_current_db = DataGetter.get_data(
        **config.common_params,
        csv_filename=csv_filename,
        sql_query=config.sql_query_current_db,
        hosty_baz_path=config.local_hosty_baz_path,
        config_indices=config.local_config_indices)



def get_data(
    use_csv: bool = True,
    export_dataset: bool = False,
    engine: Optional[Engine] = None,
    csv_filename: str = 'datagetter/dataset.csv',
    sql: Optional[str] = None,
    required_columns: Optional[List[str]] = None,
    raise_error: bool = False
) -> pd.DataFrame:
    """
    Pobiera dane z lokalnego pliku CSV lub z bazy SQL.
    """
    if use_csv:
        df = DataGetter._load_csv_data(csv_filename, engine='pyarrow')
    else:
        if sql is None:
            raise ValueError("'sql' musi być ścieżką lub kodem SQL.")
        if os.path.exists(sql):
            print(f"Ładowanie zapytania SQL z pliku: {sql}")
            with open(sql, 'r', encoding='utf-8') as file:
                sql_query = file.read()
        else:
            sql_query = sql
        try:
            df = pd.read_sql(sql_query, engine)
        except Exception as e:
            raise RuntimeError(f"Błąd wykonywania zapytania SQL: {e}")
        finally:
            engine.dispose()
            if export_dataset:
                df.to_csv(csv_filename, index=False, encoding='utf-8')

    req_cols = required_columns if required_columns is not None else []
    if req_cols:
        DataGetter.validate_cols(df, req_cols, raise_error=raise_error)
        
    return df
