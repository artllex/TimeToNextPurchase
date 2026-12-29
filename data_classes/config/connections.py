import pandas as pd
from sqlalchemy import create_engine
import os
import urllib


class Connections:
    def __init__(self):
        pass

    @staticmethod
    def _hosty_baz(row_index: int, db_type: str = "postgresql"):
        """
        Tworzy SQLAlchemy engine na podstawie configu hosty_baz.csv.

        Parametry:
        - row_index: który wiersz z configu
        - db_type: 'postgresql' lub 'mssql'

        Zwraca:
        - SQLAlchemy engine
        """
        paths = os.environ["HOSTS_FILES"].split(os.pathsep)













        bazy = None
        for path in paths:
            try:
                bazy = pd.read_csv(path, sep=';', decimal=',')
                break
            except FileNotFoundError:
                continue

        if bazy is None:
            raise FileNotFoundError(
                "Nie znaleziono pliku hosty_baz.csv w żadnej lokalizacji."
            )

        dbname = str(bazy.iloc[row_index, 0])
        host = str(bazy.iloc[row_index, 2])
        port = int(float(bazy.iloc[row_index, 3]))
        user = str(bazy.iloc[row_index, 4])
        password = str(bazy.iloc[row_index, 5])

        if db_type == "postgresql":
            engine = create_engine(
                f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{dbname}"
            )
        elif db_type == "mssql":
            engine = create_engine(
                f"mssql+pyodbc://{user}:{password}@{host}:{port}/{dbname}"
                "?driver=ODBC+Driver+18+for+SQL+Server&TrustServerCertificate=yes"
            )
        else:
            raise ValueError("db_type musi być 'postgresql' lub 'mssql'.")

        return engine

    @staticmethod
    def _polaczenie_airflow_warehouse():
        """
        Tworzy SQLAlchemy engine dla Airflow
        (MSSQL) z wykorzystaniem zmiennych środowiskowych.
        """
        user = os.environ["DB_USER"]
        password = os.environ["DB_PASSWORD"]

        params = urllib.parse.quote_plus(
            f"DRIVER={{ODBC Driver 18 for SQL Server}};"
            f"SERVER={os.environ['DB_HOST']};"
            f"DATABASE=analizy;"
            f"UID={user};"
            f"PWD={password};"
            f"Encrypt=no;"
        )

        engine = create_engine(f"mssql+pyodbc:///?odbc_connect={params}")
        return engine

    @staticmethod
    def polaczenie_analizy_slave():
        """Połączenie do bazy 'analizy_slave' (Postgres)"""
        return Connections._hosty_baz(row_index=0, db_type="postgresql")

    @staticmethod
    def polaczenie_analizy_master():
        """Połączenie do bazy 'analizy_master' (Postgres)"""
        return Connections._hosty_baz(row_index=1, db_type="postgresql")

    @staticmethod
    def polaczenie_hurtownia_master():
        """
        Połączenie do bazy 'hurtownia_master' (MS SQL Server):
        - najpierw próbuje airflow
        - jeśli nie działa, używa klasycznego configu
        """
        try:
            print("Próba połączenia przez airflow...")
            return Connections._polaczenie_airflow_warehouse()
        except Exception as e:
            print("Połączenie airflow nieudane")
            print("Próba klasycznego połączenia z hosty_baz.csv...")
            return Connections._hosty_baz(row_index=9, db_type="mssql")
