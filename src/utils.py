import pandas as pd


def get_statistics(df):

    return {
        "Jumlah Data": len(df),
        "Jumlah Kolom": len(df.columns),
        "Missing": df.isnull().sum().sum(),
        "Duplicate": df.duplicated().sum()
    }