import numpy as np
import pandas as pd

PLIK = "G2_S12__b03_diabetic_retinopathy__v01.csv"

# Wczytanie danych
df = pd.read_csv(PLIK)
X = df.drop(columns="target")
y = df["target"]

# Podstawowe informacje
print("Liczba rekordow:", len(df))
print("Liczba cech:", X.shape[1])
print("Liczba klas:", y.nunique())

# Rozklad klas (liczba rekordow w kazdej klasie)
print("\nRozklad klas:")
print(y.value_counts().sort_index())

# Braki danych i duplikaty
print("\nBraki danych:", df.isna().sum().sum())
print("Zduplikowane wiersze:", df.duplicated().sum())

# Typy cech: cecha z wartosciami tylko 0/1 traktujemy jako binarna,
# pozostale jako ilosciowe
binarne = [c for c in X.columns if set(X[c].unique()) <= {0, 1}]
ilosciowe = [c for c in X.columns if c not in binarne]
print("\nCechy binarne:", binarne)
print("Cechy ilosciowe:", ilosciowe)

# Zakresy cech - pozwalaja ocenic, czy potrzebna jest standaryzacja
print("\nZakresy cech:")
print(X.describe().T[["min", "max", "mean", "std"]].round(3))
