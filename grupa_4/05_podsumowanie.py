import os

import pandas as pd

from wspolne import FOLDER_WYNIKOW, EPOKI

# Zbiorcza tabela wynikow wszystkich trzech eksperymentow (po ostatniej epoce)
eksperymenty = {
    "aktywacje": "Funkcje aktywacji, (20, 10), adam",
    "optymalizatory": "Algorytmy optymalizacji, (20, 10), relu",
    "architektury": "Architektury, relu, adam",
}

tabele = []
for nazwa, opis in eksperymenty.items():
    tabela = pd.read_csv(os.path.join(FOLDER_WYNIKOW, f"{nazwa}_podsumowanie.csv"))
    tabela.insert(0, "eksperyment", opis)
    tabele.append(tabela)

zbiorcza = pd.concat(tabele, ignore_index=True)
zbiorcza.to_csv(os.path.join(FOLDER_WYNIKOW, "podsumowanie_zbiorcze.csv"), index=False)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
print(f"Wyniki po {EPOKI} epokach (srednia i odch. std. z n powtorzen CV):\n")
print(zbiorcza.to_string(index=False))

# Kryterium wyboru modelu: najwyzsza srednia acc_CV,
# przy remisie mniejsze odchylenie standardowe
ranking = zbiorcza.sort_values(["acc_mean", "acc_std"], ascending=[False, True])
najlepszy = ranking.iloc[0]
print("\nNajlepsza konfiguracja:")
print(f"  {najlepszy['eksperyment']} -> wariant {najlepszy['wariant']}")
print(f"  acc_CV = {najlepszy['acc_mean']:.4f} +/- {najlepszy['acc_std']:.4f}")
