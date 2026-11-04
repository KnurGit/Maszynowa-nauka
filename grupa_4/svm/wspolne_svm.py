import os
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

# Sciezki liczone od folderu tego pliku - skrypty dzialaja niezaleznie od katalogu startowego
FOLDER = os.path.dirname(os.path.abspath(__file__))
PLIK = os.path.join(FOLDER, "..", "G2_S12__b03_diabetic_retinopathy__v01.csv")
FOLDER_WYNIKOW = os.path.join(FOLDER, "wyniki")

# Parametry protokolu oceny - ustalone przed rozpoczeciem badan (jak w lab. 1)
K = 5                # liczba foldow
N = 10               # liczba powtorzen walidacji krzyzowej
SEED_PODZIALOW = 42  # ziarno losowania podzialow

# Parametry stale we wszystkich eksperymentach
STALE = dict(cache_size=200)


def wczytaj_dane():
    df = pd.read_csv(PLIK)
    X = df.drop(columns="target").to_numpy()
    y = df["target"].to_numpy()
    return X, y


def przygotuj_podzialy(X, y):
    # Indeksy wszystkich n*k podzialow generujemy jeden raz
    cv = RepeatedStratifiedKFold(n_splits=K, n_repeats=N, random_state=SEED_PODZIALOW)
    return list(cv.split(X, y))


def uruchom_eksperyment(warianty, X, y, splits):
    """warianty: slownik {nazwa wariantu: parametry SVC}.
    Opcjonalny klucz "standaryzacja": False oznacza uczenie na surowych danych.
    Zwraca tabele z wynikami dla kazdego podzialu i wariantu."""
    wiersze = []

    for split_id, (train_idx, val_idx) in enumerate(splits):
        powtorzenie = split_id // K
        fold = split_id % K
        if fold == 0:
            print(f"Powtorzenie {powtorzenie + 1}/{N}", flush=True)

        # 1. Surowe dane uczace i walidacyjne
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # 2-3. Standaryzacja dopasowana tylko do czesci uczacej
        scaler = StandardScaler()
        scaler.fit(X_train)
        X_train_scaled = scaler.transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        # 4. Nowy model dla kazdego wariantu
        for nazwa, parametry in warianty.items():
            parametry = dict(parametry)
            if parametry.pop("standaryzacja", True):
                Xu, Xw = X_train_scaled, X_val_scaled
            else:
                Xu, Xw = X_train, X_val

            model = SVC(**{**STALE, **parametry})
            start = time.perf_counter()
            model.fit(Xu, y_train)
            czas = time.perf_counter() - start

            y_pred = model.predict(Xw)
            wiersze.append({
                "wariant": nazwa,
                "powtorzenie": powtorzenie,
                "fold": fold,
                "acc": accuracy_score(y_val, y_pred),
                "bacc": balanced_accuracy_score(y_val, y_pred),
                "f1": f1_score(y_val, y_pred, average="macro"),
                # dokladnosc na czesci uczacej - do oceny przetrenowania
                "acc_train": accuracy_score(y_train, model.predict(Xu)),
                "n_sv": len(model.support_),
                "czas_s": czas,
            })

    return pd.DataFrame(wiersze)


def wartosci_cv(wyniki):
    # Wartosc w jednym powtorzeniu = srednia z k foldow
    kolumny = ["acc", "bacc", "f1", "acc_train", "n_sv", "czas_s"]
    return wyniki.groupby(["wariant", "powtorzenie"], sort=False)[kolumny].mean().reset_index()


def wykres_srednia_std(wyniki, metryka, tytul, plik, x=None, xlabel="wariant", log=False):
    """Srednia i odchylenie standardowe metryki_CV (z n powtorzen) dla kolejnych wariantow.
    x - wartosci liczbowe parametru (np. C); bez x warianty sa rozstawione rowno."""
    cv = wartosci_cv(wyniki)
    stat = cv.groupby("wariant", sort=False).agg(["mean", "std"])
    nazwy = list(stat.index)
    pozycje = x if x is not None else list(range(len(nazwy)))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    ax1.errorbar(pozycje, stat[(metryka, "mean")], yerr=stat[(metryka, "std")],
                 marker="o", capsize=4, label=f"{metryka}_CV (walidacja)")
    if metryka == "acc":
        ax1.plot(pozycje, stat[("acc_train", "mean")], "s--", alpha=0.7, label="acc (czesc uczaca)")
        ax1.legend()
    ax1.set_ylabel(f"srednia {metryka}_CV")
    ax1.set_title(tytul)
    ax1.grid(alpha=0.3)

    ax2.plot(pozycje, stat[(metryka, "std")], marker="o")
    ax2.set_ylabel(f"odch. std. {metryka}_CV")
    ax2.set_xlabel(xlabel)
    ax2.grid(alpha=0.3)

    if log:
        ax2.set_xscale("log")
    if x is None:
        ax2.set_xticks(pozycje, nazwy)
    else:
        ax2.set_xticks(pozycje, [str(v) for v in x])
    fig.tight_layout()
    fig.savefig(plik, dpi=150)
    plt.close(fig)


def boxplot(wyniki, metryka, tytul, plik, x=None, xlabel="wariant"):
    """Boxplot metryki_CV - n wartosci na wariant.
    x - wartosci liczbowe parametru, uzyte jako krotkie etykiety osi."""
    cv = wartosci_cv(wyniki)
    nazwy = list(cv["wariant"].unique())
    dane = [cv[cv["wariant"] == n][metryka] for n in nazwy]
    etykiety = [str(v) for v in x] if x is not None else nazwy

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.boxplot(dane)
    ax.set_xticks(range(1, len(nazwy) + 1), etykiety)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f"{metryka}_CV")
    ax.set_title(tytul)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plik, dpi=150)
    plt.close(fig)


def tabela_podsumowania(wyniki):
    """Srednia i odchylenie std. (z n powtorzen) dla kazdego wariantu."""
    cv = wartosci_cv(wyniki)
    tabela = cv.groupby("wariant", sort=False).agg(
        acc_mean=("acc", "mean"), acc_std=("acc", "std"),
        bacc_mean=("bacc", "mean"), bacc_std=("bacc", "std"),
        f1_mean=("f1", "mean"), f1_std=("f1", "std"),
        acc_train_mean=("acc_train", "mean"),
        n_sv_mean=("n_sv", "mean"), n_sv_std=("n_sv", "std"),
        czas_s_mean=("czas_s", "mean"),
    )
    return tabela.round(4)


def zapisz_wszystko(wyniki, nazwa_eksperymentu, tytul, x=None, xlabel="wariant", log=False):
    os.makedirs(FOLDER_WYNIKOW, exist_ok=True)
    sciezka = os.path.join(FOLDER_WYNIKOW, nazwa_eksperymentu)

    wyniki.to_csv(f"{sciezka}_wyniki.csv", index=False)
    for metryka in ["acc", "bacc", "f1", "n_sv"]:
        wykres_srednia_std(wyniki, metryka, tytul, f"{sciezka}_{metryka}.png", x, xlabel, log)
        boxplot(wyniki, metryka, tytul, f"{sciezka}_boxplot_{metryka}.png", x, xlabel)

    tabela = tabela_podsumowania(wyniki)
    tabela.to_csv(f"{sciezka}_podsumowanie.csv")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    print("\nPodsumowanie:")
    print(tabela)
