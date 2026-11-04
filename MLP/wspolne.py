import os
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

PLIK = "G2_S12__b03_diabetic_retinopathy__v01.csv"
FOLDER_WYNIKOW = "wyniki"

# Parametry protokolu oceny - ustalone przed rozpoczeciem badan
K = 5                # liczba foldow
N = 10               # liczba powtorzen walidacji krzyzowej
EPOKI = 500          # liczba epok uczenia kazdej sieci (przy 200 krzywe jeszcze rosly)
SEED_PODZIALOW = 42  # ziarno losowania podzialow

# Parametry stale we wszystkich eksperymentach (wartosci domyslne sklearn)
STALE = dict(
    batch_size="auto",          # min(200, N_train)
    learning_rate_init=0.001,
    alpha=0.0001,
    shuffle=True,
)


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
    """warianty: slownik {nazwa wariantu: parametry MLPClassifier}.
    Zwraca tabele z metrykami dla kazdego podzialu, wariantu i epoki."""
    classes = np.unique(y)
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
        X_train = scaler.transform(X_train)
        X_val = scaler.transform(X_val)

        # 4. Nowa siec dla kazdego wariantu, to samo ziarno w danym podziale
        for nazwa, parametry in warianty.items():
            model = MLPClassifier(**{**STALE, **parametry}, random_state=split_id)
            czas = 0.0

            for epoch in range(EPOKI):
                start = time.perf_counter()
                if epoch == 0:
                    model.partial_fit(X_train, y_train, classes=classes)
                else:
                    model.partial_fit(X_train, y_train)
                czas += time.perf_counter() - start

                y_pred = model.predict(X_val)
                wiersze.append({
                    "wariant": nazwa,
                    "powtorzenie": powtorzenie,
                    "fold": fold,
                    "epoka": epoch + 1,
                    "acc": accuracy_score(y_val, y_pred),
                    "bacc": balanced_accuracy_score(y_val, y_pred),
                    "f1": f1_score(y_val, y_pred, average="macro"),
                    # dokladnosc na czesci uczacej - do oceny przetrenowania
                    "acc_train": accuracy_score(y_train, model.predict(X_train)),
                    "czas_s": czas,
                })

    return pd.DataFrame(wiersze)


def accuracy_cv(wyniki, metryka="acc"):
    # Wartosc w jednym powtorzeniu = srednia z k foldow
    return (wyniki.groupby(["wariant", "powtorzenie", "epoka"], sort=False)[metryka]
            .mean().reset_index())


def wykres_epok(wyniki, metryka, tytul, plik):
    """Srednia i odchylenie standardowe metryki_CV (z n powtorzen) wzgledem epoki."""
    cv = accuracy_cv(wyniki, metryka)
    stat = cv.groupby(["wariant", "epoka"], sort=False)[metryka].agg(["mean", "std"]).reset_index()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    for nazwa in wyniki["wariant"].unique():
        s = stat[stat["wariant"] == nazwa]
        ax1.plot(s["epoka"], s["mean"], label=nazwa)
        ax1.fill_between(s["epoka"], s["mean"] - s["std"], s["mean"] + s["std"], alpha=0.2)
        ax2.plot(s["epoka"], s["std"], label=nazwa)

    ax1.set_ylabel(f"srednia {metryka}_CV")
    ax1.set_title(tytul)
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax2.set_ylabel(f"odch. std. {metryka}_CV")
    ax2.set_xlabel("epoka")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plik, dpi=150)
    plt.close(fig)


def boxplot(wyniki, metryka, tytul, plik):
    """Boxplot metryki_CV po ostatniej epoce - n wartosci na wariant."""
    cv = accuracy_cv(wyniki, metryka)
    cv = cv[cv["epoka"] == EPOKI]
    nazwy = list(wyniki["wariant"].unique())
    dane = [cv[cv["wariant"] == n][metryka] for n in nazwy]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(dane)
    ax.set_xticks(range(1, len(nazwy) + 1), nazwy)
    ax.set_ylabel(f"{metryka}_CV po {EPOKI} epokach")
    ax.set_title(tytul)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plik, dpi=150)
    plt.close(fig)


def tabela_podsumowania(wyniki):
    """Srednia i odchylenie std. (z n powtorzen) po ostatniej epoce."""
    ostatnia = wyniki[wyniki["epoka"] == EPOKI]
    cv = (ostatnia.groupby(["wariant", "powtorzenie"], sort=False)
          [["acc", "bacc", "f1", "acc_train", "czas_s"]].mean().reset_index())
    tabela = cv.groupby("wariant", sort=False).agg(
        acc_mean=("acc", "mean"), acc_std=("acc", "std"),
        bacc_mean=("bacc", "mean"), bacc_std=("bacc", "std"),
        f1_mean=("f1", "mean"), f1_std=("f1", "std"),
        acc_train_mean=("acc_train", "mean"),
        czas_s_mean=("czas_s", "mean"),
    )
    return tabela.round(4)


def zapisz_wszystko(wyniki, nazwa_eksperymentu, tytul):
    os.makedirs(FOLDER_WYNIKOW, exist_ok=True)
    sciezka = os.path.join(FOLDER_WYNIKOW, nazwa_eksperymentu)

    wyniki.to_csv(f"{sciezka}_wyniki.csv", index=False)
    for metryka in ["acc", "bacc", "f1"]:
        wykres_epok(wyniki, metryka, tytul, f"{sciezka}_epoki_{metryka}.png")
        boxplot(wyniki, metryka, tytul, f"{sciezka}_boxplot_{metryka}.png")

    tabela = tabela_podsumowania(wyniki)
    tabela.to_csv(f"{sciezka}_podsumowanie.csv")
    print("\nPodsumowanie (po ostatniej epoce):")
    print(tabela)
