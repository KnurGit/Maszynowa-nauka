import os
import time

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

# Sciezki liczone od folderu tego pliku - skrypty dzialaja niezaleznie od katalogu startowego
FOLDER = os.path.dirname(os.path.abspath(__file__))
PLIK = os.path.join(FOLDER, "..", "G2_S12__b03_diabetic_retinopathy__v01.csv")
FOLDER_WYNIKOW = os.path.join(FOLDER, "wyniki")

# Parametry protokolu oceny - ustalone przed rozpoczeciem badan (jak w lab. 1 i 2)
K = 5                # liczba foldow
N = 10               # liczba powtorzen walidacji krzyzowej
SEED_PODZIALOW = 42  # ziarno losowania podzialow

# Parametry stale we wszystkich eksperymentach
STALE = dict(random_state=42)


def wczytaj_dane():
    # Zwracamy DataFrame, zeby drzewo znalo nazwy cech (czytelne reguly)
    df = pd.read_csv(PLIK)
    X = df.drop(columns="target")
    y = df["target"]
    return X, y


def przygotuj_podzialy(X, y):
    # Indeksy wszystkich n*k podzialow generujemy jeden raz
    cv = RepeatedStratifiedKFold(n_splits=K, n_repeats=N, random_state=SEED_PODZIALOW)
    return list(cv.split(X, y))


def uruchom_eksperyment(warianty, X, y, splits):
    """warianty: slownik {nazwa wariantu: parametry DecisionTreeClassifier}.
    Zwraca tabele z wynikami dla kazdego podzialu i wariantu."""
    wiersze = []

    for split_id, (train_idx, val_idx) in enumerate(splits):
        powtorzenie = split_id // K
        fold = split_id % K
        if fold == 0:
            print(f"Powtorzenie {powtorzenie + 1}/{N}", flush=True)

        # 1. Dane uczace i walidacyjne. Standaryzacja nie jest potrzebna (drzewo dzieli
        #    wedlug progow na pojedynczych cechach), a cech nominalnych w zbiorze nie ma.
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        # 4. Nowe drzewo dla kazdego wariantu
        for nazwa, parametry in warianty.items():
            model = DecisionTreeClassifier(**{**STALE, **parametry})
            start = time.perf_counter()
            model.fit(X_train, y_train)
            czas = time.perf_counter() - start

            y_pred = model.predict(X_val)
            wiersze.append({
                "wariant": nazwa,
                "powtorzenie": powtorzenie,
                "fold": fold,
                "acc": accuracy_score(y_val, y_pred),
                "bacc": balanced_accuracy_score(y_val, y_pred),
                "f1": f1_score(y_val, y_pred, average="macro"),
                # dokladnosc na czesci uczacej - do oceny przetrenowania
                "acc_train": accuracy_score(y_train, model.predict(X_train)),
                "n_lisci": model.get_n_leaves(),
                "glebokosc": model.get_depth(),
                "czas_s": czas,
            })

    return pd.DataFrame(wiersze)


def wartosci_cv(wyniki):
    # Wartosc w jednym powtorzeniu = srednia z k foldow
    kolumny = ["acc", "bacc", "f1", "acc_train", "n_lisci", "glebokosc", "czas_s"]
    return wyniki.groupby(["wariant", "powtorzenie"], sort=False)[kolumny].mean().reset_index()


def wykres_srednia_std(wyniki, metryka, tytul, plik, xlabel="wariant"):
    """Srednia i odchylenie standardowe metryki_CV (z n powtorzen) dla kolejnych wariantow."""
    cv = wartosci_cv(wyniki)
    stat = cv.groupby("wariant", sort=False).agg(["mean", "std"])
    nazwy = list(stat.index)
    pozycje = list(range(len(nazwy)))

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
    ax2.set_xticks(pozycje, nazwy)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plik, dpi=150)
    plt.close(fig)


def boxplot(wyniki, metryka, tytul, plik, xlabel="wariant"):
    """Boxplot metryki_CV - n wartosci na wariant."""
    cv = wartosci_cv(wyniki)
    nazwy = list(cv["wariant"].unique())
    dane = [cv[cv["wariant"] == n][metryka] for n in nazwy]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.boxplot(dane)
    ax.set_xticks(range(1, len(nazwy) + 1), nazwy)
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
        n_lisci_mean=("n_lisci", "mean"),
        glebokosc_mean=("glebokosc", "mean"),
        czas_s_mean=("czas_s", "mean"),
    )
    return tabela.round(4)


NAZWY_KLAS = ["0 (brak)", "1 (retinopatia)"]


def nazwy_cech(X):
    # kolumna "exudate3.1" ma w pliku zdublowana nazwe - to w rzeczywistosci cecha exudate4
    return [("exudate4" if c == "exudate3.1" else c) for c in X.columns]


def reguly(model, nazwy):
    """Reguly jezeli-to: jedna regula na kazdy lisc (sciezka od korzenia do liscia).
    Warunki na tej samej cesze laczymy w jeden przedzial: dolny_prog < cecha <= gorny_prog."""
    drzewo = model.tree_
    wynik = []

    def idz(wezel, przedzialy):
        if drzewo.children_left[wezel] == -1:  # lisc
            liczby = drzewo.value[wezel][0]
            udzialy = liczby / liczby.sum()  # w nowym sklearn value to juz udzialy
            klasa = int(udzialy.argmax())
            warunki = []
            for cecha, (dol, gora) in przedzialy.items():
                if dol is not None and gora is not None:
                    warunki.append(f"{dol:.3f} < {cecha} <= {gora:.3f}")
                elif gora is not None:
                    warunki.append(f"{cecha} <= {gora:.3f}")
                else:
                    warunki.append(f"{cecha} > {dol:.3f}")
            wynik.append({
                "warunki": warunki,
                "klasa": klasa,
                "pewnosc": udzialy[klasa],
                "n": int(drzewo.n_node_samples[wezel]),
            })
            return
        cecha = nazwy[drzewo.feature[wezel]]
        prog = drzewo.threshold[wezel]
        dol, gora = przedzialy.get(cecha, (None, None))
        # lewa galaz: cecha <= prog (zaostrza gorna granice), prawa: cecha > prog (dolna)
        idz(drzewo.children_left[wezel], {**przedzialy, cecha: (dol, prog if gora is None else min(gora, prog))})
        idz(drzewo.children_right[wezel], {**przedzialy, cecha: (prog if dol is None else max(dol, prog), gora)})

    idz(0, {})
    return sorted(wynik, key=lambda r: -r["n"])


def zapisz_drzewo(parametry, X, y, przedrostek, tytul=""):
    """Uczy drzewo o podanych parametrach na WSZYSTKICH danych, zapisuje rysunek (png),
    export_text i reguly jezeli-to. Zwraca nauczony model."""
    os.makedirs(FOLDER_WYNIKOW, exist_ok=True)
    sciezka = os.path.join(FOLDER_WYNIKOW, przedrostek)
    model = DecisionTreeClassifier(**{**STALE, **parametry})
    model.fit(X, y)
    nazwy = nazwy_cech(X)

    with open(f"{sciezka}_export_text.txt", "w", encoding="utf-8") as f:
        f.write(export_text(model, feature_names=nazwy, show_weights=True))

    fig, ax = plt.subplots(figsize=(26, 12))
    plot_tree(model, feature_names=nazwy, class_names=NAZWY_KLAS, filled=True,
              rounded=True, impurity=False, proportion=True, fontsize=7, ax=ax)
    if tytul:
        ax.set_title(tytul, fontsize=16)
    fig.tight_layout()
    fig.savefig(f"{sciezka}.png", dpi=150)
    plt.close(fig)

    with open(f"{sciezka}_reguly.txt", "w", encoding="utf-8") as f:
        for i, r in enumerate(reguly(model, nazwy), 1):
            f.write(f"R{i}: JEZELI {' ORAZ '.join(r['warunki'])} TO klasa {r['klasa']} "
                    f"(rekordow: {r['n']}, pewnosc: {100 * r['pewnosc']:.0f}%)\n")
    return model


def zapisz_wszystko(wyniki, nazwa_eksperymentu, tytul, xlabel="wariant"):
    os.makedirs(FOLDER_WYNIKOW, exist_ok=True)
    sciezka = os.path.join(FOLDER_WYNIKOW, nazwa_eksperymentu)

    wyniki.to_csv(f"{sciezka}_wyniki.csv", index=False)
    for metryka in ["acc", "bacc", "f1", "n_lisci"]:
        wykres_srednia_std(wyniki, metryka, tytul, f"{sciezka}_{metryka}.png", xlabel)
        boxplot(wyniki, metryka, tytul, f"{sciezka}_boxplot_{metryka}.png", xlabel)

    tabela = tabela_podsumowania(wyniki)
    tabela.to_csv(f"{sciezka}_podsumowanie.csv")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    print("\nPodsumowanie:")
    print(tabela)
