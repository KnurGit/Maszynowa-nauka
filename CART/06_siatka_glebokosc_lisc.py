print("Wczytywanie bibliotek (moze potrwac kilkanascie sekund)...", flush=True)
import os

import pandas as pd
import matplotlib.pyplot as plt
from wspolne_cart import (wczytaj_dane, przygotuj_podzialy, uruchom_eksperyment, wartosci_cv,
                          zapisz_drzewo, FOLDER_WYNIKOW)

# Eksperyment 6: siatka kryterium x max_depth x min_samples_leaf (schemat z tablicy):
# Acc_CV = f(glebokosc) z osobnymi krzywymi dla kazdej licznosci liscia, osobno dla gini i entropii.
# min_samples_split=2 (wartosc minimalna - nie ogranicza dodatkowo podzialow).
kryteria = ["gini", "entropy"]
glebokosci = [2, 3, 4, 5, 6, 7, 8]
liscie = [2, 3, 4, 5, 10, 20, 50]

warianty = {}
for k in kryteria:
    for lf in liscie:
        for d in glebokosci:
            warianty[f"{k}|{d}|{lf}"] = dict(criterion=k, max_depth=d, min_samples_leaf=lf,
                                             min_samples_split=2)

X, y = wczytaj_dane()
splits = przygotuj_podzialy(X, y)
wyniki = uruchom_eksperyment(warianty, X, y, splits)
os.makedirs(FOLDER_WYNIKOW, exist_ok=True)
wyniki.to_csv(os.path.join(FOLDER_WYNIKOW, "siatka_wyniki.csv"), index=False)

# Srednia i odchylenie std. z n powtorzen dla kazdej konfiguracji
cv = wartosci_cv(wyniki)
stat = cv.groupby("wariant", sort=False).agg(
    acc_mean=("acc", "mean"), acc_std=("acc", "std"),
    acc_train=("acc_train", "mean"), n_lisci=("n_lisci", "mean")).reset_index()
stat[["kryterium", "glebokosc", "lisc"]] = stat["wariant"].str.split("|", expand=True)
stat["glebokosc"] = stat["glebokosc"].astype(int)
stat["lisc"] = stat["lisc"].astype(int)
stat = stat.round(4)
stat.drop(columns="wariant").to_csv(os.path.join(FOLDER_WYNIKOW, "siatka_podsumowanie.csv"), index=False)

# Wykres jak na tablicy: dla kazdego kryterium Acc_CV(glebokosc), krzywa = min_samples_leaf;
# zakreslony najlepszy punkt danego kryterium
fig, osie = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
for ax, k in zip(osie, kryteria):
    s = stat[stat["kryterium"] == k]
    for lf in liscie:
        linia = s[s["lisc"] == lf].sort_values("glebokosc")
        ax.errorbar(linia["glebokosc"], linia["acc_mean"], yerr=linia["acc_std"],
                    marker="o", capsize=3, label=f"min_samples_leaf={lf}")
    best = s.loc[s["acc_mean"].idxmax()]
    ax.plot(best["glebokosc"], best["acc_mean"], "o", markersize=22, markerfacecolor="none",
            markeredgecolor="red", markeredgewidth=2)
    ax.annotate(f"max: {best['acc_mean']:.3f}\n(d={best['glebokosc']}, leaf={best['lisc']})",
                (best["glebokosc"], best["acc_mean"]), xytext=(10, 25), textcoords="offset points",
                color="red", fontsize=9)
    ax.set_title(f"Indeks: {k}")
    ax.set_xlabel("max_depth")
    ax.set_xticks(glebokosci)
    ax.grid(alpha=0.3)
osie[0].set_ylabel("srednia Acc_CV (+/- odch. std.)")
osie[1].legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(FOLDER_WYNIKOW, "siatka_acc_od_glebokosci.png"), dpi=150)
plt.close(fig)

# Wybor 3 najlepszych konfiguracji: najlepsza ogolnie, najlepsza z drugim kryterium
# (zeby bylo jedno drzewo gini i jedno entropy) oraz kolejna najlepsza
ranking = stat.sort_values(["acc_mean", "n_lisci"], ascending=[False, True]).reset_index(drop=True)
pierwsza = ranking.iloc[0]
druga = ranking[ranking["kryterium"] != pierwsza["kryterium"]].iloc[0]
trzecia = ranking[~ranking["wariant"].isin([pierwsza["wariant"], druga["wariant"]])].iloc[0]
najlepsze = pd.DataFrame([pierwsza, druga, trzecia]).reset_index(drop=True)

print("\nTop 10 konfiguracji:")
print(ranking[["kryterium", "glebokosc", "lisc", "acc_mean", "acc_std", "acc_train", "n_lisci"]]
      .head(10).to_string(index=False))

# Boxplot Acc_CV (n wartosci) dla wybranych konfiguracji
fig, ax = plt.subplots(figsize=(8, 5))
etykiety = [f"{r.kryterium}\nd={r.glebokosc}, leaf={r.lisc}" for r in najlepsze.itertuples()]
ax.boxplot([cv[cv["wariant"] == w]["acc"] for w in najlepsze["wariant"]])
ax.set_xticks(range(1, len(etykiety) + 1), etykiety)
ax.set_ylabel("Acc_CV")
ax.set_title("Najlepsze konfiguracje drzewa")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FOLDER_WYNIKOW, "siatka_boxplot_najlepsze.png"), dpi=150)
plt.close(fig)

# Drzewa wybranych konfiguracji uczone na WSZYSTKICH danych: rysunek + reguly
print("\nWybrane konfiguracje (drzewa na calym zbiorze):")
for i, r in enumerate(najlepsze.itertuples(), 1):
    parametry = dict(criterion=r.kryterium, max_depth=r.glebokosc, min_samples_leaf=r.lisc,
                     min_samples_split=2)
    tytul = (f"Drzewo {i}: {r.kryterium}, max_depth={r.glebokosc}, min_samples_leaf={r.lisc}"
             f"  (Acc_CV = {r.acc_mean:.3f} +/- {r.acc_std:.3f})")
    model = zapisz_drzewo(parametry, X, y, f"drzewo_top{i}", tytul)
    print(f"  {i}. {r.kryterium}, max_depth={r.glebokosc}, min_samples_leaf={r.lisc}: "
          f"Acc_CV = {r.acc_mean:.4f} +/- {r.acc_std:.4f}; na calym zbiorze: "
          f"glebokosc={model.get_depth()}, liscie={model.get_n_leaves()}")
najlepsze.drop(columns="wariant").to_csv(os.path.join(FOLDER_WYNIKOW, "siatka_najlepsze.csv"), index=False)
