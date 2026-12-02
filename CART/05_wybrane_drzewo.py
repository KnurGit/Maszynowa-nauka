print("Wczytywanie bibliotek (moze potrwac kilkanascie sekund)...", flush=True)
import os

import pandas as pd
from wspolne_cart import (wczytaj_dane, przygotuj_podzialy, uruchom_eksperyment, zapisz_wszystko,
                          tabela_podsumowania, zapisz_drzewo, FOLDER_WYNIKOW)


def najlepsza_wartosc(nazwa_eksperymentu):
    """Wariant o najwyzszej sredniej acc_CV z podsumowania eksperymentu."""
    tabela = pd.read_csv(os.path.join(FOLDER_WYNIKOW, f"{nazwa_eksperymentu}_podsumowanie.csv"),
                         index_col="wariant", dtype={"wariant": str})
    return tabela["acc_mean"].idxmax()


def jako_liczba(tekst):
    return None if tekst == "brak" else int(tekst)


# 1. Najlepsze wartosci kazdego parametru z eksperymentow 1-4
kryterium = najlepsza_wartosc("kryterium")
glebokosc = jako_liczba(najlepsza_wartosc("glebokosc"))
lisc = jako_liczba(najlepsza_wartosc("min_lisc"))
podzial = jako_liczba(najlepsza_wartosc("min_podzial"))
print(f"Najlepsze wartosci z eksp. 1-4: criterion={kryterium}, max_depth={glebokosc}, "
      f"min_samples_leaf={lisc}, min_samples_split={podzial}")

# 2. Parametry badano pojedynczo, wiec ich polaczenie trzeba ocenic ta sama CV.
#    Porownujemy polaczenie z wariantami, w ktorych dziala tylko jedno ograniczenie.
warianty = {
    "polaczone": dict(criterion=kryterium, max_depth=glebokosc,
                      min_samples_leaf=lisc, min_samples_split=podzial),
    f"tylko depth={glebokosc}": dict(criterion=kryterium, max_depth=glebokosc),
    f"tylko leaf={lisc}": dict(criterion=kryterium, min_samples_leaf=lisc),
    f"tylko split={podzial}": dict(criterion=kryterium, min_samples_split=podzial),
}

X, y = wczytaj_dane()
splits = przygotuj_podzialy(X, y)
wyniki = uruchom_eksperyment(warianty, X, y, splits)
zapisz_wszystko(wyniki, "wybor", "Polaczenie najlepszych wartosci, " + kryterium)

# Kryterium wyboru: najwyzsza srednia acc_CV; przy roznicy < 1 std wybieramy drzewo z mniejsza liczba lisci
tabela = tabela_podsumowania(wyniki)
najlepszy = tabela["acc_mean"].idxmax()
remis = tabela[tabela["acc_mean"] >= tabela.loc[najlepszy, "acc_mean"] - tabela.loc[najlepszy, "acc_std"]]
wybrany = remis["n_lisci_mean"].idxmin()
parametry = warianty[wybrany]
print(f"\nWybrany wariant: {wybrany} -> {parametry}")

# 3. Wybrane drzewo uczymy ponownie na WSZYSTKICH danych (nie wybieramy drzewa z najlepszego foldu);
#    zapisujemy rysunek drzewo.png, drzewo_export_text.txt i drzewo_reguly.txt
model = zapisz_drzewo(parametry, X, y, "drzewo")
print(f"Drzewo na calym zbiorze: glebokosc={model.get_depth()}, liscie={model.get_n_leaves()}")
