print("Wczytywanie bibliotek (moze potrwac kilkanascie sekund)...", flush=True)
from wspolne_cart import wczytaj_dane, przygotuj_podzialy, uruchom_eksperyment, zapisz_wszystko

# Eksperyment 3: wplyw minimalnej licznosci liscia
# stale: gini, max_depth=None (brak), min_samples_split=2 (wartosc minimalna,
# zeby nie ograniczal tych samych podzialow co min_samples_leaf)
wartosci = [1, 2, 5, 10, 20, 50]
warianty = {str(m): dict(criterion="gini", max_depth=None, min_samples_leaf=m, min_samples_split=2)
            for m in wartosci}

X, y = wczytaj_dane()
splits = przygotuj_podzialy(X, y)

wyniki = uruchom_eksperyment(warianty, X, y, splits)
zapisz_wszystko(wyniki, "min_lisc", "Wplyw min_samples_leaf, gini, max_depth=brak",
                xlabel="min_samples_leaf")
