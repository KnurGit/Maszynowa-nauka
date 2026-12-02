print("Wczytywanie bibliotek (moze potrwac kilkanascie sekund)...", flush=True)
from wspolne_cart import wczytaj_dane, przygotuj_podzialy, uruchom_eksperyment, zapisz_wszystko

# Eksperyment 4: wplyw minimalnej licznosci wezla potrzebnej do podzialu
# stale: gini, max_depth=None (brak), min_samples_leaf=1 (wartosc minimalna,
# zeby nie ograniczal tych samych podzialow co min_samples_split)
wartosci = [2, 5, 10, 20, 50, 100]
warianty = {str(m): dict(criterion="gini", max_depth=None, min_samples_leaf=1, min_samples_split=m)
            for m in wartosci}

X, y = wczytaj_dane()
splits = przygotuj_podzialy(X, y)

wyniki = uruchom_eksperyment(warianty, X, y, splits)
zapisz_wszystko(wyniki, "min_podzial", "Wplyw min_samples_split, gini, max_depth=brak",
                xlabel="min_samples_split")
