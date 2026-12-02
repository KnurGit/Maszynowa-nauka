print("Wczytywanie bibliotek (moze potrwac kilkanascie sekund)...", flush=True)
from wspolne_cart import wczytaj_dane, przygotuj_podzialy, uruchom_eksperyment, zapisz_wszystko

# Eksperyment 2: wplyw maksymalnej glebokosci drzewa
# stale: gini, min_samples_leaf=1, min_samples_split=2; None = brak ograniczenia
wartosci = [2, 3, 4, 5, 6, 8, 10, None]
warianty = {("brak" if d is None else str(d)):
            dict(criterion="gini", max_depth=d, min_samples_leaf=1, min_samples_split=2)
            for d in wartosci}

X, y = wczytaj_dane()
splits = przygotuj_podzialy(X, y)

wyniki = uruchom_eksperyment(warianty, X, y, splits)
zapisz_wszystko(wyniki, "glebokosc", "Wplyw max_depth, gini", xlabel="max_depth")
