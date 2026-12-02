print("Wczytywanie bibliotek (moze potrwac kilkanascie sekund)...", flush=True)
from wspolne_cart import wczytaj_dane, przygotuj_podzialy, uruchom_eksperyment, zapisz_wszystko

# Eksperyment 1: porownanie kryterium podzialu
# stale: max_depth=5, min_samples_leaf=1, min_samples_split=2
warianty = {
    "gini":    dict(criterion="gini", max_depth=5, min_samples_leaf=1, min_samples_split=2),
    "entropy": dict(criterion="entropy", max_depth=5, min_samples_leaf=1, min_samples_split=2),
}

X, y = wczytaj_dane()
splits = przygotuj_podzialy(X, y)

wyniki = uruchom_eksperyment(warianty, X, y, splits)
zapisz_wszystko(wyniki, "kryterium", "Kryterium podzialu, max_depth=5", xlabel="criterion")
