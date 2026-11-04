print("Wczytywanie bibliotek (moze potrwac kilkanascie sekund)...", flush=True)
from wspolne_svm import wczytaj_dane, przygotuj_podzialy, uruchom_eksperyment, zapisz_wszystko

# Eksperyment 1: porownanie funkcji jadra przy ustalonych parametrach
# stale: C=1, gamma=0.05 (poly i rbf), coef0=1 (poly); jadro liniowe jako odniesienie
warianty = {
    "linear":   dict(kernel="linear", C=1),
    "poly d=2": dict(kernel="poly", C=1, degree=2, gamma=0.05, coef0=1),
    "poly d=3": dict(kernel="poly", C=1, degree=3, gamma=0.05, coef0=1),
    "rbf":      dict(kernel="rbf", C=1, gamma=0.05),
}

X, y = wczytaj_dane()
splits = przygotuj_podzialy(X, y)

wyniki = uruchom_eksperyment(warianty, X, y, splits)
zapisz_wszystko(wyniki, "jadra", "Funkcje jadra, C=1, gamma=0.05, coef0=1")
