print("Wczytywanie bibliotek (moze potrwac kilkanascie sekund)...", flush=True)
from wspolne_svm import wczytaj_dane, przygotuj_podzialy, uruchom_eksperyment, zapisz_wszystko

# Eksperyment 2: wplyw parametru C
# stale: jadro rbf, gamma=0.05
wartosci_C = [0.1, 1, 10, 100, 1000, 10000, 100000]
warianty = {f"C={C}": dict(kernel="rbf", C=C, gamma=0.05) for C in wartosci_C}

X, y = wczytaj_dane()
splits = przygotuj_podzialy(X, y)

wyniki = uruchom_eksperyment(warianty, X, y, splits)
zapisz_wszystko(wyniki, "wplyw_C", "Wplyw C, rbf, gamma=0.05", x=wartosci_C, xlabel="C", log=True)
