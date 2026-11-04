print("Wczytywanie bibliotek (moze potrwac kilkanascie sekund)...", flush=True)
import numpy as np
from wspolne_svm import wczytaj_dane, przygotuj_podzialy, uruchom_eksperyment, zapisz_wszystko

# Eksperyment 3: wplyw parametru gamma dla jadra gaussowskiego
# stale: jadro rbf, C=1
# Na wykresach pokazujemy szerokosc jadra sigma: gamma = 1 / (2 sigma^2)  =>  sigma = 1 / sqrt(2 gamma)
wartosci_gamma = [0.01, 0.05, 0.2, 1, 2.5, 5, 10, 50, 100]
wartosci_sigma = [round(1 / np.sqrt(2 * g), 3) for g in wartosci_gamma]

warianty = {f"sigma={s}": dict(kernel="rbf", C=1, gamma=g)
            for g, s in zip(wartosci_gamma, wartosci_sigma)}

X, y = wczytaj_dane()
splits = przygotuj_podzialy(X, y)

wyniki = uruchom_eksperyment(warianty, X, y, splits)
zapisz_wszystko(wyniki, "wplyw_sigma", "Wplyw szerokosci jadra sigma, rbf, C=1",
                x=wartosci_sigma, xlabel="sigma  (gamma = 1 / (2 sigma^2))", log=True)
