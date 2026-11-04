print("Wczytywanie bibliotek (moze potrwac kilkanascie sekund)...", flush=True)
from wspolne import wczytaj_dane, przygotuj_podzialy, uruchom_eksperyment, zapisz_wszystko

# Eksperyment 2: porownanie algorytmow optymalizacji
# stala architektura (20, 10), stala funkcja aktywacji relu
# lbfgs pominiety - nie obsluguje partial_fit (brak krzywych po epokach)
warianty = {
    "adam": dict(hidden_layer_sizes=(20, 10), activation="relu", solver="adam"),
    # sgd z domyslnym momentum Nesterova (momentum=0.9)
    "sgd_momentum": dict(hidden_layer_sizes=(20, 10), activation="relu", solver="sgd",
                         momentum=0.9, nesterovs_momentum=True),
    # podstawowy sgd bez momentum
    "sgd": dict(hidden_layer_sizes=(20, 10), activation="relu", solver="sgd",
                momentum=0.0, nesterovs_momentum=False),
}

X, y = wczytaj_dane()
splits = przygotuj_podzialy(X, y)

wyniki = uruchom_eksperyment(warianty, X, y, splits)
zapisz_wszystko(wyniki, "optymalizatory", "Algorytmy optymalizacji, (20, 10), relu")
