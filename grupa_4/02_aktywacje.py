print("Wczytywanie bibliotek (moze potrwac kilkanascie sekund)...", flush=True)
from wspolne import wczytaj_dane, przygotuj_podzialy, uruchom_eksperyment, zapisz_wszystko

# Eksperyment 1: porownanie funkcji aktywacji
# stala architektura (20, 10), staly algorytm optymalizacji adam
warianty = {
    "identity": dict(hidden_layer_sizes=(20, 10), activation="identity", solver="adam"),
    "logistic": dict(hidden_layer_sizes=(20, 10), activation="logistic", solver="adam"),
    "tanh":     dict(hidden_layer_sizes=(20, 10), activation="tanh", solver="adam"),
    "relu":     dict(hidden_layer_sizes=(20, 10), activation="relu", solver="adam"),
}

X, y = wczytaj_dane()
splits = przygotuj_podzialy(X, y)

wyniki = uruchom_eksperyment(warianty, X, y, splits)
zapisz_wszystko(wyniki, "aktywacje", "Funkcje aktywacji, (20, 10), adam")
