print("Wczytywanie bibliotek (moze potrwac kilkanascie sekund)...", flush=True)
from wspolne import wczytaj_dane, przygotuj_podzialy, uruchom_eksperyment, zapisz_wszystko

# Eksperyment 3: porownanie architektur
# stala funkcja aktywacji relu, staly algorytm optymalizacji adam
# jedna warstwa ukryta: (10), (20), (50); dwie warstwy: (20, 10), (20, 20)
warianty = {
    "(10)":     dict(hidden_layer_sizes=(10,), activation="relu", solver="adam"),
    "(20)":     dict(hidden_layer_sizes=(20,), activation="relu", solver="adam"),
    "(50)":     dict(hidden_layer_sizes=(50,), activation="relu", solver="adam"),
    "(20, 10)": dict(hidden_layer_sizes=(20, 10), activation="relu", solver="adam"),
    "(20, 20)": dict(hidden_layer_sizes=(20, 20), activation="relu", solver="adam"),
}

X, y = wczytaj_dane()
splits = przygotuj_podzialy(X, y)

wyniki = uruchom_eksperyment(warianty, X, y, splits)
zapisz_wszystko(wyniki, "architektury", "Architektury, relu, adam")
