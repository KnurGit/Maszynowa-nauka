print("Wczytywanie bibliotek (moze potrwac kilkanascie sekund)...", flush=True)
from wspolne_svm import wczytaj_dane, przygotuj_podzialy, uruchom_eksperyment, zapisz_wszystko

# Eksperyment 0: wplyw skalowania cech
# ten sam model rbf uczony na danych surowych i standaryzowanych
# Uwaga: poly d=3 na surowych danych nie nauczyl sie w ciagu 5 minut (jeden model),
# bo wartosci jadra (0.05*<x,x'> + 1)^3 siegaja ~10^11 - dlatego pominiety
warianty = {
    "rbf surowe":   dict(kernel="rbf", C=1, gamma=0.05, standaryzacja=False),
    "rbf standar.": dict(kernel="rbf", C=1, gamma=0.05, standaryzacja=True),
}

X, y = wczytaj_dane()
splits = przygotuj_podzialy(X, y)

wyniki = uruchom_eksperyment(warianty, X, y, splits)
zapisz_wszystko(wyniki, "skalowanie", "Wplyw skalowania cech, C=1, gamma=0.05")
