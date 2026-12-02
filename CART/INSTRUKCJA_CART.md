# Laboratorium 3 – drzewo decyzyjne CART (notatki robocze)

Źródło: `laboratorium_3_cart.pdf`. Dane: te same co w lab. 1 i 2, czyli `../G2_S12__b03_diabetic_retinopathy__v01.csv`.
**Zadania dodatkowego (niezależny zbiór testowy) nie robimy**; zostajemy przy powtarzanej CV (ocena porównawcza).
Wyniki trafiają do wspólnego raportu `../raport.tex` jako `\part{Laboratorium 3: ...}`.

## Cel
Zbadać zdolność uogólniania drzewa CART (`DecisionTreeClassifier`) oraz wpływ kryterium podziału i parametrów ograniczających rozrost drzewa. Na końcu: wybrane drzewo nauczone na **wszystkich** danych, jego rysunek i reguły jeżeli–to.

## Różnice względem lab. 1–2
- **Brak standaryzacji.** Drzewo dzieli według progów na pojedynczych cechach, więc jest niewrażliwe na skalę (monotoniczne przekształcenie cechy nie zmienia podziałów). Instrukcja: „standaryzacja nie jest wymagana”.
- **Cechy nominalne:** z opisu zbioru (Debrecen) wynika, że nie ma cech nominalnych zakodowanych liczbami. 3 cechy binarne (0/1) + 16 ilościowych, więc `indeksy_nominalne = []` i kodowanie zbędne.
- Nowe wielkości do analizy: **liczba liści** (`get_n_leaves()`) i **głębokość** (`get_depth()`), czyli miary złożoności drzewa (odpowiednik liczby SV w SVM).
- Na końcu: drzewo na całym zbiorze, `plot_tree` + reguły z `export_text` przełożone na „JEŻELI … TO …”. **Nie** wybieramy drzewa z najlepszego foldu.

## Protokół (jak w lab. 1–2)
- `RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)`, czyli 50 podziałów generowanych raz.
- Dla każdego podziału i konfiguracji nowe drzewo, `fit` na części uczącej, ocena na walidacyjnej.
- `random_state=42` drzewa stały we wszystkich konfiguracjach i foldach (jak w przykładzie z instrukcji; losowość w sklearn dotyczy tylko kolejności cech przy remisach).
- Zapisujemy: acc (główne), balanced acc, macro F1, acc_train, liczba liści, głębokość, czas.

## Eksperymenty (wartości ustalone PRZED oceną)
| # | Badanie | Zmieniane | Stałe |
|---|---|---|---|
| 1 | Kryterium | gini, entropy | max_depth=5, min_samples_leaf=1, min_samples_split=2 |
| 2 | Głębokość | max_depth ∈ {2, 3, 4, 5, 6, 8, 10, brak} | gini, leaf=1, split=2 |
| 3 | Min. liczność liścia | min_samples_leaf ∈ {1, 2, 5, 10, 20, 50} | gini, max_depth=brak, split=2 |
| 4 | Min. liczność węzła do podziału | min_samples_split ∈ {2, 5, 10, 20, 50, 100} | gini, max_depth=brak, leaf=1 |
| 5 | Wybrane drzewo | najlepsze wartości z eksp. 1–4 razem (ocena CV) + drzewo na całym zbiorze | – |

- Eksp. 1 przy `max_depth=5`, bo przy nieograniczonym drzewie oba kryteria dają drzewa „do czystych liści” i różnica się zaciera.
- Eksp. 3 i 4 przy `max_depth=None`, żeby badany parametr był jedynym ograniczeniem.
- **Interakcja leaf ↔ split (uwaga z instrukcji):** podział węzła wymaga ≥ `min_samples_split` rekordów **i** dwóch liści po ≥ `min_samples_leaf`. Węzeł z n < 2·leaf i tak nie zostanie podzielony, więc `min_samples_split ≤ 2·min_samples_leaf` nic nie wnosi. Dlatego badając jeden parametr, drugi trzymamy na wartości minimalnej (leaf=1, split=2).

## Teoria do raportu
- CART: binarne podziały „cecha ≤ próg”, zachłanny wybór podziału maksymalizującego spadek nieczystości.
- Gini: G = 1 − Σ p_k²; entropia: H = −Σ p_k log₂ p_k; spadek nieczystości ważony licznościami dzieci.
- Ograniczenia rozrostu (pre-pruning): max_depth, min_samples_leaf, min_samples_split. Bez ograniczeń drzewo dochodzi do czystych liści, acc_train = 1, czyli przetrenowanie.
- MATLAB ↔ sklearn: SplitCriterion ('gdi'/'deviance') = criterion ('gini'/'entropy'); MinLeafSize = min_samples_leaf; MinParentSize = min_samples_split; max_depth brak w fitctree.

## Wyniki do przygotowania
- Wykresy mean i std Acc_CV dla porównywanych wartości, warianty na wspólnym wykresie; boxploty (10 wartości na wariant); liczba liści.
- Tabela podsumowująca + wnioski.
- Rysunek wybranego drzewa + reguły jeżeli–to + interpretacja.

## Plan pracy
1. [ ] `wspolne_cart.py`
2. [ ] Eksp. 1–4: `01_kryterium.py`, `02_glebokosc.py`, `03_min_lisc.py`, `04_min_podzial.py`
3. [ ] `05_wybrane_drzewo.py`: CV połączonej konfiguracji, drzewo na całym zbiorze, rysunek, reguły
4. [ ] Część III w `raport.tex`
