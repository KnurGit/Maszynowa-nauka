# Laboratorium 1 – sieć MLP (notatki robocze)

Źródło: `laboratorium_1_mlp.pdf`. Dane: `G2_S12__b03_diabetic_retinopathy__v01.csv`.

## Cel
Zaprojektować i zbadać zdolność uogólniania sieci MLP (uczenie wsteczną propagacją błędu) w klasyfikacji danych.
Własny kod + uzasadnienie przyjętych rozwiązań.

## Biblioteki (Python – wymagane)
- `numpy` – obliczenia, typy danych
- `pandas` – wczytanie danych, zapis wyników
- `scikit-learn` – preprocessing, CV, `MLPClassifier`, metryki
- `matplotlib` – wykresy

## Dane (sprawdzone skryptem `01_dane.py`)
- Folder roboczy: `H:\grupa_4` (CSV leży w katalogu głównym; folder `Grupa_4/` zawiera zbiory innych podgrup, czyli nie nasze).
- Zbiór: Diabetic Retinopathy Debrecen (Messidor), problem binarny, kolumna `target` ∈ {0, 1}.
- 1151 rekordów, 19 cech, 2 klasy.
- Rozkład klas: klasa 0 – 540, klasa 1 – 611 (ok. 47% / 53%, czyli lekka nierównowaga; accuracy wystarcza, balanced accuracy pokazać pomocniczo).
- Brak braków danych. 5 zduplikowanych wierszy, które zostawiamy (to niewielki ułamek zbioru, wspomnieć w raporcie).
- `quality=0`: tylko 4 rekordy (wszystkie z klasą 0). Zostawiamy je. `pre_screening=0`: 94 rekordy.
- 19 cech:
  - binarne (3): `quality`, `pre_screening`, `am_fm_classification` (już zakodowane 0/1, więc bez one-hot),
  - ilościowe całkowite: `ma1`–`ma6` (liczba mikrotętniaków przy różnych progach ufności, 1–151),
  - ilościowe ciągłe: `exudate1`–`exudate8` (kolumna `exudate3.1` to de facto `exudate4`, czyli zdublowana nazwa w pliku), zakres 0–404 (exudate1) do 0–3 (exudate8),
  - `macula_opticdisc_distance` (~0.37–0.59), `opticdisc_diameter` (~0.06–0.22).
- Brak cech tekstowych/kategorycznych wielowartościowych, więc kodowanie jest niepotrzebne.
- **Standaryzacja: TAK** – skale cech różnią się o kilka rzędów wielkości (0.06 vs 400); MLP uczone gradientowo (oraz regularyzacja L2 `alpha`) jest wrażliwe na skalę. `StandardScaler` dopasowany **tylko na części uczącej każdego foldu**.

## Protokół oceny
- Powtarzana k-krotna stratyfikowana CV: `RepeatedStratifiedKFold(n_splits=k, n_repeats=n, random_state=42)`.
- Ustalić k i n **przed** badaniami i podać w raporcie (domyślnie k=5, n=10).
- Indeksy wszystkich n·k podziałów generowane **raz** (`splits = list(cv.split(X, y))`), wspólne dla wszystkich konfiguracji.
- Ziarno inicjalizacji modelu zależne od podziału (np. `model_seed = split_id`) – takie samo dla wszystkich konfiguracji w danym podziale.
- Dla każdego podziału:
  1. wydziel surowe `X_train`, `X_val`;
  2. nowy `StandardScaler().fit(X_train)`;
  3. transformuj train i val;
  4. dla każdej konfiguracji: **nowa sieć**, uczenie, ocena na tym samym `X_val`.
- Accuracy_CV w jednym powtórzeniu = średnia accuracy z k foldów; statystyki (średnia, std) liczone z n powtórzeń.
- Kryterium główne: **accuracy**. Uzupełniająco: balanced accuracy, macro F1.

## Uczenie przez epoki
- `MLPClassifier` + pętla `partial_fit` (1 wywołanie = 1 epoka); `classes=np.unique(y)` przy pierwszym wywołaniu.
- Po każdej epoce zapisywać metryki na zbiorze walidacyjnym (krzywe vs. epoka).
- Uwaga: `partial_fit` nie wspiera `solver='lbfgs'` – L-BFGS trzeba uczyć przez `fit` z `max_iter` (opisać w raporcie).
- Stałe parametry (podać w raporcie): `batch_size='auto'` (=min(200, N_train)), `learning_rate_init=0.001`, `alpha=0.0001`, `shuffle=True`.
- SGD domyślnie: `momentum=0.9`, `nesterovs_momentum=True`; czysty SGD: `momentum=0.0`, `nesterovs_momentum=False`.

## Eksperymenty (każdy osobno, zmiana jednego czynnika)
1. **Funkcje aktywacji** – architektura (20, 10), solver `adam`; porównać: `identity`, `logistic`, `tanh`, `relu`.
2. **Algorytmy optymalizacji** – (20, 10), `relu`; porównać: `adam`, `sgd` (z momentum), `sgd` bez momentum, opcjonalnie `lbfgs`.
3. **Architektury** – `relu`, `adam`; 1 i 2 warstwy ukryte, różna liczba neuronów, np. (10), (20), (50), (20, 10), (20, 20), (50, 20). Podawać pełną konfigurację.

Każdy wariant: ta sama liczba epok, te same podziały, te same ziarna, ten sam preprocessing. Wyniki każdego eksperymentu w osobnym pliku CSV.

Odpowiedniki MATLAB: logsig=logistic, tansig=tanh, purelin=identity, poslin=relu. W sklearn brak SCG (trainscg) i LM (trainlm). Jedna funkcja aktywacji dla wszystkich warstw ukrytych.

## Wyniki do przygotowania
- Wykresy średniej Accuracy_CV ± std vs. epoka – warianty jednego eksperymentu na wspólnym wykresie.
- Boxploty Accuracy_CV po ustalonej liczbie epok (n wartości na wariant) – osobno dla aktywacji, solverów, architektur.
- Opcjonalnie: analogiczne wykresy dla balanced accuracy i macro F1, czas uczenia, macierz pomyłek.
- Tabela podsumowująca (wariant, mean, std, ew. czas).
- Wnioski pod każdym wykresem.

## Raport – zawartość
- Przygotowanie danych: liczba rekordów, cech, klas, rozkład klas (liczebności).
- Teoria MLP: neuron, warstwy, funkcje aktywacji, backprop, solvery (SGD/momentum/Adam/L-BFGS), regularyzacja.
- Protokół oceny (k, n, ziarna, standaryzacja w foldzie) i sposób strojenia.
- Kryterium wyboru modelu (najwyższa średnia accuracy; przy remisie mniejsza std / prostszy model).
- Uzasadnienie decyzji (standaryzacja, brak kodowania, liczba epok).

## Zadanie dodatkowe (opcjonalne)
- Na starcie stratyfikowany podział train/test (80/20 lub 90/10).
- CV i wybór konfiguracji tylko na train.
- Ponowne dopasowanie scalera i modelu na całym train, **jednorazowa** ocena na teście.
- Bez tego: wynik CV to ocena porównawcza, nie test końcowy.

## Wykład 1 (`w1_wprowadzenie_ml.pdf`) – co wykorzystać w raporcie
- Generalizacja = jakość na danych, które nie brały udziału w uczeniu ani w doborze modelu.
- Niedouczenie: słabo na train i val (model za prosty / **uczenie niezakończone**). Przetrenowanie: train ≫ val. Luka generalizacji Δ = E_val − E_train, dlatego zapisujemy też `acc_train`.
- Accuracy = udział poprawnych decyzji; nie mówi, które klasy są mylone, więc uzupełniamy ją o macierz pomyłek, balanced accuracy i macro F1.
- Klasa dodatnia u nas: `target=1` (oznaki retinopatii). FN = przeoczony chory, więc w raporcie warto skomentować czułość (TPR).
- K-fold CV: w każdym foldzie **nowy model** od zera; odchylenie std z dzielnikiem n−1 (pandas `std()` domyślnie ddof=1).
- Konfiguracje porównujemy na **tych samych foldach** i tą samą miarą (przykład z wyborem liczby neuronów h, slajd 47).
- Standaryzacja (μ, σ) liczona tylko z części uczącej foldu, bo dopasowanie przed podziałem to wyciek danych (slajd 48).
- ROC/AUROC, PR/AUPRC – opcjonalnie dla najlepszego modelu (`predict_proba`).

## Kod
- `wspolne.py` – stałe (K=5, N=10, EPOKI=200, seed 42, parametry MLP), wczytanie danych, podziały, pętla `partial_fit`, wykresy (średnia i std vs. epoka, boxplot), tabela podsumowująca.
- `02_aktywacje.py` – eksperyment 1. Wyniki trafiają do `wyniki/aktywacje_*` (CSV surowe, podsumowanie, PNG dla acc/bacc/f1).
- Ziarno modelu = `split_id`, czyli w danym podziale wszystkie warianty startują z tego samego ziarna.
- Wynik eksp. 1 (200 epok): tanh 0.736±0.005, identity 0.723±0.004, relu 0.723±0.006, logistic 0.706±0.009. Krzywe po 200 epokach jeszcze rosną (zwłaszcza logistic), więc **do decyzji: zwiększyć EPOKI (np. 500)**.

## Plan pracy
Skrypty numerowane w katalogu głównym (`01_dane.py`, `02_...`), styl prosty, komentarze po polsku.
1. [x] Eksploracja danych (`01_dane.py`): rekordy, braki, duplikaty, rozkład klas, zakresy cech.
2. [ ] Ustalić stałe: k=5, n=10, liczba epok (np. 200), ziarno podziałów 42.
3. [ ] Wspólny moduł: wczytanie, podziały, pętla epok, zapis metryk.
4. [ ] Eksperyment 1 – aktywacje.
5. [ ] Eksperyment 2 – solvery.
6. [ ] Eksperyment 3 – architektury.
7. [ ] Wykresy, boxploty, tabela podsumowująca.
8. [ ] (opcj.) Test końcowy na hold-out.
9. [ ] Raport.
