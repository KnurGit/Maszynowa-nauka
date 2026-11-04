# Laboratorium 2 – SVM (notatki robocze)

Źródło: `laboratorium_2_svm.pdf`. Dane: te same co w lab. 1, czyli `../G2_S12__b03_diabetic_retinopathy__v01.csv`.
**Zadania dodatkowego (niezależny zbiór testowy) NIE robimy**, zostajemy przy powtarzanej CV (to ocena porównawcza, nie test końcowy, co trzeba zaznaczyć w raporcie).

## Cel
Zbadać zdolność uogólniania klasyfikatora SVM (`SVC`) oraz wpływ funkcji jądra i parametrów (C, γ, degree) na wyniki. Własny kod + uzasadnienie decyzji.

## Różnice względem lab. 1 (MLP)
- **Brak epok.** `SVC.fit` uczy model do końca w jednym wywołaniu, więc wykresy pokazują metrykę w funkcji **parametru** (C, γ), a nie epoki.
- Nowa wielkość do analizy: **liczba wektorów wspierających** `n_sv = len(model.support_)`. W jednym powtórzeniu uśredniamy ją z k foldów, a potem zestawiamy n powtórzeń.
- Nowy „problem do uwzględnienia”: **wpływ skalowania cech na wynik**, czyli tutaj trzeba to pokazać doświadczalnie (surowe vs standaryzowane), a nie tylko uzasadnić.

## Dane (z lab. 1)
- 1151 rekordów, 19 cech, 2 klasy: 0 – 540, 1 – 611. Klasyfikacja binarna.
- Brak braków, 5 duplikatów (zostają). Cechy binarne `quality`, `pre_screening`, `am_fm_classification` już 0/1, więc kodowanie zbędne.
- Skale cech od ~0.06 do ~400.

## Standaryzacja – decyzja: TAK (+ eksperyment porównawczy)
- RBF: K(x, x') = exp(−γ‖x − x'‖²), bo odległość euklidesowa jest zdominowana przez cechy o dużej skali (`exudate1` do 400 vs `opticdisc_diameter` ~0.1).
- Wielomianowe: K = (γ⟨x, x'⟩ + coef0)^d, bo iloczyn skalarny też jest zdominowany przez duże cechy, a przy surowych danych wartości jądra są ogromne (numerycznie i dla doboru γ).
- Wykład 1, slajd 52: zmienne o różnych skalach → standaryzacja zalecana.
- Scaler w każdym foldzie, `fit` tylko na części uczącej.

## Protokół oceny (jak w lab. 1)
- `RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)`, czyli 50 podziałów generowanych **raz**, wspólnych dla wszystkich konfiguracji.
- Dla każdego podziału i konfiguracji: **nowy** `SVC`, `fit` na części uczącej, ocena na walidacyjnej.
- Accuracy_CV w powtórzeniu = średnia z 5 foldów; mean i std z 10 powtórzeń.
- Zapisujemy: acc (główne kryterium), balanced acc, macro F1, acc_train (luka generalizacji), `n_sv`, czas uczenia.
- Nie przechowujemy modeli, tylko wyniki.
- Stałe: `cache_size=200`, reszta domyślna (`tol=1e-3`, `shrinking=True`, `class_weight=None`).

## Eksperymenty (wartości ustalone PRZED oceną)
| # | Badanie | Zmieniane | Stałe |
|---|---|---|---|
| 0 | Wpływ skalowania | surowe / standaryzowane | rbf (C=1, γ=0.05) oraz poly (d=3, γ=0.05, coef0=1, C=1) |
| 1 | Jądra | linear (odniesienie), poly d=2, poly d=3, rbf | C=1; poly: γ=0.05, coef0=1; rbf: γ=0.05 |
| 2 | Wpływ C | C ∈ {0.1, 1, 10, 100, 1000, 10000, 100000} | rbf, γ=0.05 |
| 3 | Wpływ γ | γ ∈ {0.01, 0.05, 0.2, 1, 2.5, 5, 10, 50, 100} | rbf, C=1 |
| opc. | Siatka (C, γ) | C × γ z eksp. 2 i 3 | rbf; wykres Acc_CV = f(γ) dla kilku C |

- γ=0.05 ≈ `gamma='scale'` po standaryzacji (1 / (19 · 1) ≈ 0.053), czyli sensowny punkt startowy, i leży w przykładowym zakresie z instrukcji.
- coef0=1 dla poly zgodnie z Uwagą 1 (odpowiednik MATLAB-a).

## Teoria do raportu
- Maksymalizacja marginesu, wektory wspierające, miękki margines (C: kara za naruszenia marginesu; małe C → szeroki margines, dużo SV; duże C → wąski margines, mniej SV, ryzyko przetrenowania).
- Trik jądrowy; jądra: liniowe ⟨x, x'⟩, wielomianowe (γ⟨x, x'⟩ + coef0)^d, gaussowskie exp(−γ‖x − x'‖²).
- γ = 1/(2σ²) (Uwaga 2). Małe γ → gładka granica (niedouczenie), duże γ → „wyspy” wokół punktów, prawie wszystkie punkty stają się SV, acc_train → 1 (przetrenowanie).
- MATLAB ↔ SVC: BoxConstraint = C, PolynomialOrder = degree, KernelScale s ↔ γ = 1/s².

## Wyniki do przygotowania
- Wykresy mean i std Acc_CV dla porównywanych konfiguracji (C i γ na osi logarytmicznej), warianty jednego eksperymentu na wspólnym wykresie.
- Boxploty Acc_CV (n = 10 wartości na wariant).
- Wykres liczby SV vs konfiguracja.
- Tabela podsumowująca + wnioski pod wykresami.
- Opcjonalnie: czas uczenia, bacc/F1, macierz pomyłek.

## Raport – zawartość
Przygotowanie danych (rekordy, cechy, klasy, rozkład), teoria SVM, protokół + **wartości parametrów**, sposób porównania, kryterium wyboru (najwyższa średnia Acc_CV; przy remisie mniejsze std / mniej SV / prostszy model).

## Plan pracy
1. [ ] `wspolne_svm.py` – wczytanie, podziały, pętla po podziałach i konfiguracjach, wykresy, tabela.
2. [ ] Eksp. 0 – skalowanie.
3. [ ] Eksp. 1 – jądra.
4. [ ] Eksp. 2 – C.
5. [ ] Eksp. 3 – γ.
6. [ ] (opc.) siatka (C, γ).
7. [ ] Tabela zbiorcza, raport LaTeX → PDF.
