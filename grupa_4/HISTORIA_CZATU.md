# Historia czatu – Laboratorium 1 (MLP)

Zapis przebiegu rozmowy: pytania, decyzje, co zostało zrobione. Nowe wpisy dopisywane na końcu.

---

## 2026-10-21

### 1. Zapoznanie z instrukcją
**Prośba:** zapoznać się z instrukcją (`laboratorium_1_mlp.pdf`) i zrobić plik markdown z notatkami roboczymi.

**Zrobione:**
- Plik `INSTRUKCJA.md` już istniał, więc zaktualizowałem go zamiast nadpisywać.
- Sprawdzenie danych (`G2_S12__b03_diabetic_retinopathy__v01.csv`): 1151 rekordów, 19 cech, 2 klasy (0: 540, 1: 611), brak braków danych, 5 duplikatów, 4 rekordy z `quality=0`.
- Usunięty z planu krok „kopiowanie CSV do `lab1_mlp/data/`”, bo pracujemy w katalogu głównym.

### 2. Pierwszy kod + wykład 1
**Prośba:** napisać pierwszy kod, prosty i jasny, na wzór przykładów z instrukcji. Dodatkowo przesłany wykład 1 (`w1_wprowadzenie_ml.pdf`).

**Zrobione:**
- `wspolne.py` – wspólne funkcje: wczytanie danych, podziały `RepeatedStratifiedKFold`, `StandardScaler` w każdym foldzie, pętla `partial_fit` po epokach, wykresy (średnia i std vs. epoka, boxplot), tabela podsumowująca.
- `02_aktywacje.py` – eksperyment 1: (20, 10), adam, porównanie identity / logistic / tanh / relu.
- Do `INSTRUKCJA.md` dopisane wnioski z wykładu (generalizacja, niedouczenie/przetrenowanie, nowy model w każdym foldzie, standaryzacja bez wycieku).

**Wyniki (200 epok, Accuracy_CV, średnia ± std z 10 powtórzeń):**

| aktywacja | acc | acc na zbiorze uczącym |
|---|---|---|
| tanh | 0.736 ± 0.005 | 0.797 |
| identity | 0.723 ± 0.004 | 0.737 |
| relu | 0.723 ± 0.006 | 0.799 |
| logistic | 0.706 ± 0.009 | 0.722 |

**Otwarta decyzja:** krzywe po 200 epokach jeszcze rosną, zwłaszcza logistic. Propozycja: zwiększyć `EPOKI` do 500.

### 3. Błąd przy uruchamianiu `02_aktywacje.py`
**Problem:** długi komunikat błędu urwany w trakcie importu scipy. Prośba, żeby odpowiadać po polsku.

**Wyjaśnienie:** to nie był błąd w kodzie, tylko przerwanie programu (Ctrl+C / Stop) w trakcie wczytywania bibliotek. Import przy pierwszym uruchomieniu bywa wolny, a cały eksperyment trwa około 3 minut.

**Zrobione:**
- Komunikat „Wczytywanie bibliotek…” na starcie `02_aktywacje.py`.
- `flush=True` przy wypisywaniu postępu.
- Od tej pory odpowiedzi po polsku.

### 4. Czy robimy walidację 10-krotną?
**Odpowiedź:** nie. Robimy 5-krotną walidację powtórzoną 10 razy (k=5, n=10), co daje 50 podziałów. „10” to liczba powtórzeń. Zmiana na 10 foldów: `K = 10` w `wspolne.py` (dwa razy dłuższe obliczenia). Zostajemy przy k=5, n=10.

### 5. Plik z historią czatu
**Prośba:** zrobić markdown z historią rozmowy, czyli ten plik (`HISTORIA_CZATU.md`). Będzie uzupełniany po każdym kolejnym kroku.

### 6. Czy robimy eksperymenty ze wskazówki w instrukcji?
**Odpowiedź:** tak, trzy osobne eksperymenty, w każdym zmienia się jeden element.
- Eksp. 1 (aktywacje) – zrobiony dokładnie wg wskazówki: (20, 10), adam, identity/logistic/tanh/relu.
- Eksp. 2 (solvery) – (20, 10), relu: adam, sgd. Propozycja: dodać sgd bez momentum (`momentum=0.0`, `nesterovs_momentum=False`). lbfgs pominąć, bo nie działa z `partial_fit`.
- Eksp. 3 (architektury) – relu, adam: (20), (20, 10), (20, 20). Propozycja: dodać (10) i (50), żeby pokazać różną liczbę neuronów w 1 warstwie.
- Wszystkie warianty używają tych samych podziałów, ziaren i standaryzacji. Każdy eksperyment ma osobne pliki w `wyniki/`.

### 7. Co jeszcze trzeba zrobić według instrukcji?
**Odpowiedź – obowiązkowe (poza raportem):**
1. Eksperyment 2 (solvery) i 3 (architektury).
2. Zbiorcza tabela podsumowująca wszystkie eksperymenty + wskazanie najlepszej konfiguracji wg kryterium (najwyższa średnia acc_CV).
3. Wnioski pod każdym wykresem (do raportu).

**Już zrobione:** analiza cech (`01_dane.py`), decyzja o standaryzacji, protokół k=5/n=10, wykresy epok i boxploty, balanced accuracy, macro F1, czas.

**Opcjonalne:** macierz pomyłek, ROC/PR, zadanie dodatkowe z niezależnym zbiorem testowym.

**Do decyzji przed eksp. 2 i 3:** 200 czy 500 epok.

### 8. Eksperymenty 2 i 3
**Zrobione:** `03_optymalizatory.py` (adam, sgd_momentum, sgd bez momentum) i `04_architektury.py` ((10), (20), (50), (20, 10), (20, 20)). Zostaje 200 epok.

**Wyniki eksp. 2 (acc_CV):** adam 0.723 ± 0.006, sgd_momentum 0.632 ± 0.010, sgd 0.560 ± 0.019. SGD przy lr=0.001 wyraźnie niedouczony: krzywe po 200 epokach dalej rosną.

**Wyniki eksp. 3 (acc_CV):** (50) 0.732 ± 0.008, (20, 20) 0.726 ± 0.005, (20) 0.724 ± 0.008, (20, 10) 0.723 ± 0.006, (10) 0.711 ± 0.008. Różnice między (20), (20, 10), (20, 20) mieszczą się w granicach 1 std. Druga warstwa nie pomaga, za to zwiększa acc_train (0.77 → 0.81), czyli lukę generalizacji.

### 9. Czy potrzebujemy standaryzacji?
**Odpowiedź:** tak, jest już robiona w każdym foldzie w `wspolne.py`. Powody: skale cech od ~0.06 (`opticdisc_diameter`) do ~400 (`exudate1`); uczenie gradientowe ze wspólnym współczynnikiem uczenia; kara L2 (`alpha`) zależna od skali wag; nasycanie logistic/tanh przy dużych wejściach; wykład 1, slajd 52: zmienne o różnych skalach → standaryzacja zalecana.

Propozycja testu „surowe vs standaryzowane”: użytkownik wybrał **nic nie zmieniać**, standaryzacja zostaje tak jak jest.

### 10. Ponowne uruchomienie wszystkich 3 eksperymentów przy 500 epokach
**Decyzja:** `EPOKI = 500` w `wspolne.py`, bo przy 200 krzywe jeszcze rosły. Wyniki z 200 epok (powyżej) zostają nadpisane w `wyniki/`.
- Dodany `05_podsumowanie.py`: zbiorcza tabela + wybór najlepszej konfiguracji (najwyższa średnia acc_CV, przy remisie mniejsze std).

### 11. Raport
**Prośba:** „ugotuj raport”. Zaczęty `RAPORT.md` (dane, teoria, protokół, kryterium). Wyniki miały dojść po obliczeniach.

---

## 2026-11-04

### 12. Raport w LaTeX-u → PDF
**Prośba:** raport ma być w LaTeX-u, skompilowany do PDF w folderze.

**Stan:**
- Obliczenia przy 500 epokach z poprzedniej sesji się nie dokończyły (sesja zamknięta), w `wyniki/` były tylko dane z 200 epok, więc uruchomione ponownie.
- Brak LaTeX-a na komputerze. Użytkownik wybrał Tectonic. W winget go nie ma, więc pobrany z oficjalnych wydań GitHub (0.15.0) do `%LOCALAPPDATA%\tectonic\tectonic.exe`. Test z polskimi znakami (fontspec + babel polish) przeszedł.

### 13. Laboratorium 2 – SVM: analiza instrukcji
**Prośba:** przejść do kolejnej instrukcji (`laboratorium_2_svm.pdf`), ten sam zbiór danych, **bez zadania dodatkowego**.

**Zrobione:** notatki `lab2_svm/INSTRUKCJA_SVM.md`. Wszystko z lab. 2 trafia do folderu `lab2_svm/`, żeby nie mieszać z plikami lab. 1.
- Protokół jak w lab. 1: k=5, n=10, seed 42, standaryzacja w foldzie.
- Różnice: brak epok (wykresy względem C i γ), analiza liczby wektorów wspierających, wpływ skalowania pokazany doświadczalnie.
- Proponowane eksperymenty: 0 skalowanie; 1 jądra (linear, poly d=2/3, rbf; C=1, γ=0.05, coef0=1); 2 C ∈ {0.1…100000} (rbf, γ=0.05); 3 γ ∈ {0.01…100} (rbf, C=1); opcjonalnie siatka (C, γ).
- Raport MLP (lab. 1) czeka na koniec obliczeń przy 500 epokach.

### 14. SVM: kod i uruchomienie
**Prośby:** folder `svm/` (zamiast `lab2_svm/`); parametry zaakceptowane; na osi X dla jądra gaussowskiego **σ zamiast γ**; obliczenia **maks. 5–7 minut**.

**Zrobione:**
- `svm/wspolne_svm.py` (ścieżki względem folderu skryptu), `01_skalowanie.py`, `02_jadra.py`, `03_wplyw_C.py`, `04_wplyw_gamma.py`. Wyniki w `svm/wyniki/`.
- Eksp. 3: te same wartości γ z instrukcji, ale wykresy i nazwy wariantów w σ = 1/√(2γ) (Uwaga 2).
- Test czasu: poly d=3 na **surowych** danych nie skończył jednego modelu w >5 min (jądro rzędu 10¹¹), więc usunięty z eksp. 0 (zostaje rbf surowe vs standaryzowane), a fakt opisany jako argument za standaryzacją. Pozostałe modele 0.05–3 s (najwolniejszy C=10⁵), całość około 4 min.

**Wyniki SVM (acc_CV, średnia ± std z 10 powtórzeń; n_sv na około 920 rekordów uczących):**
- Skalowanie (rbf, C=1, γ=0.05): surowe 0.577 ± 0.006 (acc_train 0.994, n_sv 920, czyli wszystkie, przetrenowanie); standaryzowane 0.698 ± 0.005 (n_sv 708).
- Jądra (C=1): linear 0.723 ± 0.005 (n_sv 613), poly d=2 0.721 ± 0.006, poly d=3 0.723 ± 0.004, rbf 0.698 ± 0.005 (n_sv 708).
- C (rbf, γ=0.05): 0.1 → 0.638; 1 → 0.698; **10 → 0.732 ± 0.004 (najlepsze)**; 100 → 0.723; 1000 → 0.702; 10⁴ → 0.681; 10⁵ → 0.659. Ze wzrostem C n_sv maleje 817 → 403, acc_train rośnie 0.65 → 0.999 (przetrenowanie), std rośnie.
- σ (rbf, C=1): najlepsze σ=3.16 (γ=0.05) 0.698; σ=7.07 0.674; σ ≤ 0.32: acc_train = 1, n_sv ≈ 920 (wszystkie), acc_CV → 0.531, czyli przewidywanie zawsze klasy większościowej.

### 15. Raport MLP (lab. 1) w LaTeX-u → PDF – gotowy
**Wyniki MLP po 500 epokach (acc_CV):**
- Aktywacje: identity 0.736 ± 0.005, **logistic 0.740 ± 0.005**, tanh 0.734 ± 0.006, relu 0.725 ± 0.007.
- Optymalizatory: adam 0.725 ± 0.007, sgd_momentum 0.682 ± 0.007, sgd 0.589 ± 0.017 (dalej niedouczony).
- Architektury: (10) 0.733, (20) 0.735, (50) 0.735, (20, 10) 0.725, (20, 20) 0.724; jedna warstwa lepsza, dwie zwiększają acc_train (luka).
- Najlepsza: (20, 10), logistic, adam. Różnice z identity/(20)/(50)/tanh < 1 std.

**Zrobione:** `raport.tex` → `raport.pdf` (Tectonic, kompilacja bez ostrzeżeń). Usunięty nieaktualny `RAPORT.md`. W raporcie autor ustawiony jako „Grupa 4”, do uzupełnienia nazwiskami.

### 16. Raport SVM (lab. 2) w LaTeX-u → PDF – gotowy
**Prośba:** po skończeniu części SVM zrobić raport.

**Zrobione:**
- Boxploty dla C i σ: etykiety osi zamienione na same wartości (wcześniej nachodziły na siebie); `boxplot` w `wspolne_svm.py` przyjmuje `x`. Wykresy odtworzone z CSV, bez ponownego liczenia.
- `svm/raport_svm.tex` → `svm/raport_svm.pdf`: dane, teoria SVM (margines, C, SV, jądra, σ ↔ γ, MATLAB ↔ SVC), protokół + plan z wartościami parametrów, wyniki 4 eksperymentów (wykresy, boxploty, n_sv, tabele, wnioski), tabela zbiorcza, wybór modelu.
- Najlepszy model: **rbf, C=10, γ=0.05 (σ=3.16), acc_CV = 0.732 ± 0.004**. Siatki (C, γ) i zadania dodatkowego nie robiono, co jest zaznaczone w raporcie.

## 2026-11-04

### 11. Raport w LaTeX-u
**Prośba:** raport ma być w LaTeX-u, nie w Markdown.

**Zrobione:** `raport.tex` z sekcjami 1–4 przeniesionymi z `RAPORT.md` (tabele `booktabs`, wzory, listing kodu). Sekcja wyników ma już wstawione wykresy z `wyniki/`, a wnioski i tabela zbiorcza są oznaczone `% TODO`. Na komputerze nie ma LaTeX-a, więc kompilacja odbywa się w Overleaf (trzeba wgrać `raport.tex` i folder `wyniki/`).

**Uwaga:** pliki w `wyniki/` pochodzą sprzed zmiany na 500 epok (21.10, 13:16–13:34), więc najpewniej są to wyniki dla 200 epok. Przed wpisaniem wniosków trzeba ponownie uruchomić `02`–`05`.
