# Word2Vec NumPy Implementation

Implementacja modelu Word2Vec (Skip-gram z Negative Sampling) napisana od podstaw w języku Python z wykorzystaniem biblioteki NumPy.

## Opis projektu

Projekt ten zawiera kompletną ścieżkę szkolenia modelu Word2Vec, obejmującą:
- Wczytywanie i czyszczenie tekstu (tokenizacja, przycinanie rzadkich słów).
- Subsampling częstych słów (np. "the", "a", "is") w celu poprawy jakości i szybkości uczenia.
- Implementację architektury Skip-gram z Negative Sampling (SGNS) w czystym NumPy (wektoryzowane obliczenia).
- Możliwość zapisu i wczytywania wyuczonych wag modelu oraz słownika.
- Wyszukiwanie najbardziej podobnych słów za pomocą podobieństwa cosinusowego.

## Struktura plików

- `main.py` – główny skrypt uruchamiający proces uczenia i ewaluacji.
- `config.yaml` – plik konfiguracyjny z parametrami modelu i ścieżkami.
- `preprocessor.py` – moduł odpowiedzialny za wczytywanie tekstu, budowanie słownika i subsampling.
- `embedder.py` – definicja modelu Word2Vec (przechowywanie wag, sigmoid).
- `trainer.py` – pętla treningowa, implementacja Skip-gram i Negative Sampling.
- `utils.py` – funkcje pomocnicze do zapisu danych, ładowania konfiguracji i obliczania podobieństwa.
- `saved_model/` – katalog, w którym domyślnie zapisywane są wyuczone wagi (`weights.npz`) oraz słownik (`vocab.pkl`).

## Wymagania

Do uruchomienia projektu wymagane są następujące biblioteki:
- `numpy`
- `pyyaml`

Można je zainstalować za pomocą:
```bash
pip install numpy pyyaml
```

## Konfiguracja

Parametry treningu można dostosować w pliku `config.yaml`:
- `data`: ścieżka do zbioru danych i maksymalna liczba tokenów.
- `preprocessing`: minimalna liczba wystąpień słowa (`min_count`) oraz parametr subsamplingu (`subsample_t`).
- `training`: wymiar osadzeń (`embedding_dim`), wielkość okna kontekstowego (`window_size`), liczba negatywnych próbek (`n_negative_samples`), współczynnik uczenia (`lr`) oraz liczba epok.
- `model`: katalog zapisu wyników.

## Uruchomienie

Aby rozpocząć trenowanie modelu, należy uruchomić skrypt `main.py`:
```bash
python main.py
```
Po zakończeniu treningu model zostanie zapisany, a w konsoli wyświetlą się przykładowe słowa wraz z ich najbardziej podobnymi odpowiednikami ze słownika.
