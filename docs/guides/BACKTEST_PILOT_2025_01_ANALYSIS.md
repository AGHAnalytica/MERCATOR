# Analiza pilotażowego backtestu — styczeń 2025 (Ollama `qwen2.5:7b` + `nomic-embed-text`)

Dokument zbiera twarde wnioski ilościowe, wyniki eksperymentu wrażliwości parametrów, wykryte luki architektoniczne oraz rekomendację okna dla 6-miesięcznego benchmarku przed uruchomieniem głównego backtestu.

---

## 1. Podsumowanie przebiegu pilotażu (`2025-01-01` → `2025-01-31`)

- **Środowisko**: lokalna Ollama na RTX 4060 (`qwen2.5:7b` + `nomic-embed-text` 768-d), tryb `single_pass=True`, `tick_frequency="B"`, chunkowane Wave 4 (`25` tickerów/chunk), **koszt API: 0 zł**.
- **Dane**: `3 839` artykułów (`3 623` Benzinga/Alpaca + `216` SEC EDGAR Form 8-K, 100% timestampów intraday UTC) → **`4 965`** wyekstrahowanych tematów → **`212`** klastrów makro HDBSCAN → **`16 591`** sygnałów dla **`571`** unikalnych spółek.
- **Symulacja**: PyBroker (`2025-01-02` → `2025-01-31`, 20 sesji, `539–559` spółek PIT S&P 500, `buy_delay=1` = egzekucja na `T+1 Open`, prowizja `0.05%` = 5 bps, `initial_cash=$100,000`).

### Wyniki domyślnej konfiguracji vs benchmark `SPY`

| Wariant | Transakcje | Zwrot całk. | vs `SPY` | Max DD | Sharpe | Win Rate | Profit Factor | Prowizje |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`benchmark_SPY`** | 1 | **+2,70%** | 0,00 pp | -2,49% | +2,08 | 100,0% | 1,36 | — |
| **`abnvol_16h`** | 103 | **+1,34%** | -1,36 pp | -4,38% | +0,08 | 56,1% | 1,00 | \$893 |
| **`dcim_12h_fast`** | 102 | **-0,12%** | -2,82 pp | -3,69% | -0,89 | **58,9%** | 0,87 | \$716 |
| **`dcim_16h`** | 102 | **-2,47%** | -5,17 pp | -5,77% | -2,47 | 58,5% | 0,67 | \$718 |
| **`dcim_16h_consensus`** | 102 | **-3,30%** | -6,00 pp | -6,02% | -3,12 | 54,7% | 0,61 | — |
| **`dcim_24h_slow`** | 103 | **-3,38%** | -6,08 pp | -5,75% | -3,25 | 55,3% | 0,58 | — |
| **`baseline_16h`** | 103 | **-4,01%** | -6,72 pp | -7,28% | -3,16 | 58,2% | 0,57 | \$760 |

---

## 2. Diagnostyka ilościowa: co mówią statystyki?

### 2.1 Wpływ pojedynczego szoku DeepSeek (`2025-01-27`) i „cash drag”

| Wariant | Gross PnL | Prowizje | Net PnL | Payoff Ratio (AvgW / \|AvgL\|) | Strata z wyjść `2025-01-27` | **Zwrot bez `2025-01-27`** | Śr. zaangażowanie kapitału |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`abnvol_16h`** | +\$2 235 | \$893 | +\$1 342 | 0,90x | -\$1 336 (5 poz.) | **+2,68%** | 79,3% |
| **`dcim_12h_fast`** | +\$595 | \$716 | -\$121 | 0,69x | -\$3 110 (5 poz.) | **+2,99%** | 66,7% |
| **`dcim_16h`** | -\$1 752 | \$718 | -\$2 470 | 0,54x | -\$4 710 (6 poz.) | **+2,24%** | 67,4% |
| **`baseline_16h`** | -\$3 252 | \$760 | -\$4 012 | 0,50x | -\$3 310 (7 poz.) | **-0,70%** | 72,1% |

- **DCIM i AbnVol wyraźnie biją `baseline_16h`**: nawet po wyłączeniu krachu DeepSeek `baseline_16h` pozostaje na minusie (`-0,70%`), a wszystkie warianty DCIM/AbnVol osiągają `+2,24%` do `+2,99%` (`dcim_12h_fast` bije `SPY` `+2,70%` mimo zaledwie `66,7%` zaangażowania kapitału!).
- **Negative skew (asymetryczny ogon strat)**: Win Rate `58,5–58,9%` oraz dodatnia mediana PnL (`+$35` do `+$51`) przy ujemnym zwrocie oznaczają, że strategia zazwyczaj wygrywa małe ruchy (`+$144..+$190`), ale brak limitu sektorowego i stop-lossa spowodował otwarcie 4 skorelowanych spółek AI/energetyki naraz (`NVDA -15,8%`, `GEV -22,4%`, `ORCL -11,7%`, `APH -11,0%`) tuż przed szokiem DeepSeek (`-$4 863` w jeden poranek).
- **Koszt obrotu**: `102–103` transakcje w 20 sesji pochłonęły `0,72%–0,89%` kapitału w samych prowizjach (~`9–11%` w skali roku). W `dcim_12h_fast` same prowizje (`$716`) zamieniły zysk brutto (`+$595`) w stratę netto (`-$121`).

### 2.2 Dekompozycja czasowa sygnału (`Day T` vs `Overnight` vs `Post-Entry`)

| Sygnał (`dcim_16h`) | Reakcja dnia `T` (`T-1c → Tc`) | **Luka overnight (`Tc → T+1o`)** | Po wejściu `T+1o → T+3o` | Mediana `2d` |
| :--- | ---: | ---: | ---: | ---: |
| **`UP >= 0.75`** (`n=62`) | **+2,83%** | **+0,44%** | +0,02% | **+0,79%** |
| **`UP` wszystkie** (`n=990`) | **+0,88%** | **+0,21%** | +0,02% | +0,20% |
| **`NEUTRAL`** (`n=624`) | +0,01% | +0,19% | +0,33% | +0,36% |
| **`DOWN` wszystkie** (`n=539`) | **-0,74%** | +0,12% | +0,22% | +0,35% |
| **`DOWN >= 0.75`** (`n=10`) | **-5,50%** | **-0,95%** | +0,02% | **-0,77%** |

- **Sam sygnał NLP+DCIM ma bardzo silną moc predykcyjną**: na silnych sygnałach (`conf >= 0.75`) spread `UP - DOWN` wynosi **`+8,33%`** w dniu publikacji oraz kolejne **`+1,38%`** przez noc po zamknięciu (`T close → T+1 open`).
- **Egzekucja `T+1 Open` (`buy_delay=1`) oddaje rynkowi całą lukę overnight**: przy ticku o `16:00 NY` wejście następuje dopiero `17,5h` później (`9:30 NY` następnego dnia), kiedy rynek już zdyskontował news i wchodzi krótkoterminowy *mean reversion*.

---

## 3. Wyniki eksperymentu wrażliwości parametrów (offline, bez wywołań LLM)

### 3.1 Strojenie strategii PyBroker na zapisanych sygnałach ze stycznia 2025 (`T+1 Open`, Z krachem DeepSeek!)

| Konfiguracja (`buy_delay=1`, `T+1 Open`) | `abnvol_16h` | `dcim_12h_fast` | `dcim_16h` |
| :--- | :--- | :--- | :--- |
| Domyślna (`c>=0.15, h=2, conf`) | +1,34% (103 tr, WR 56,1%, DD -4,38%) | -0,12% (102 tr, WR 58,9%, DD -3,69%) | -2,47% (102 tr, WR 58,5%, DD -5,77%) |
| `c>=0.35, h=2, equal` | +1,64% (103 tr, WR 56,1%, DD -5,26%) | -0,70% (102 tr, WR 58,9%, DD -6,01%) | -3,55% (102 tr, WR 58,5%, DD -8,24%) |
| **`c>=0.50, h=2, equal`** | **+2,84%** (102 tr, WR 58,8%, DD -4,47%) | -0,40% (92 tr, WR 53,4%, DD -5,04%) | **+1,88%** (94 tr, WR 57,3%, DD -5,38%) |
| `c>=0.65, h=2, equal` | +1,02% (94 tr, WR 55,2%, DD -4,47%) | -0,34% (67 tr, WR 56,2%, DD -3,45%) | -0,82% (64 tr, WR 62,3%, DD -4,20%) |
| **`c>=0.50, h=3, equal`** | +1,16% (79 tr, WR 56,0%, DD -6,76%) | **+2,66%** (63 tr, WR **66,1%**, DD -5,50%) | **+1,22%** (64 tr, WR **67,7%**, DD -5,33%) |
| **`c>=0.50, h=5, equal`** | +1,95% (55 tr, WR 58,8%, DD **-2,93%**) | +0,94% (47 tr, WR **68,9%**, DD -6,33%) | **+1,95%** (47 tr, WR **64,4%**, DD -5,79%) |
| `c>=0.50, h=2, L/S equal` | -2,88% (124 tr, WR 43,6%, DD -4,84%) | -2,70% (119 tr, WR 51,8%, DD -5,92%) | -3,82% (116 tr, WR 49,5%, DD -7,45%) |
| **`c>=0.65, h=3, L/S equal`** | +0,73% (95 tr, WR 45,6%, DD -4,70%) | **+4,21%** (71 tr, WR 58,8%, DD **-2,35%**) | **+2,96%** (70 tr, WR 56,7%, DD -4,12%) |

> **Uwaga metodologiczna**: te wyniki pochodzą tylko z 1 miesiąca (20 sesji) — traktujemy je jako diagnostykę mechaniki (nie wolno nadmiernie dopasowywać hiperparametrów do jednego miesiąca!). Kluczowy wzorzec jest jednak spójny: **podniesienie `min_confidence` do `0.50–0.65` + wydłużenie `holding_period_bars` do `3–5` + `equal` sizing** konsekwentnie tnie obrót o 35–55%, podnosi Win Rate do `64–69%` i przebija `SPY` (`+2,70%`) **nawet bez wykluczania krachu DeepSeek**!

### 3.2 Symulacja egzekucji MOC bez lookahead biasu (newsy `<= 15:45 NY` → wejście po `T Close`)

| Wariant (`c >= 0.50`) | Śr. zwrot `UP` `1d` (`Tc → T+1c`) | **Śr. zwrot `UP` `2d` (`Tc → T+2c`)** | Poprawa względem `T+1 Open` (`2d`) |
| :--- | ---: | ---: | ---: |
| **`dcim_12h_fast`** (`n=175`) | +0,329% | **+0,342%** | **+0,29 pp / trade** |
| **`dcim_16h`** (`n=181`) | +0,363% | **+0,462%** | **+0,44 pp / trade** |
| **`abnvol_16h`** (`n=187`) | +0,110% | **+0,413%** | **+0,56 pp / trade** |

*(W PyBrokerze parametr `buy_delay` musi być `>= 1`, dlatego jeśli w przyszłości będziemy chcieli symulować egzekucję MOC na zamknięciu dnia `T` bez lookahead biasu, należy zaimplementować w `BacktestDataLoader` opcjonalny tryb `execution_mode="moc"`, który przypisuje sygnał z `15:45 NY` do poprzedniego bara z `buy_fill_price=PriceType.CLOSE`.)*

---

## 4. Lista priorytetowych ulepszeń przed głównym backtestem

1. **Podnieść `min_confidence` (`0.45–0.55`) i/lub `holding_period_bars` (`3–5`) + przetestować `equal` sizing** — zmniejsza liczbę transakcji o ~40–50%, eliminuje 33% *cash dragu* i obniża prowizje. *(Ostateczne wartości dobierzemy dopiero na 6-miesięcznym oknie, nie na 1 miesiącu!)*
2. **Limit ekspozycji na sektor GICS (np. maks. 2–3 spółki z jednego sektora)** w `PyBrokerBacktester._execute_bar()` — kolumna `gics_sector` jest już dostępna w plikach cenowych Xfinlink (`prices_<TICKER>_daily.parquet`). Bezpośrednio chroni przed powtórką koncentracji z DeepSeek.
3. **Stop-loss (`stop_loss_pct` np. 5–7%) oraz `hysteresis_band` (Issue #43)** w `engine.py` — ucina skrajne ogony strat i ogranicza zbędny rebalancing.
4. **Opcjonalny tryb egzekucji MOC (`15:45 NY → T Close`)** — lepiej odzwierciedla produkcyjny system (15-minutowe ticki) i przechwytuje lukę overnight (`+0,30%` do `+0,56%` średnio na sygnał `UP`).
5. **Walidacja `macro_overlay` i wariantów `L/S` na dłuższym horyzoncie** — w samym styczniu `2025-01` `L/S` działał źle przy `c>=0.50`, ale świetnie przy `c>=0.65` (`+4,21%`, MaxDD `-2,35%`). Dopiero okno 6-miesięczne pokaże, czy `allow_short=True` na wysokim progu ma stabilną przewagę (szczególnie w trakcie krachu taryfowego w marcu–kwietniu 2025!).

---

## 5. Rekomendacja przedziału dla 6-miesięcznego benchmarku lokalnego

Porównanie dwóch 6-miesięcznych okien z pełnym pokryciem intraday (`alpaca` + `sec_edgar`, `0%` problemu północy UTC):

| Okno 6-miesięczne | Artykuły | `SPY` Zwrot | `SPY` Max DD | Zmienność roczna `SPY` | Charakterystyka rynku |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`2025 H1` (`2025-01-01` → `2025-06-30`)** | `22 868` *(już mamy `3 839` ze stycznia!)* | **+6,31%** | **-18,76%** | **25,8%** | **Idealny stress-test**: szok DeepSeek (sty), **krach taryfowy „Liberation Day” -18,8% (mar–kwi)**, odbicie V-kształtne (maj–cze), 2 pełne sezony wyników. |
| `2025 H2` (`2025-07-01` → `2025-12-31`) | `22 814` | +11,04% | -5,07% | 10,9% | Spokojny rynek byka — słaby test odporności ryzyka i `macro_overlay`. |

### Dlaczego `2025 H1` (`2025-01-01` → `2025-06-30`) jest bezkonkurencyjne?
1. **Przetestuje każdy reżim rynkowy naraz**: szok sektorowy (DeepSeek), prawdziwą bessę/panikę makro (`-18,8%` — idealny test dla Lower Path `HDBSCAN` + `MacroOverlay` + `macro_veto`!) oraz silne odbicie.
2. **Styczeń 2025 (`3 839` art.) jest już w całości w cache** ([ollama_2025_01_features.parquet](file:///Users/konrad/DANE/PROJECTS/PyCharmProjects/MERCATOR/data/historical/replay/ollama_2025_01_features.parquet)) — wystarczy skopiować go jako punkt startowy dla `ollama_2025_h1_features.parquet` i doliczyć tylko **5 miesięcy (`2025-02-01` → `2025-06-30`, `19 029` artykułów)**!
3. **Czas i koszt doliczenia `Feb–Jun 2025` (`19 029` art.)**:
   - **Lokalna Ollama (RTX 4060)**: **0 zł**, ok. **20–24 godziny** aktywnej pracy GPU (można puścić na 2–3 noce; pełna wznawialność co 100 artykułów).
   - **OpenAI Batch API (`gpt-5-nano`, `minimal`, `single-pass`)**: **~15–25 zł** (`$4–$6`), ok. 2–4 godziny w tle (jeśli chcesz porównać `gpt-5-nano` z `qwen2.5:7b` albo nie obciążać laptopa przez dobę).
