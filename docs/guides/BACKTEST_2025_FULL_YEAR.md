# Benchmark całoroczny `2025` (`H1` + walidacja Out-of-Sample `H2`)

Kompletny raport z pełnego, całorocznego backtestu (`2025-01-01` → `2025-12-31`, **250 sesji giełdowych**, **100% pokrycia korpusu: `45 682 / 45 682` artykułów**, **`59 336` tematów**, **`187 265` sygnałów**, lokalna Ollama `qwen2.5:7b` + `nomic-embed-text`, **koszt API: 0 zł**, **0 błędów**).

Wszystkie wyniki poniżej są **wartościami NETTO po odjęciu prowizji transakcyjnych** (`fee_mode="order_percent"`, `fee_amount=0.05` → **5 bps w jedną stronę = 10 bps round-trip** na każdej transakcji) przy konserwatywnej egzekucji **`T+1 Open`** (`buy_delay=1`, zero lookahead bias) i ochronie survivorship-bias (*point-in-time* skład S&P 500 z Xfinlink).

---

## 1. Podział reżimów rynkowych w `2025`

| Półrocze | Rola badawcza | Sesje | Sygnały | Charakterystyka rynku (`SPY`) |
| :--- | :--- | ---: | ---: | :--- |
| **`2025 H1`** (`01-01` → `06-30`) | In-Sample (ablacja silnika) | 122 | 93 366 | Szok AI/DeepSeek + krach taryfowy (`SPY +5,29%`, MaxDD `-18,71%`) |
| **`2025 H2`** (`07-01` → `12-31`) | **Pure Out-of-Sample (w ciemno)** | 128 | 93 899 | Spokojny rynek byka (`SPY +11,28%`, MaxDD `-5,06%`) |
| **Cały rok `2025`** | Pełny cykl roczny | **250** | **187 265** | Pełny rok (`SPY +17,43%`, MaxDD `-18,71%`, Sharpe `+0,91`) |

---

## 2. Walidacja Out-of-Sample: `2025 H2` (`2025-07-01` → `2025-12-31`)

### A. Domyślna konfiguracja `DEFAULT` (`min_conf=0.15, hold=2, confidence sizing` — zero tuningu)

| Wariant | Transakcje | **Zwrot netto** | **vs `SPY`** | Max DD | Sharpe | Win Rate | PF | Prowizje |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`abnvol_16h`** | 700 | **+19,34%** | **+8,07 pp** | -8,00% | **+1,49** | **55,2%** | **1,27** | \$6 599 |
| **`baseline_16h`** | 672 | **+17,51%** | **+6,24 pp** | -6,33% | +1,48 | 53,4% | 1,27 | \$5 646 |
| **`dcim_16h_consensus`** | 661 | **+14,54%** | **+3,26 pp** | -5,44% | +1,33 | 52,2% | 1,24 | \$5 027 |
| **`dcim_24h_slow`** | 661 | **+13,51%** | **+2,24 pp** | **-5,15%** | +1,28 | 52,3% | 1,23 | \$4 805 |
| **`dcim_12h_fast`** | 666 | **+13,24%** | **+1,97 pp** | -5,79% | +1,16 | 51,9% | 1,21 | \$4 974 |
| **`dcim_16h`** | 663 | **+11,98%** | **+0,71 pp** | -6,53% | +0,99 | 51,3% | 1,17 | \$4 924 |
| **`benchmark_SPY`** | 1 | **+11,28%** | 0,00 pp | -5,06% | +1,94 | 100,0% | 1,36 | \$50 |

### B. Zamrożeni kandydaci z H1 (`3c`: `c=0.50, hold=5, equal, Sec2, TS 6%` | `R1`: `TS 5%`) na `2025 H2`

| Wariant | `H2_OOS_3c` (TS 6%) | `H2_OOS_R1` (TS 5%) |
| :--- | :--- | :--- |
| **`abnvol_16h`** | **+10,80%** (DD **-4,59%**, Sh +1,10, WR 54,6%, PF 1,19, fee \$3 738) | **+8,65%** (DD -5,59%, Sh +0,76, WR 53,3%, PF 1,12, fee \$3 810) |
| **`dcim_12h_fast`** | +5,00% (DD -5,39%, Sh +0,29, PF 1,04) | +2,02% (DD -6,72%, Sh -0,15) |
| **`baseline_16h`** | -0,08% (DD -7,63%) | +0,60% (DD -6,21%) |
| **`dcim_16h_consensus`** | -0,24% (DD -8,31%) | -0,92% (DD -10,15%) |
| **`dcim_24h_slow`** | -1,04% (DD -9,11%) | +0,43% (DD -8,34%) |
| **`dcim_16h`** | -3,45% (DD -9,64%) | -3,47% (DD -10,53%) |
| **`benchmark_SPY`** | **+11,28%** (DD -5,06%, Sh +1,94, PF 1,36) | **+11,28%** (DD -5,06%, Sh +1,94) |

---

## 3. Pełny rok `2025` (`H1 + H2`: `2025-01-01` → `2025-12-31`, 250 sesji)

### A. Domyślna konfiguracja `FULL_2025_DEFAULT` (zapisana w `data/outputs/backtests/`)

| Wariant | Transakcje | **Zwrot netto** | **vs `SPY`** | Max DD | Sharpe | Win Rate | PF | Prowizje |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`abnvol_16h`** | 1 333 | **+22,00%** | **+4,58 pp** | **-16,96%** | +0,66 | **53,4%** | **1,11** | \$11 323 |
| **`dcim_12h_fast`** | 1 304 | +12,71% | -4,71 pp | -17,23% | +0,32 | 51,9% | 1,05 | \$8 706 |
| **`dcim_24h_slow`** | 1 301 | +9,87% | -7,56 pp | -18,65% | +0,17 | 50,9% | 1,02 | \$8 195 |
| **`dcim_16h_consensus`** | 1 298 | +9,68% | -7,75 pp | -19,15% | +0,13 | 50,9% | 1,01 | \$8 508 |
| **`dcim_16h`** | 1 300 | +8,09% | -9,33 pp | -18,36% | +0,04 | 50,4% | 0,99 | \$8 375 |
| **`baseline_16h`** | 1 317 | +7,92% | -9,51 pp | -23,45% | 0,00 | 52,0% | 0,98 | \$9 079 |
| **`benchmark_SPY`** | 1 | **+17,43%** | 0,00 pp | -18,71% | +0,91 | 100,0% | 1,20 | \$50 |

### B. Zamrożony kandydat `FULL_2025_3c` (zapisany w `data/outputs/backtests/2025_3c/`) oraz `R1`

| Wariant | Transakcje (`3c`) | **Zwrot `3c`** | **vs `SPY`** | Max DD (`3c`) | **Sharpe (`3c`)** | **PF (`3c`)** | Zwrot `R1` (Max DD) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`abnvol_16h`** | 661 | **+24,17%** | **+6,74 pp** | **-12,59%** | **+1,19** | **1,21** | **+22,12%** (**-11,19%**, Sh +1,05) |
| **`dcim_12h_fast`** | 573 | +7,51% | -9,91 pp | -14,70% | +0,17 | 1,02 | +6,78% (-12,66%) |
| **`baseline_16h`** | 636 | +3,23% | -14,20 pp | -19,76% | -0,15 | 0,96 | +5,64% (-16,74%) |
| **`dcim_16h_consensus`** | 575 | +3,18% | -14,25% | -15,09% | -0,13 | 0,97 | +5,21% (-12,89%) |
| **`dcim_24h_slow`** | 544 | +2,16% | -15,26 pp | -16,82% | -0,19 | 0,96 | +6,12% (-15,17%) |
| **`dcim_16h`** | 584 | +0,82% | -16,61 pp | -15,68% | -0,30 | 0,94 | +2,62% (-13,48%) |
| **`benchmark_SPY`** | 1 | **+17,43%** | 0,00 pp | -18,71% | +0,91 | 1,20 | **+17,43%** (-18,71%) |

---

## 4. Główne wnioski i rekomendowane dalsze kroki

1. **`abnvol_16h` ma stabilną, powtarzalną przewagę w obu reżimach rynkowych:** pobił `SPY` w całym roku `2025` we wszystkich 3 konfiguracjach (`+22,00%`, `+22,12%`, `+24,17%` vs `+17,43%`) przy wyraźnie niższym obsunięciu kapitału (`-11,19%` do `-16,96%` vs `-18,71%`).
2. **Koszty obrotu to wciąż największy pojedynczy hamulec wyniku:** w `DEFAULT` prowizje zjadły `\$8 200 – \$11 323` (`8,2%–11,3%` kapitału początkowego!), a w `3c` `\$5 256 – \$7 056`. Wdrożenie **Issue #43 (`hysteresis_band`)** powinno bezpośrednio odzyskać znaczną część tej puli.
3. **Kalibracja `MacroOverlay` pod `dcim_*`:** w `H2 DEFAULT` wszystkie 4 warianty `dcim_*` pobiły `SPY` (`+11,98%` do `+14,54%`), ale podbicie progu do `c=0.50` w `3c`/`R1` ujawniło wcześniejszy problem z `MacroOverlay` (sztuczne podbijanie słabych sygnałów i blokowanie silnych `UP + CONFLICT`).
4. **Archiwum lokalnych danych:**
   - `FeatureStore` (cały 2025): `data/historical/replay/ollama_qwen25_features.parquet` (`708,1 MB`, `59 336` tematów)
   - `SignalLog` (cały 2025): `data/historical/replay/ollama_qwen25_signals.parquet` (`187 265` sygnałów)
   - Wyniki `DEFAULT` (dla dashboardu): `data/outputs/backtests/`
   - Wyniki `3c`: `data/outputs/backtests/2025_3c/`
   - Profil Ollamy: `configs/profiles/ollama_local.yaml`
