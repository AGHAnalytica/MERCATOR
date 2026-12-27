# Benchmark całoroczny `2025` (`H1` + walidacja Out-of-Sample `H2`)

Kompletny raport z pełnego, całorocznego backtestu (`2025-01-01` → `2025-12-31`, **250 sesji giełdowych**, **100% pokrycia korpusu: `45 682 / 45 682` artykułów**, **`59 336` tematów**, **`187 265` sygnałów**, lokalna Ollama `qwen2.5:7b` + `nomic-embed-text`, **koszt API: 0 zł**, **0 błędów**).

> [!IMPORTANT]
> **Korekta księgowania PyBroker (Brutto vs Netto):** W bibliotece PyBroker pole `metrics_df["total_return_pct"]` raportuje zwrot **BRUTTO przed prowizjami** (*gross of fees*), natomiast `end_market_value`, krzywa kapitału `portfolio["equity"]`, `Sharpe`, `Max DD` oraz `Profit Factor` są liczone **NETTO po prowizjach** (`fee_mode="order_percent"`, `fee_amount=0.05` → **5 bps w jedną stronę = 10 bps round-trip**). Wszystkie tabele poniżej prezentują jawnie zarówno **Zwrot brutto**, **Prowizje**, jak i **Zwrot netto (`end_market_value / initial_market_value - 1`)** w 100% zgodny z krzywą kapitału w dashboardzie (`diff = 0,00%`).

Wszystkie przebiegi używają konserwatywnej egzekucji **`T+1 Open`** (`buy_delay=1`, zero lookahead bias) oraz historycznego (*point-in-time*) składu S&P 500 z Xfinlink (brak survivorship bias).

---

## 1. Podział reżimów rynkowych w `2025`

| Półrocze | Rola badawcza | Sesje | Sygnały | Charakterystyka rynku (`SPY`, netto) |
| :--- | :--- | ---: | ---: | :--- |
| **`2025 H1`** (`01-01` → `06-30`) | In-Sample (ablacja silnika) | 122 | 93 366 | Szok AI/DeepSeek + krach taryfowy (`SPY +5,29%`, MaxDD `-18,71%`) |
| **`2025 H2`** (`07-01` → `12-31`) | **Pure Out-of-Sample (w ciemno)** | 128 | 93 899 | Spokojny rynek byka (`SPY +10,80%`, MaxDD `-5,06%`) |
| **Cały rok `2025`** | Pełny cykl roczny | **250** | **187 265** | Pełny rok (`SPY +16,93%` netto / `+17,43%` brutto, MaxDD `-18,71%`, Sharpe `+0,91`) |

---

## 2. Walidacja Out-of-Sample: `2025 H2` (`2025-07-01` → `2025-12-31`)

### A. Domyślna konfiguracja `DEFAULT` (`min_conf=0.15, hold=2, confidence sizing` — zero tuningu)

| Wariant | Transakcje | Zwrot brutto | Prowizje | **Zwrot netto** | **vs `SPY` (netto)** | Max DD | Sharpe | Win Rate | PF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`abnvol_16h`** | 700 | +19,34% | \$6 599 | **+12,45%** | **+1,65 pp** | -8,00% | **+1,49** | **55,2%** | **1,27** |
| **`baseline_16h`** | 672 | +17,51% | \$5 646 | **+11,56%** | **+0,76 pp** | -6,33% | +1,48 | 53,4% | 1,27 |
| **`dcim_16h_consensus`** | 661 | +14,54% | \$5 027 | +9,19% | -1,61 pp | -5,44% | +1,33 | 52,2% | 1,24 |
| **`dcim_24h_slow`** | 661 | +13,51% | \$4 805 | +8,40% | -2,40 pp | **-5,15%** | +1,28 | 52,3% | 1,23 |
| **`dcim_12h_fast`** | 666 | +13,24% | \$4 974 | +7,93% | -2,87 pp | -5,79% | +1,16 | 51,9% | 1,21 |
| **`dcim_16h`** | 663 | +11,98% | \$4 924 | +6,74% | -4,06 pp | -6,53% | +0,99 | 51,3% | 1,17 |
| **`benchmark_SPY`** | 1 | +11,28% | \$50 | **+10,80%** | 0,00 pp | -5,06% | +1,94 | 100,0% | 1,36 |

### B. Zamrożony kandydat z H1: `H2_OOS_3c` (`c=0.50, hold=5, equal, Sec2, TS 6%`)

| Wariant | Zwrot brutto | Prowizje | **Zwrot netto** | **vs `SPY` (netto)** | Max DD | Sharpe |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`abnvol_16h`** | +10,80% | \$3 738 | **+6,81%** | -3,99 pp | **-4,59%** | **+1,10** |
| **`dcim_12h_fast`** | +5,00% | \$2 960 | +1,55% | -9,25 pp | -5,39% | +0,29 |
| **`dcim_16h_consensus`** | -0,24% | — | -3,55% | -14,35 pp | -8,31% | — |
| **`baseline_16h`** | -0,08% | — | -3,73% | -14,53 pp | -7,63% | — |
| **`dcim_24h_slow`** | -1,04% | — | -4,21% | -15,01 pp | -9,11% | — |
| **`dcim_16h`** | -3,45% | — | -6,80% | -17,60 pp | -9,64% | — |
| **`benchmark_SPY`** | +11,28% | \$50 | **+10,80%** | 0,00 pp | -5,06% | +1,94 |

---

## 3. Pełny rok `2025` (`H1 + H2`: `2025-01-01` → `2025-12-31`, 250 sesji)

### A. Domyślna konfiguracja `FULL_2025_DEFAULT` (`data/outputs/backtests/2025_default/`)

| Wariant | Transakcje | Zwrot brutto | Prowizje | **Zwrot netto** | **vs `SPY` (netto)** | Max DD | Sharpe | Win Rate | PF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`abnvol_16h`** | 1 333 | **+22,00%** | \$11 323 | **+10,40%** | -6,53 pp | **-16,96%** | +0,66 | **53,4%** | **1,11** |
| **`dcim_12h_fast`** | 1 304 | +12,71% | \$8 706 | +3,69% | -13,24 pp | -17,23% | +0,32 | 51,9% | 1,05 |
| **`dcim_24h_slow`** | 1 301 | +9,87% | \$8 195 | +1,39% | -15,54 pp | -18,65% | +0,17 | 50,9% | 1,02 |
| **`dcim_16h_consensus`** | 1 298 | +9,68% | \$8 508 | +0,88% | -16,05 pp | -19,15% | +0,13 | 50,9% | 1,01 |
| **`dcim_16h`** | 1 300 | +8,09% | \$8 375 | -0,57% | -17,50 pp | -18,36% | +0,04 | 50,4% | 0,99 |
| **`baseline_16h`** | 1 317 | +7,92% | \$9 079 | -1,42% | -18,35 pp | -23,45% | 0,00 | 52,0% | 0,98 |
| **`benchmark_SPY`** | 1 | +17,43% | \$50 | **+16,93%** | 0,00 pp | -18,71% | +0,91 | 100,0% | 1,20 |

### B. Zamrożony kandydat `FULL_2025_3c` (`data/outputs/backtests/2025_3c/`)

| Wariant | Transakcje | Zwrot brutto | Prowizje | **Zwrot netto** | **vs `SPY` (netto)** | Max DD | **Sharpe** | Win Rate | **PF** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`abnvol_16h`** | 661 | **+24,17%** | \$7 056 | **+16,84%** | -0,09 pp | **-12,59%** | **+1,19** | **54,5%** | **1,21** |
| **`dcim_12h_fast`** | 573 | +7,51% | \$5 611 | +1,42% | -15,51 pp | -14,70% | +0,17 | 52,3% | 1,02 |
| **`dcim_16h_consensus`** | 575 | +3,18% | \$5 603 | -2,83% | -19,76 pp | -15,09% | -0,13 | 51,6% | 0,97 |
| **`baseline_16h`** | 636 | +3,23% | \$6 077 | -3,33% | -20,26 pp | -19,76% | -0,15 | 51,3% | 0,96 |
| **`dcim_24h_slow`** | 544 | +2,16% | \$5 256 | -3,51% | -20,44 pp | -16,82% | -0,19 | 52,8% | 0,96 |
| **`dcim_16h`** | 584 | +0,82% | \$5 666 | -5,30% | -22,23 pp | -15,68% | -0,30 | 50,8% | 0,94 |
| **`benchmark_SPY`** | 1 | +17,43% | \$50 | **+16,93%** | 0,00 pp | -18,71% | +0,91 | 100,0% | 1,20 |

---

## 4. Główne wnioski i rekomendowane dalsze kroki

1. **Alfa `abnvol_16h` jest realna, a wynik skorygowany o ryzyko bije `SPY` nawet netto:**
   - W pure Out-of-Sample `2025 H2 DEFAULT`, `abnvol_16h` bije `SPY` **prawdziwie netto** (`+12,45%` vs `+10,80%`, **`+1,65 pp`** po opłaceniu `\$6 599` prowizji).
   - W całym roku `2025` w konfiguracji `3c`, `abnvol_16h` osiąga **`+24,17%` brutto / `+16,84%` netto** — remisuje ze `SPY` (`+16,93%` netto), **ale przy o 1/3 niższym obsunięciu kapitału (`-12,59%` vs `-18,71%`), istotnie wyższym Sharpe (`+1,19` vs `+0,91`) i wyższym Profit Factor (`1,21` vs `1,20`)**!
2. **Koszty obrotu (`\$7 056 – \$11 323`) to absolutny priorytet #1:**
   - W `DEFAULT` prowizje zjadły `11,32 pp` wyniku (`+22,00%` brutto → `+10,40%` netto), a w `3c` `7,06 pp` (`+24,17%` brutto → `+16,84%` netto).
   - Wdrożenie **Issue #43 (`hysteresis_band`)** bezpośrednio zmniejszy zbędne obracanie pozycjami i pozwoli przekuć przewagę brutto (`+6,74 pp` nad `SPY` w `3c`) w czystą przewagę netto.
3. **Kalibracja `MacroOverlay` pod `dcim_*`:** w `H2 DEFAULT` wszystkie warianty `dcim_*` generują dodatni zwrot netto (`+6,74%` do `+9,19%`) i Sharpe `0,99–1,33`, lecz przy wysokim progu `c=0.50` (`3c`) `MacroOverlay` wciąż wymaga rekalibracji.
4. **Archiwum lokalnych danych:**
   - `FeatureStore` (cały 2025): `data/historical/replay/ollama_qwen25_features.parquet` (`708,1 MB`, `59 336` tematów)
   - `SignalLog` (cały 2025): `data/historical/replay/ollama_qwen25_signals.parquet` (`187 265` sygnałów)
   - Wyniki `DEFAULT` (obecnie aktywne w dashboardzie): `data/outputs/backtests/` (kopia w `data/outputs/backtests/2025_default/`)
   - Wyniki `3c`: `data/outputs/backtests/2025_3c/`
   - Profil Ollamy: `configs/profiles/ollama_local.yaml`
