# Benchmark 6-miesięczny `2025 H1` i badanie ablacyjne silnika (branch `six-months-backtesting`)

Kompletne wyniki 6-miesięcznego backtestu (`2025-01-01` → `2025-06-30`, **122 sesje**, **651–654 spółek PIT S&P 500**, **`22 868` artykułów**, **`29 477` tematów**, **`93 366` sygnałów**, lokalna Ollama `qwen2.5:7b` + `nomic-embed-text`, **koszt API: 0 zł**) oraz analiza krok po kroku wpływu poprawek silnika (bez Issue #43 `hysteresis_band`).

Okres `2025 H1` obejmuje pełen przekrój reżimów rynkowych: szok sektorowy AI/DeepSeek (styczeń), krach taryfowy „Liberation Day” (`SPY` MaxDD `-18,71%`, marzec–kwiecień) oraz odbicie V-kształtne + dwa pełne sezony wyników.

---

## 1. Wyniki bazowe `2025 H1` (domyślne ustawienia PRZED poprawkami silnika)

| Wariant | Transakcje | Gross | Prowizje | **Net** | vs `SPY` | Max DD | Sharpe | Win Rate | PF | Śr. kapitał |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`benchmark_SPY`** | 1 | +5,40% | \$102 | **+5,29%** | 0,00 pp | -18,71% | +0,55 | 100,0% | 1,10 | 98,9% |
| **`abnvol_16h`** | 629 | **+7,30%** | \$4 824 | **+2,48%** | -2,81 pp | **-16,96%** | -0,19 | 52,6% | 0,95 | 73,9% |
| **`dcim_12h_fast`** | 636 | +3,96% | \$3 893 | **+0,06%** | -5,23 pp | **-17,23%** | -0,48 | 52,4% | 0,90 | 64,9% |
| **`dcim_24h_slow`** | 636 | +2,51% | \$3 674 | -1,16% | -6,45 pp | -18,65% | -0,60 | 51,1% | 0,88 | 62,5% |
| **`dcim_16h`** | 633 | +2,29% | \$3 765 | -1,48% | -6,77 pp | -18,36% | -0,64 | 50,7% | 0,88 | 64,2% |
| **`dcim_16h_consensus`** | 634 | — | — | -2,17% | -7,47 pp | -19,15% | -0,73 | 50,5% | 0,86 | — |
| **`baseline_16h`** | 641 | **-2,37%** | \$4 076 | **-6,44%** | -11,74 pp | -23,45% | -1,19 | 50,9% | 0,79 | 71,3% |

**Kluczowe obserwacje z bazowego przebiegu:**
1. Wszystkie 5 wariantów DCIM / AbnVol zdecydowanie pobiło `baseline_16h` (`+4,3` do `+8,9 pp` netto; `abnvol_16h` pobił `SPY` brutto `+7,30%` vs `+5,40%` przy zaledwie `73,9%` zaangażowania kapitału).
2. Nadmierny obrót (`~635` transakcji w 122 sesje) spalił **`$3 674 – $4 824`** (`3,7%–4,8%` portfela) na samych prowizjach.
3. Dekompozycja czasowa (`n = 12 420` obserwacji): na silnych sygnałach (`conf >= 0.75`) w dniu `T` i overnight (`Tc → T+1o`) działa czyste momentum (`UP`: `+4,05%` + `+0,23%` vs `DOWN`: `-5,55%` `-0,41%`), a po otwarciu `T+1` wyprzedane `DOWN >= 0.75` silnie odbijają (*mean reversion*: `+1,04%` w 2d, `+1,67%` w 5d).
4. `MacroOverlay` na 6 miesiącach (`n = 5 073` sygnałów `UP` w `dcim_16h`): `UP + macro=CONFLICT` (`n=137`) osiągnął **`+1,10%` (2d) / `+1,31%` (5d, hit `61,3%`)** wobec `-0,09%` / `+0,09%` dla `UP + macro=AGREE` — spółki z silnymi pozytywnymi newsami w trakcie rynkowej paniki dają najwyższą alfę.

---

## 2. Badanie ablacyjne krok po kroku (6 miesięcy `2025 H1`, bez Issue #43)

> [!NOTE]
> W sekcji 1 (`Wyniki bazowe`) kolumna **Net** pochodzi z rzeczywistego salda konta (`end_market_value`, netto po prowizjach). W sekcji 2 (`1a–4d`) procentowy zwrot pochodzi z pola PyBroker `total_return_pct` (**brutto przed prowizjami**), natomiast `Max DD`, `Sharpe` i `PF` są już **netto po prowizjach** (dla przykładu w `3c` dla `abnvol_16h`: `+11,43%` brutto, `\$3 007` prowizji → **`+8,51%` netto** wobec `SPY +5,37%` netto).

Benchmark odniesienia: **`SPY` = `+5,29%` netto, MaxDD `-18,71%`, Sharpe `+0,55`, PF `1,10`**.

### Część A — Konserwatywna egzekucja `T+1 Open` (`buy_delay=1`)

| Eksperyment | `abnvol_16h` | `dcim_12h_fast` | `dcim_16h` |
| :--- | :--- | :--- | :--- |
| **0. Baseline** (`c.15, h2, conf`) | +2,48% (629 tr, fee \$4 824, DD -16,96%, Sh -0,19, PF 0,95) | +0,06% (636 tr, fee \$3 893, DD -17,23%, Sh -0,48, PF 0,90) | -1,48% (633 tr, fee \$3 765, DD -18,36%, Sh -0,64, PF 0,88) |
| **1a.** `c.50, h3, equal` | **+6,12%** (459 tr, fee \$4 296, DD -18,14%, Sh +0,27, PF 1,03) | **+5,42%** (400 tr, fee \$3 804, DD -18,48%, Sh +0,26, PF 1,03) | **+5,81%** (402 tr, fee \$3 792, DD -19,39%, Sh +0,30, PF 1,04) |
| **1b.** `c.50, h5, equal` | +3,49% (345 tr, fee \$3 204, DD -21,03%, Sh +0,15, PF 1,01) | -6,66% (283 tr, fee \$2 529, DD -21,01%, Sh -0,90, PF 0,84) | +0,83% (288 tr, fee \$2 677, DD -21,18%, Sh -0,09, PF 0,97) |
| **1c.** `c.60, h5, equal` | **+6,96%** (333 tr, fee \$3 150, DD -19,14%, Sh +0,49, PF 1,07) | -2,46% (254 tr, fee \$2 311, DD -18,05%, Sh -0,42, PF 0,92) | -2,50% (244 tr, fee \$2 191, DD -20,24%, Sh -0,42, PF 0,91) |
| **2a.** `1b + SectorCap=2` | **+8,03%** (293 tr, fee \$2 829, DD -17,01%, Sh +0,69, PF 1,12) | -0,70% (260 tr, fee \$2 392, DD -18,75%, Sh -0,28, PF 0,94) | +1,35% (266 tr, fee \$2 492, DD -18,20%, Sh -0,01, PF 0,98) |
| **2b.** `1a + SectorCap=2` | **+11,94%** (382 tr, fee \$3 804, DD **-11,62%**, Sh **+1,07**, PF **1,18**) | -1,66% (341 tr, fee \$3 211, DD -16,82%, Sh -0,53, PF 0,90) | +3,26% (342 tr, fee \$3 315, DD **-15,56%**, Sh +0,07, PF 1,00) |
| **3a.** `2a + StopLoss 5%` | +5,79% (309 tr, fee \$2 936, DD -14,82%, Sh +0,45, PF 1,07) | +2,58% (275 tr, fee \$2 643, DD -14,21%, Sh +0,04, PF 0,99) | +4,39% (275 tr, fee \$2 657, DD -14,30%, Sh +0,30, PF 1,04) |
| **3b.** `2a + StopLoss 7%` | +4,83% (298 tr, fee \$2 804, DD -16,83%, Sh +0,34, PF 1,05) | +0,39% (270 tr, fee \$2 522, DD -16,52%, Sh -0,23, PF 0,95) | +2,26% (272 tr, fee \$2 592, DD -17,10%, Sh +0,02, PF 0,99) |
| **3c.** `2a + TrailStop 6%` | **+11,43%** (306 tr, fee \$3 007, DD **-12,59%**, Sh **+1,19**, PF **1,22**) | +3,28% (278 tr, fee \$2 675, DD **-14,70%**, Sh +0,13, PF 1,01) | **+6,04%** (278 tr, fee \$2 700, DD **-15,68%**, Sh +0,50, PF 1,07) |

### Część B — Egzekucja MOC bez lookahead biasu (newsy `<= 15:45 NY` → zamknięcie dnia `T`)

| Eksperyment (`execution_mode="moc"`) | `abnvol_16h` | `dcim_12h_fast` | `dcim_16h` |
| :--- | :--- | :--- | :--- |
| **4a.** `MOC c.50, h3, eq, Sec2` | **+8,15%** (371 tr, fee \$3 654, DD **-13,18%**, Sh +0,60, PF 1,10) | -0,83% (338 tr, fee \$3 168, DD -20,59%, Sh -0,42, PF 0,91) | **+5,86%** (341 tr, fee \$3 344, DD -18,18%, Sh +0,38, PF 1,05) |
| **4b.** `MOC c.50, h5, eq, Sec2` | +2,20% (291 tr, fee \$2 752, DD -17,49%, Sh +0,01, PF 0,99) | +4,66% (273 tr, fee \$2 614, DD -20,35%, Sh +0,31, PF 1,04) | +3,43% (268 tr, fee \$2 555, DD -21,06%, Sh +0,20, PF 1,02) |
| **4c.** `MOC c.60, h5, eq, Sec2` | +3,14% (285 tr, fee \$2 717, DD -17,83%, Sh +0,14, PF 1,01) | **+7,81%** (220 tr, fee \$2 253, DD **-16,32%**, Sh **+0,82**, PF **1,14**) | **+10,45%** (215 tr, fee \$2 208, DD **-16,69%**, Sh **+1,19**, PF **1,21**) |
| **4d.** `MOC c.50, h5, eq, Sec2, SL7%` | +0,95% (294 tr, fee \$2 764, DD -18,64%, Sh -0,15, PF 0,96) | +4,39% (282 tr, fee \$2 721, DD -20,48%, Sh +0,29, PF 1,04) | +1,90% (274 tr, fee \$2 593, DD -21,47%, Sh +0,02, PF 0,99) |

---

## 3. Wnioski z badania ablacyjnego i plan walidacji Out-of-Sample

1. **Limit sektorowy GICS (`max_positions_per_sector=2`) działa bezdyskusyjnie**: w każdym porównaniu (`1b → 2a`, `1a → 2b`) wyraźnie ściął Max Drawdown (`-2` do `-6,5 pp`!) i poprawił zwrot skorygowany o ryzyko.
2. **Trailing stop (`stop_trailing_pct=6.0`) okazał się zdecydowanie lepszy od sztywnego stop-lossa**: w `3c` jednocześnie poprawił **wszystkie trzy warianty** — `abnvol_16h` osiągnął **`+11,43%` (Sharpe `+1,19`, PF `1,22`, MaxDD `-12,59%` vs `-18,71%` dla `SPY`)**, a `dcim_16h` pobił `SPY` (`+6,04%`, MaxDD `-15,68%`).
3. **Egzekucja MOC (`15:45 NY → Day T Close`) uwalnia pełny potencjał `dcim_16h`**: w konfiguracji `4c` (`c>=0.60, h=5, Sec2`) `dcim_16h` zrobił **`+10,45%` netto (prawie 2× `SPY`!)**, Sharpe **`+1,19`**, PF **`1,21`**, MaxDD **`-16,69%`**, przy zaledwie `215` transakcjach.
4. **Rygor metodologiczny (ważne!)**: te 13 konfiguracji było badanych *in-sample* na `2025 H1`. Aby uniknąć przeuczenia (*overfittingu*), należy **zamrozić maksymalnie 2 kandydatów** (`3c`: `T+1 Open + c.50 + h5 + equal + Sec2 + TrailStop 6%` oraz `4c`: `MOC + c.60 + h5 + equal + Sec2`) i przetestować je **w ciemno (*out-of-sample*)** na `2025 H2` albo na pełnych latach `2020–2024` po dodaniu danych IBKR + GDELT (oraz po wdrożeniu `hysteresis_band` z Issue #43).

---

## 4. Tura 2 — Testy stabilności (*plateau*), ablacja `MacroOverlay`, `MOC + TrailStop` i filtr *anti-chase*

Benchmark odniesienia: **`SPY` = `+5,29%`, MaxDD `-18,71%`, Sharpe `+0,55`, PF `1,10`**.

### A. Stabilność (*plateau*) wokół `3c` (`T+1 Open`, `c.50`, `equal`, `Sec2`)

| Konfiguracja | `abnvol_16h` | `dcim_12h_fast` | `dcim_16h` |
| :--- | :--- | :--- | :--- |
| **`R1` (`h5, TS 5%, max10`)** | **+12,74%** (312 tr, DD **-11,19%**, Sh **+1,39**, PF **1,25**) | +5,05% (285 tr, DD **-12,66%**, Sh +0,37, PF 1,05) | **+7,66%** (287 tr, DD **-13,48%**, Sh **+0,74**, PF **1,12**) |
| **`3c` (`h5, TS 6%, max10`)** | **+11,43%** (306 tr, DD **-12,59%**, Sh **+1,19**, PF **1,22**) | +3,28% (278 tr, DD **-14,70%**, Sh +0,13, PF 1,01) | **+6,04%** (278 tr, DD **-15,68%**, Sh +0,50, PF 1,07) |
| `R3` (`h3, TS 6%, max10`) | **+11,65%** (385 tr, DD **-12,60%**, Sh **+1,10**, PF **1,19**) | -0,69% (350 tr, DD -18,29%, Sh -0,48, PF 0,91) | +2,22% (351 tr, DD -16,13%, Sh -0,10, PF 0,97) |
| `R4` (`h5, TS 6%, max15`) | **+7,29%** (334 tr, DD **-9,97%**, Sh **+0,98**, PF **1,16**) | +2,16% (319 tr, DD **-12,19%**, Sh +0,06, PF 1,00) | +2,66% (318 tr, DD **-12,99%**, Sh +0,15, PF 1,02) |
| `R2` (`h5, TS 8%, max10`) | +4,40% (300 tr, DD -17,15%, Sh +0,29, PF 1,04) | -3,14% (270 tr, DD -18,43%, Sh -0,70, PF 0,88) | +0,81% (271 tr, DD -18,56%, Sh -0,16, PF 0,96) |

### B. Ablacja `MacroOverlay` (16:00 NY, `T+1 Open`, identyczne cechy `FeatureStore`)

| Konfiguracja | `abnvol_16h` | `dcim_12h_fast` | `dcim_16h` |
| :--- | :--- | :--- | :--- |
| `B1`: `3c` **Z `MacroOverlay`** | **+11,43%** (DD -12,59%, Sh +1,19, PF 1,22) | +3,28% (DD -14,70%, Sh +0,13, PF 1,01) | +6,04% (DD -15,68%, Sh +0,50, PF 1,07) |
| **`B2`**: `3c` **BEZ `MacroOverlay`** | +8,79% (DD -14,41%, Sh +0,82, PF 1,14) | **+5,65%** (DD -15,25%, Sh +0,48, PF 1,07) | **+10,27%** (DD **-14,07%**, Sh **+1,07**, PF **1,18**) |
| `B3`: `2b` **Z `MacroOverlay`** | **+11,94%** (DD -11,62%, Sh +1,07, PF 1,18) | -1,66% (DD -16,82%, Sh -0,53, PF 0,90) | +3,26% (DD -15,56%, Sh +0,07, PF 1,00) |
| **`B4`**: `2b` **BEZ `MacroOverlay`** | **+11,90%** (DD -11,50%, Sh +1,03, PF 1,18) | **+4,74%** (DD -14,50%, Sh +0,27, PF 1,03) | **+10,33%** (DD **-14,84%**, Sh **+0,99**, PF **1,17**) |

### C. Egzekucja `MOC 15:45 NY` + `Trailing Stop 6%` (`SecCap=2`)

| Konfiguracja | `abnvol_16h` | `dcim_12h_fast` | `dcim_16h` |
| :--- | :--- | :--- | :--- |
| `C1` (`MOC c.60, h5, Sec2`) | +3,14% (285 tr, DD -17,83%, Sh +0,14, PF 1,01) | **+7,81%** (220 tr, DD -16,32%, Sh +0,82, PF 1,14) | **+10,45%** (215 tr, DD -16,69%, Sh +1,19, PF 1,21) |
| **`C2` (`MOC c.60, h5, Sec2, TS 6%`)** | +3,30% (290 tr, DD -15,33%, Sh +0,14, PF 1,01) | **+9,37%** (226 tr, DD **-12,85%**, Sh **+1,10**, PF **1,20**) | **+11,99%** (223 tr, DD **-13,12%**, Sh **+1,48**, PF **1,29**) |
| `C3` (`MOC c.50, h5, Sec2, TS 6%`) | +5,07% (302 tr, DD -15,68%, Sh +0,33, PF 1,04) | **+7,07%** (290 tr, DD -17,15%, Sh +0,61, PF 1,10) | **+7,97%** (287 tr, DD -16,38%, Sh +0,72, PF 1,12) |
| `C4` (`MOC c.50, h3, Sec2, TS 6%`) | +3,11% (376 tr, DD -15,93%, Sh +0,00, PF 0,99) | **+8,31%** (343 tr, DD -17,00%, Sh +0,71, PF 1,12) | **+6,44%** (353 tr, DD -17,90%, Sh +0,44, PF 1,07) |

### D. Filtr *anti-chase* (odrzucenie `UP` po wzroście dnia `T` > `+5%` / `+3%`)

- **Odrzucony empirycznie**: pogorszył wyniki wszystkich wariantów (`abnvol_16h`: `+11,43% → +7,41%`, `dcim_16h`: `+6,04% → -2,21%`) — odcina najsilniejsze zaskoczenia wynikowe (PEAD), które kontynuują trend przez kolejne 3–5 dni.

### Podsumowanie Tury 2 — dwa zamrożone kandydaty na walidację Out-of-Sample (`2025 H2` / `2020–2024`)
1. **Kandydat `T+1 Open` (`R1` / `3c`)**: `min_confidence=0.50`, `holding_period_bars=5`, `position_sizing="equal"`, `max_positions_per_sector=2`, `stop_trailing_pct=5.0..6.0` → **`abnvol_16h`: `+12,74%`, Sharpe `+1,39`, PF `1,25`, MaxDD `-11,19%`** (oraz **`dcim_16h` bez `MacroOverlay`: `+10,27%`, Sharpe `+1,07`, PF `1,18`**).
2. **Kandydat `MOC 15:45 NY` (`C2`)**: `min_confidence=0.60`, `holding_period_bars=5`, `position_sizing="equal"`, `max_positions_per_sector=2`, `stop_trailing_pct=6.0`, `execution_mode="moc"` → **`dcim_16h`: `+11,99%`, Sharpe `+1,48`, PF `1,29`, MaxDD `-13,12%`** (i `dcim_12h_fast`: `+9,37%`, Sharpe `+1,10`, PF `1,20`).
3. **Kluczowa lekcja architektoniczna o `MacroOverlay`**: w obecnej formie `macro_align_bonus=0.25` / `macro_conflict_penalty=0.5` pomaga bardzo selektywnemu `abnvol_16h`, ale wyraźnie szkodzi `dcim_*` (`-4,2` do `-7,1 pp`!), bo podbija słabe zatłoczone sygnały ponad próg `0.50` i tłumi silne sygnały `UP + CONFLICT`. Przed wdrożeniem pełnego backtestu warto przetestować rekalibrację `macro_align_bonus: 0.0` lub użycie `LowerPath` jako filtra ekspozycji całego portfela zamiast mnożnika per spółka.
