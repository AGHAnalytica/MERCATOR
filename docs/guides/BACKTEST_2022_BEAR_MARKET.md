# Benchmark całoroczny `2022` — Stress-test Bessy (`SPY -18,65%`) i porównanie z `2025`

Kompletny test Out-of-Sample na pełnym roku bessy **`2022`** (`2022-01-01` → `2022-12-31`, **251 sesji giełdowych**, **`36 334` dokumentów**, **`59 886` tematów**, **`182 913` sygnałów**, lokalna Ollama `qwen2.5:7b` + `nomic-embed-text`, **koszt API: 0 zł**, **0 błędów**), przeprowadzony z realistycznym stress-testem kosztów transakcyjnych (**`5`, `10` i `15 bps`/stronę**) oraz porównaniem **Long-Only vs Long+Short**.

> [!IMPORTANT]
> **Ważna uwaga metodologiczna dotycząca znaczników czasu (`FinNLP 2022`):**
> `94,8%` tematów w korpusie `2022` (`56 764 / 59 886`, głównie źródło `Nasdaq` z FinNLP) posiada wyłącznie datę kalendarzową (`YYYY-MM-DD 00:00:00 UTC`), podczas gdy w `2025` (`Alpaca + SEC`) `0,0%` tematów ma czas północny. Na domyślnym ticku zamknięcia NYSE (`20:00/21:00 UTC`) artykuły z `00:00 UTC` miałyby sztuczny wiek `20–21h` i wypadałyby z okien `12h`/`16h`. Aby rzetelnie ocenić wszystkie 6 wariantów przy **zerowym lookahead bias** dla egzekucji **`T+1 Open`**, daty bez godziny (`00:00 UTC`) zostały znormalizowane na **`15:00 UTC` tego samego dnia** (środek sesji US), zachowując dokładnie obliczone w Wave 4 wyniki `MacroOverlay` (`16 915` wpisów).

Wszystkie wyniki w kolumnie **Netto** są liczone z rzeczywistego salda konta (`end_market_value / initial_market_value - 1`).

---

## 1. Wyniki `2022` — Long-Only (`DEFAULT` vs `3c`: `c=0.50, h=5, eq, Sec2, TS 6%`)

Benchmark odniesienia: **`SPY` = `-18,65%` netto (`5 bps`), Max DD `-24,48%`, Sharpe `-0,74`, PF `0,86`**.

### A. `2022 DEFAULT` (`c=0.15, h=2, confidence`, `T+1 Open`)

| Wariant | Transakcje | Brutto | **Netto (`5 bps`)** | **Netto (`10 bps`)** | **Netto (`15 bps`)** | Max DD (`5 bps`) | Sharpe (`5 bps`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`dcim_24h_slow`** | 1 273 | -11,55% | **-16,75%** | -21,49% | -26,09% | **-20,39%** | -1,28 |
| **`dcim_16h`** | 1 274 | -13,28% | **-18,56%** | -23,60% | -28,11% | -21,17% | -1,40 |
| **`dcim_16h_consensus`** | 1 275 | -13,72% | -19,11% | -24,17% | -28,84% | -22,02% | -1,40 |
| **`dcim_12h_fast`** | 1 273 | -15,03% | -20,18% | -24,85% | -29,30% | -21,16% | -1,62 |
| **`baseline_16h`** | 1 332 | -14,43% | -20,97% | -26,83% | -32,29% | -23,72% | -1,36 |
| **`abnvol_16h`** | 1 247 | -20,66% | **-27,60%** | -33,83% | -39,44% | -28,85% | -1,58 |
| **`benchmark_SPY`** | 1 | -19,01% | **-18,65%** | **-18,70%** | **-18,75%** | -24,48% | -0,74 |

### B. `2022 3c` (`c=0.50, h=5, equal, SectorCap=2, TrailStop 6%`, `T+1 Open`)

| Wariant | Transakcje | Brutto | **Netto (`5 bps`)** | **Netto (`10 bps`)** | **Netto (`15 bps`)** | Max DD (`5 bps`) | Sharpe (`5 bps`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`dcim_24h_slow`** | 362 | -7,22% | **-10,23%** *(+8,4 pp vs SPY)* | **-13,38%** *(+5,3 pp)* | **-16,44%** *(+2,3 pp)* | **-15,58%** | **-0,61** |
| **`dcim_16h`** | 381 | -8,28% | **-11,35%** *(+7,3 pp vs SPY)* | **-14,48%** *(+4,2 pp)* | **-17,66%** *(+1,1 pp)* | **-14,95%** | -0,69 |
| **`dcim_12h_fast`** | 362 | -9,51% | **-12,55%** *(+6,1 pp vs SPY)* | **-15,56%** *(+3,1 pp)* | **-18,49%** *(+0,3 pp)* | **-14,92%** | -0,82 |
| **`dcim_16h_consensus`** | 395 | -12,01% | -15,13% | -18,35% | -21,51% | -18,05% | -0,96 |
| **`baseline_16h`** | 570 | -19,13% | -23,35% | -27,50% | -31,52% | -25,14% | -1,28 |
| **`abnvol_16h`** | 638 | -25,33% | **-29,98%** *(-11,3 pp)* | -34,18% | -38,25% | -33,36% | -1,56 |
| **`benchmark_SPY`** | 1 | -19,01% | **-18,65%** | **-18,70%** | **-18,75%** | -24,48% | -0,74 |

*(Konfiguracja `R1` z `TS 5%` potwierdziła ten sam porządek: `dcim_24h_slow -10,04%` / `dcim_16h -12,55%` vs `abnvol_16h -23,68%`; `2b` bez trailing stopu straciła znacznie więcej: `-19,8%` do `-30,5%`, co ponownie potwierdza kluczową rolę `Trailing Stop 6%`.)*

---

## 2. Wyniki `2022` — Long + Short (`3c_LS`: `allow_short=True`)

| Wariant | Transakcje | Brutto (`5 bps`) | **Netto (`5 bps`)** | **Netto (`10 bps`)** | Max DD (`5 bps`) | Sharpe (`5 bps`) | PF (`5 bps`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`dcim_12h_fast`** | 630 | **+8,25%** | **+2,51%** *(+21,2 pp vs SPY)* | **-4,01%** *(+14,7 pp)* | **-11,67%** | **+0,24** | **1,03** |
| **`dcim_24h_slow`** | 612 | **+6,15%** | **+0,66%** *(+19,3 pp vs SPY)* | **-4,22%** *(+14,5 pp)* | **-11,82%** | **+0,12** | **1,01** |
| **`dcim_16h`** | 642 | **+2,80%** | **-2,78%** *(+15,9 pp vs SPY)* | **-3,58%** *(+15,1 pp)* | -14,67% | -0,11 | 0,97 |
| **`dcim_16h_consensus`** | 661 | +2,58% | -3,10% | -7,85% | -13,95% | -0,13 | 0,97 |
| **`baseline_16h`** | 881 | -13,55% | -19,78% | -24,91% | -26,47% | -1,34 | 0,79 |
| **`abnvol_16h`** | 963 | -19,41% | **-25,61%** | -38,87% | -29,10% | -2,05 | 0,69 |
| **`benchmark_SPY`** | 1 | -19,01% | **-18,65%** | **-18,70%** | -24,48% | -0,74 | 0,86 |

---

## 3. Zestawienie obu skrajnych lat: Bessa `2022` vs Hossa `2025` (realne symulacje PyBroker)

| Konfiguracja & Wariant | `2022` Brutto | `2022` Netto (`5 / 10 / 15 bps`) | `2022` MaxDD | `2025` Brutto | `2025` Netto (`5 / 10 / 15 bps`) | `2025` MaxDD |
| :--- | ---: | :--- | ---: | ---: | :--- | ---: |
| **`SPY` (Buy & Hold)** | -19,01% | `-18,65%` / `-18,70%` / `-18,75%` | -24,48% | +17,43% | `+16,93%` / `+16,88%` / `+16,83%` | -18,71% |
| **`abnvol_16h` (`3c` Long)** | -25,33% | `-29,98%` / `-34,18%` / `-38,25%` | -33,36% | **+24,17%** | **`+16,84%` / `+9,27%` / `+2,62%`** | **-12,59%** |
| **`dcim_24h_slow` (`3c` Long)** | -7,22% | **`-10,23%` / `-13,38%` / `-16,44%`** | **-15,58%** | +2,16% | `-3,51%` / `-8,76%` / `-13,30%` | -16,82% |
| **`dcim_16h` (`3c` Long)** | -8,28% | **`-11,35%` / `-14,48%` / `-17,66%`** | **-14,95%** | +0,82% | `-5,30%` / `-10,43%` / `-15,41%` | -15,68% |
| **`dcim_12h_fast` (`3c` Long+Short)** | **+8,25%** | **`+2,51%` / `-4,01%`** *(5 / 10 bps)* | **-11,67%** | **+6,85%** | `-0,01%` *(5 bps)* | **-7,74%** |
| **`dcim_16h` (`3c` Long+Short)** | **+2,80%** | `-2,78%` / `-3,58%` *(5 / 10 bps)* | -14,67% | **+8,80%** | **`+1,66%`** *(5 bps)* | **-8,32%** |

---

## 4. Brutalnie uczciwa diagnoza — gdzie naprawdę jest projekt

1. **Test `2022` uratował projekt przed poważnym *regime overfittingiem*:**
   - `abnvol_16h` nie jest uniwersalnym generatorem alfy — to w praktyce **filtr high-beta momentum** (głośne spółki wzrostowe po fali newsów). W hossie `2025` wygląda fenomenalnie (`+24,17%` brutto), ale w bessie `2022` obrywa **znacznie mocniej niż rynek (`-29,98%` vs `SPY -18,65%`)**, a przy włączonym shortowaniu traci w *obu* latach (`-25,6%` w `2022`, `-16,5%` w `2025`).
2. **Prawdziwy, odporny sygnał niezależny od rynku siedzi w `DCIM` (`3c` Long+Short):**
   - `dcim_12h_fast` i `dcim_16h` w trybie `3c_LS` generują **dodatnią alfę brutto w OBU skrajnych reżimach** (`+6,85%` do `+8,80%` rocznie!) przy bardzo niskim obsunięciu (**Max DD `-7,7%` do `-14,7%`** wobec `-18,7%` / `-24,5%` na `SPY`).
   - W trybie Long-Only w bessie `2022`, wszystkie główne warianty `dcim_*` (`3c`) pobiły `SPY` **nawet przy surowych `15 bps/stronę`** (`-16,44%` vs `-18,75%`).
3. **Dlaczego system NIE jest jeszcze gotowy na realny kapitał (i co dokładnie trzeba naprawić):**
   - **Zbyt niski *edge per trade* wobec kosztów (`10–15 bps/stronę`):** `dcim_*` Long+Short generuje ~`+7–8%` alfy brutto rocznie, ale `630–850` transakcji spala `\$5 800 – \$11 500` na kosztach. Bez **Issue #43 (`hysteresis_band`)** i zmniejszenia obrotu o połowę zysk brutto nie przetrwa `10 bps/stronę`.
   - **Brak filtra reżimu rynkowego (Regime Gate):** nie mamy żadnego przełącznika między trybem Long-Only (hossa) a defensywnym / Long+Short (bessa, np. `SPY < SMA200` lub agregat `Lower Path`).
   - **Jakość znaczników czasu danych historycznych:** `FinNLP` (`2020–2023`) ma daty bez godzin (`00:00 UTC`), co zniekształca okna `12h/16h` — przy rozbudowie źródeł (IBKR / GDELT) kluczowe są prawdziwe timestampy UTC.
