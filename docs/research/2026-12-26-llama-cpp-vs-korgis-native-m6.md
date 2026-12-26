# Report Benchmark Qwen4-35B-A3B su Apple M6 (32 GiB): `llama.cpp` vs Korgis Native

**Data:** 2026-12-26  
**Run ID:** `qwen4-llama-20261226-151746-59221`  
**Stato:** `screen_complete_review_required` (esplorativo — `warning_override_exploratory`)  
**Verdetto sintetico:** `llama.cpp` 1.2.0 Metal (`mmap`, senza MTP) è **2,0×–2,5× più veloce** di Korgis Native (`static 2 GiB`, MTP OFF) e **1,4×–1,7× più veloce** anche di Korgis Native con MTP ON. Korgis Native usa però **2,1×–2,6× meno RAM residente** (`6,9–7,1 GiB` sempre a pressione `1`, contro `14,6–18,3 GiB` con picchi a pressione `2` in `llama.cpp`). La causa dominante del divario è architetturale/di residenza: `llama.cpp` mappa tutti i layer su Metal (`42/42`), mentre Korgis Native esegue SSD streaming con cache da 2 GiB (`123–127 GiB` di `pread` per una singola risposta di codice da 512 token).

> [!IMPORTANT]
> **Impatto sulle priorità:** questo risultato non qualifica né una release né una sconfitta definitiva dei kernel Metal di Korgis Native. Dimostra invece che **il collo di bottiglia numero 1 oggi è la cache/residenza da 2 GiB in streaming**, non il singolo kernel GPU. Il prossimo esperimento P0 ad alto impatto è testare **Korgis Native con residenza ampia / `mmap` (o senza `--ssd-streaming`)** sia MTP OFF sia MTP ON sullo stesso `llama.cpp`.

---

## 1. Identità, ambiente e riproducibilità

| Parametro | Valore |
|---|---|
| **Host** | Mac mini `Mac18,5` (Apple M6, 12 GPU cores, 12 CPU cores: 2 Super / 4 P / 6 E), **32 GiB** memoria unificata |
| **macOS** | `27.0.1` |
| **Load average iniziale** | `3.32, 3.54, 3.94` |
| **Swap iniziale (prima del run)** | `15,82 GiB` (`16.985.227.264` byte all'avvio di Round 1) |
| **Modello (identico per tutti gli arm)** | `Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf` |
| **Dimensione / SHA-256 GGUF** | `66.253.568.128` byte (~61,70 GiB, incl. encoder vision non usato) · `9f4ec1d7a5d00d838ff14ba914076367dd5fa9e58bcb502d0b958de1673ba956` |
| **Verifica hash modello** | Singola lettura `darwin_f_nocache` in `29,14 s` |
| **Korgis Native revisione** | `4190e5805a65326de26e7f46e733bb6fee815299` (`main`), binario `mtp-obs-ea65616-20261226-143033` |
| **Korgis Native SHA-256 (`ds4-server`)** | `7f8f11cdaa0c9181c5769f80809bdb773a92ca71988437e3745b3bc48f3d837b` |
| **`llama.cpp` versione** | `1.2.0` (build `13368`, commit `7b923e60a`, AppleClang `21.0.0.21000401`, Darwin arm64) |
| **`llama-server` SHA-256** | `7753b80cb1d28880069e09c339eff2cc03e9329fb00c305c97e7d417dd56bedf` |
| **Benchmark script SHA-256** | `53f8e3c8dd17b5cbd23ee7fa88695a9b3c66435839811a1edcf5860fbcdd1a02` (`--force`, `-lv 4`) |
| **Configurazione comune** | `ctx = 4096`, `1` sessione, loopback HTTP, generazione **greedy** (`temp=0`, `seed=42`), thinking **disabilitato** |
| **Schedule (24 richieste misurate)** | Round 1: `llama_off → native_off → native_adaptive` · Round 2: `native_adaptive → native_off → llama_off` |
| **Policy memoria** | `warning_override_exploratory` (`pressure_level == 2` ammesso con log warning; `pressure_level == 4` arresto immediato) |

### Configurazione effettiva dei tre motori

```mermaid
flowchart LR
  subgraph L["llama_off (llama.cpp 1.2.0)"]
    L1["load-mode: mmap"] --> L2["42/42 layer su MTL0"]
    L2 --> L3["CPU_Mapped: 970 MiB + 38.15 GiB n-gram"]
    L3 --> L4["RSS picco: 14.6-18.3 GiB"]
  end
  subgraph N["native_off / native_adaptive (Korgis Native)"]
    N1["ssd-streaming + 2 GiB cache (701 esperti)"] --> N2["4 worker pread Utility (QoS 17)"]
    N2 --> N3["MTP OFF o Adaptive (98k/248k)"]
    N3 --> N4["RSS picco: 6.9-7.1 GiB"]
  end
```

- **`llama_off`:** `-c 4096 -np 1 --jinja --reasoning off --spec-type none --no-mmproj --cache-ram 0 --no-warmup --load-mode mmap -lv 4`. I tensori `blk.40.*` (MTP) sono ignorati a causa di `--spec-type none`. Buffer Metal allocati: `KV = 80 + 20 MiB`, `MTL0 compute = 123,83 MiB`, `CPU compute = 21,19 MiB`.
- **`native_off`:** profilo `static2` (`--metal --ssd-streaming --ssd-streaming-cache-experts 2GB --prefill-chunk 128 --ctx 4096`), `4` worker `pread` Utility (QoS `17`, relative `0`), `701` esperti residenti, `DS4_KN_REQ_TELEMETRY=1`, MTP spento.
- **`native_adaptive`:** identico a `native_off`, con `--mtp --mtp-timing --mtp-exact-sampling` e vocabolario draft `adaptive` (`98.304` / `248.320` righe).

---

## 2. Sintesi comparativa (mediane warm HTTP, tutti i finish)

| Workload (budget) | `llama_off` | `native_off` | `native_adaptive` | Rapporto tempo `native_off / llama` | Rapporto tempo `native_adapt / llama` | Rapporto decode `native_adapt / llama` |
|---|---:|---:|---:|---:|---:|---:|
| **`chat-it-short`** (128 tok) | **5,61 s** · `23,71 tok/s` · TTFT `0,25 s` | 11,34 s · `11,91 tok/s` · TTFT `0,67 s` | 9,56 s · `14,39 tok/s` · TTFT `0,73 s` | `2,02×` [2,02–2,02] | `1,70×` [1,67–1,74] | `0,61×` [0,59–0,62] |
| **`code-long-greedy`** (512 tok) | **21,79 s** · `24,11 tok/s` · TTFT `0,57 s` | 48,94 s · `10,79 tok/s` · TTFT `1,52 s` | 32,00 s · `16,68 tok/s` · TTFT `1,26 s` | `2,25×` [2,19–2,30] | `1,47×` [1,41–1,53] | `0,69×` [0,67–0,71] |
| **`prose-it-greedy`** (384 tok) | **16,18 s** · `24,07 tok/s` · TTFT `0,26 s` | 34,17 s · `11,59 tok/s` · TTFT `1,07 s` | 26,79 s · `14,93 tok/s` · TTFT `1,13 s` | `2,11×` [2,05–2,17] | `1,66×` [1,60–1,72] | `0,62×` [0,60–0,64] |
| **`json-structured`** (256 tok, `stop`) | **4,62 s** · `23,54 tok/s` · TTFT `0,28 s` | 11,25 s · `9,56 tok/s` · TTFT `1,20 s` | 7,49 s · `15,50 tok/s` · TTFT `1,29 s` | `2,44×` [2,34–2,54] | `1,62×` [1,55–1,69] | `0,66×` [0,62–0,70] |

```mermaid
xychart-beta
    title "Decode mediano (tok/s) su Mac M6 32 GiB"
    x-axis ["chat-it-short", "code-long-greedy", "prose-it-greedy", "json-structured"]
    y-axis "tok/s" 0 --> 28
    bar [23.71, 24.11, 24.07, 23.54]
    bar [11.91, 10.79, 11.59, 9.56]
    bar [14.39, 16.68, 14.93, 15.50]
```

*(Ordine barre: `llama_off`, `native_off`, `native_adaptive`.)*

### Confronto interno Korgis Native (`native_adaptive` vs `native_off` nello stesso test)

| Workload | Decode `ON / OFF` | Tempo totale `ON / OFF` | Speedup |
|---|---:|---:|---|
| `chat-it-short` | `1,21×` | `0,84×` | **−15,7%** tempo totale |
| `code-long-greedy` | `1,55×` | `0,65×` | **−34,6%** tempo totale |
| `prose-it-greedy` | `1,29×` | `0,78×` | **−21,6%** tempo totale |
| `json-structured` | `1,62×` | `0,67×` | **−33,4%** tempo totale |

Il guadagno interno di MTP osservato nello screen dedicato (`+17%…+77%` decode, `−10%…−39%` tempo totale) si conferma pienamente anche sui budget più lunghi (fino a 512 token).

---

## 3. Dettaglio di tutte le 24 richieste misurate

| Round | Arm | Workload | Prompt (`cached`) | Token | Totale (s) | TTFT (s) | Client `tok/s` | Server `tok/s` | Finish | Val. | Hash (12) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| 1 | `llama_off` | `chat-it-short` | 46 (`13`) | 128 | 5,440 | 0,228 | 24,37 | 24,37 | `length` | — | `9aa253e7029e` |
| 1 | `llama_off` | `code-long-greedy` | 77 (`13`) | 512 | 21,281 | 0,654 | 24,78 | 24,77 | `length` | — | `d11ec67b7749` |
| 1 | `llama_off` | `prose-it-greedy` | 76 (`13`) | 384 | 15,879 | 0,250 | 24,51 | 24,51 | `length` | — | `991b11c8a8bd` |
| 1 | `llama_off` | `json-structured` | 75 (`13`) | 102 | 4,379 | 0,260 | 24,77 | 24,52 | `stop` | **PASS** | `1893643d7c53` |
| 1 | `native_off` | `chat-it-short` | 46 (`0`) | 128 | 10,987 | 0,584 | 12,21 | 12,21 | `length` | — | `a0cc76ea5c9b` |
| 1 | `native_off` | `code-long-greedy` | 77 (`0`) | 512 | 46,667 | 1,066 | 11,21 | 11,21 | `length` | — | `7fa6ad874d16` |
| 1 | `native_off` | `prose-it-greedy` | 76 (`0`) | 384 | 32,583 | 0,966 | 12,11 | 12,12 | `length` | — | `60f2eec4e7c1` |
| 1 | `native_off` | `json-structured` | 75 (`0`) | 97 | 11,108 | 0,998 | 9,50 | 9,53 | `stop` | **PASS** | `2019f2e85ef9` |
| 1 | `native_adaptive` | `chat-it-short` | 46 (`0`) | 128 | 9,463 | 0,697 | 14,49 | 14,45 | `length` | — | `a0cc76ea5c9b` |
| 1 | `native_adaptive` | `code-long-greedy` | 77 (`0`) | 512 | 29,991 | 1,076 | 17,67 | 17,65 | `length` | — | `7fa6ad874d16` |
| 1 | `native_adaptive` | `prose-it-greedy` | 76 (`0`) | 384 | 27,241 | 1,085 | 14,64 | 14,63 | `length` | — | `e2f71780feb7` |
| 1 | `native_adaptive` | `json-structured` | 75 (`0`) | 97 | 7,410 | 1,159 | 15,36 | 15,26 | `stop` | **PASS** | `2019f2e85ef9` |
| 2 | `native_adaptive` | `chat-it-short` | 46 (`0`) | 128 | 9,648 | 0,765 | 14,30 | 14,26 | `length` | — | `a0cc76ea5c9b` |
| 2 | `native_adaptive` | `code-long-greedy` | 77 (`0`) | 512 | 34,007 | 1,439 | 15,69 | 15,67 | `length` | — | `7fa6ad874d16` |
| 2 | `native_adaptive` | `prose-it-greedy` | 76 (`0`) | 384 | 26,337 | 1,167 | 15,22 | 15,20 | `length` | — | `e2f71780feb7` |
| 2 | `native_adaptive` | `json-structured` | 75 (`0`) | 97 | 7,565 | 1,426 | 15,64 | 15,49 | `stop` | **PASS** | `2019f2e85ef9` |
| 2 | `native_off` | `chat-it-short` | 46 (`0`) | 128 | 11,685 | 0,749 | 11,61 | 11,63 | `length` | — | `a0cc76ea5c9b` |
| 2 | `native_off` | `code-long-greedy` | 77 (`0`) | 512 | 51,219 | 1,983 | 10,38 | 10,38 | `length` | — | `7fa6ad874d16` |
| 2 | `native_off` | `prose-it-greedy` | 76 (`0`) | 384 | 35,766 | 1,181 | 11,07 | 11,08 | `length` | — | `60f2eec4e7c1` |
| 2 | `native_off` | `json-structured` | 75 (`0`) | 97 | 11,392 | 1,409 | 9,62 | 9,64 | `stop` | **PASS** | `2019f2e85ef9` |
| 2 | `llama_off` | `chat-it-short` | 46 (`13`) | 128 | 5,778 | 0,268 | 23,05 | 23,05 | `length` | — | `9aa253e7029e` |
| 2 | `llama_off` | `code-long-greedy` | 77 (`13`) | 512 | 22,289 | 0,486 | 23,44 | 23,44 | `length` | — | `d11ec67b7749` |
| 2 | `llama_off` | `prose-it-greedy` | 76 (`13`) | 384 | 16,489 | 0,275 | 23,62 | 23,62 | `length` | — | `991b11c8a8bd` |
| 2 | `llama_off` | `json-structured` | 75 (`13`) | 102 | 4,866 | 0,291 | 22,31 | 22,08 | `stop` | **PASS** | `1893643d7c53` |

**Stabilità intra-motore eccellente:**
- Tutti e tre i motori sono **100% deterministici** tra Round 1 e Round 2 (identici hash di output su ogni singolo workload).
- `llama_off` mostra una variazione tra Round 1 e Round 2 di circa `~5%` (`spread ≈ 1,057×`, ben sotto la soglia `1,10×` → `decision = "proceed"`).
- Tutti i `json-structured` raggiungono `stop` e superano la validazione schema JSON (`6/6 PASS`).
- I prompt token count (`46`, `77`, `76`, `75`) coincidono esattamente tra `llama.cpp` e Korgis Native.

---

## 4. Telemetria nativa `kn-req-metrics` (Korgis Native)

Media sui 2 round per ogni workload:

| Arm | Workload | `vc` / `pc` (`d2`/`d3`) | `tok/cyc` | `acc1` / `acc2` | `red_voc` | `uniq/L` | `sel_hr` → `true_hr` | `read_amp` (MiB/t) | `pread_ms/t` | `draft` / `verify` (ms) | `pread` decode (GiB) | `extra_MiB` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_off` | `chat-it-short` | 0 / 0 | — | — | — | 8,00 | 0,624 → 0,624 | 203,1 | 19,9 | 0 / 0 | 25,39 | 0,0 |
| `native_off` | `code-long-greedy` | 0 / 0 | — | — | — | 8,00 | 0,543 → 0,543 | 247,0 | **25,7** | 0 / 0 | **123,50** | 0,0 |
| `native_off` | `prose-it-greedy` | 0 / 0 | — | — | — | 8,00 | 0,622 → 0,622 | 204,3 | 22,0 | 0 / 0 | 76,60 | 0,0 |
| `native_off` | `json-structured` | 0 / 0 | — | — | — | 8,00 | 0,488 → 0,488 | 276,6 | **30,2** | 0 / 0 | 26,20 | 0,0 |
| `native_adaptive` | `chat-it-short` | 74 / 1 (67/7) | 1,71 | 0,689 / 0,286 | 0,000 | 11,90 | 0,640 → 0,504 | 240,2 | 21,3 | 954 / 7.829 | 30,03 | 130,2 |
| `native_adaptive` | `code-long-greedy` | 249 / 1 (210/39) | **2,05** | **0,932 / 0,769** | 1,000 | 13,20 | 0,559 → 0,434 | 253,5 | **21,0** | 1.907 / 28.675 | **126,75** | 130,2 |
| `native_adaptive` | `prose-it-greedy` | 217 / 1 (213/4) | 1,76 | 0,756 / 0,500 | 0,366 | 12,10 | 0,632 → 0,516 | 230,4 | 21,7 | 2.068 / 23.403 | 86,39 | 130,2 |
| `native_adaptive` | `json-structured` | 50 / 0 (46/4) | 1,94 | **0,900 / 0,500** | 1,000 | 12,95 | 0,497 → 0,363 | 295,4 | **24,1** | 376 / 5.898 | 27,99 | 130,2 |

*(Su tutti i workload greedy: `snapshot_save_ms = 0,0 ms`, `replay_ms = 0,0 ms`, `rollback_ms = 0,0–0,1 ms`.)*

### Lettura dei dati nativi
- **Volume `pread` enorme in modalità `static 2 GiB`:** per generare **512 token** di codice, Korgis Native esegue **`123,5 GiB` (OFF) / `126,8 GiB` (MTP ON)** di chiamate `pread` in decode, più **`7,7 GiB`** in prefill.
- **Tempo di `pread` dominante sul singolo token:**
  - `native_off`: `20–30 ms/token` di `pread` wall time su `83–105 ms/token` totali (**24%–32% del tempo totale** solo in gestione I/O/cache, al netto dell'attesa CPU/sincronizzazione e cache misses).
  - `native_adaptive`: `pread` scende a `21–24 ms/token` (grazie al batching multi-riga), mentre la GPU verifica 2–3 token per ciclo (`2,05 tok/ciclo` sul codice).
- **Nota sul `true_resident_hit_rate`:** su `code-long-greedy` scende dal `54,3%` (`OFF`) al `43,4%` (`ON`) con `unique_experts/layer` da `8,00` a `13,20`, mentre il vecchio `selection_hit_rate` sarebbe sembrato in crescita (`0,543 → 0,559`).
- **Memoria MTP in greedy:** `extra_graph_bytes = 130,2 MiB` (esattamente in linea con i `130,6 MiB` stimati per depth 3). I `193,3 MiB` dello screen precedente erano dovuti all'allocazione lazy aggiuntiva di `snap0` sul traffico sampled.

---

## 5. Analisi memoria, pressione, swap e VM delta

Totale campioni in `memory.jsonl`: **`1.122`** (`900` a pressione `1`, `222` a pressione `2`, **`0` a pressione `4`**).

| Round | Arm | Startup (s) | RSS picco (MiB) | Pressione | Swap picco / inizio (GiB) | `Pageins` (GiB) | `Compressions` (GiB) | `Decompressions` (GiB) | `Swapouts` (GiB) |
|---:|---|---:|---:|---|---|---:|---:|---:|---:|
| 1 | `llama_off` | 9,32 | **18.278,4** | `[1, 2]` | 16,26 / 15,82 | 22,91 | 21,25 | 15,94 | 1,42 |
| 1 | `native_off` | 5,91 | **6.924,3** | **`[1]`** | 16,23 / 15,82 | 11,23 | 4,22 | 7,30 | 0,00 |
| 1 | `native_adaptive` | **0,32** | **7.098,2** | **`[1]`** | 15,82 / 15,82 | 17,15 | 4,12 | 4,83 | 1,18 |
| 2 | `native_adaptive` | **0,32** | **7.096,1** | **`[1]`** | 15,82 / 15,82 | 22,98 | 1,97 | 2,45 | 0,00 |
| 2 | `native_off` | **0,32** | **6.963,5** | **`[1]`** | 15,82 / 15,82 | 23,87 | 7,09 | 6,35 | 0,54 |
| 2 | `llama_off` | 23,38 | **14.603,9** | `[1, 2]` | 15,82 / 15,82 | **43,73** | **48,54** | **40,23** | **4,11** |

> [!NOTE]
> I contatori `vm_delta` (`Pageins`, `Compressions`, `Decompressions`, `Swapouts`) sono **whole-host**, non isolati al singolo processo. Tuttavia il contrasto tra `llama_off` e `native_*` è netto e ripetibile su entrambi i round:
> - **`llama_off`** attiva regolarmente **`pressure_level = 2`** (in entrambi i round) e genera fortissima attività del compressore macOS (`48,5 GiB` compressi nel Round 2) per far spazio ai `~22,7 GiB` di layer mappati su `MTL0` accanto ai `15,8 GiB` di swap già presenti sull'host.
> - **`native_off` e `native_adaptive`** restano **sempre a `pressure_level = 1`** con **`~7 GiB` RSS** e **startup instantaneo (`0,32 s` a warm page cache)**.

---

## 6. Perché `llama.cpp` vince 2× oggi (diagnosi tecnica)

Il divario tra `~24 tok/s` (`llama.cpp` senza MTP) e `~11 tok/s` (`Korgis Native` senza MTP) si spiega in modo lineare:

1. **Accesso diretto ai pesi (`mmap` + `42/42` layer Metal) vs SSD streaming con cache `2 GiB`:**
   - Con `14,6–18,3 GiB` di RSS (più la page cache OS gestita direttamente dal kernel), `llama.cpp` mantiene praticamente tutti gli esperti attivi in memoria unificata: **nessuna `pread`, nessuna gestione LRU, nessuna allocazione/copia in staging**.
   - Korgis Native (`static 2 GiB`) trattiene solo **`701` esperti su `10.240`** (`6,8%` del totale). A ogni token deve gestire miss su miss (`203–277 MiB/token` di `pread`, `~20–30 ms/token`).
2. **Effetto `cached_tokens` sul TTFT (ma NON sul decode):**
   - `llama_off` ha riutilizzato `13` token di prefisso dalla richiesta di warmup (`cached=13` su tutte le richieste), mentre `native_*` partiva da `cached=0`. Questo spiega una parte del vantaggio sul **TTFT** (`0,25–0,57 s` vs `0,67–1,52 s`), ma **non** influenza il decode sostenuto su 128–512 token.
3. **Potenziale residuo di Korgis Native:**
   - Korgis Native con cache da soli `2 GiB` e MTP ON arriva già a **`16,7 tok/s`** sul codice (`2,05 tok/ciclo`, `acc1 = 93,2%`).
   - Il guadagno potenziale combinando **residenza ampia (`mmap` / no streaming)** + **MTP ON** su Korgis Native è la leva più grande dell'intero progetto: se la base `MTP OFF` si avvicina ai `24 tok/s` di `llama.cpp`, MTP ON ha margine per **superare nettamente i `30+ tok/s`** sul tuo M6 (tutto da misurare fisicamente!).

---

## 7. Limitazioni e fattori confondenti del test

1. **Confronto esplorativo (`warning_override_exploratory`):** abilitato `--force` esclusivamente per consentire i picchi a `pressure_level = 2` di `llama.cpp` durante il carico; nessun picco a livello `4`.
2. **Budget di memoria volutamente diverso:** `llama.cpp` ha usato `14,6–18,3 GiB` RSS (`mmap` completo) contro `6,9–7,1 GiB` di Korgis Native (`static 2 GiB`). Non è un confronto "a parità di memoria".
3. **`same_text = False` tra motori:** `llama.cpp` e Korgis Native generano risposte valide ma con testo diverso (es. `json-structured` è `102` vs `97` token, entrambi `PASS` su schema JSON). La parità qualitativa richiede la suite **MCB**.
4. **3 workload su 4 terminati per `length`:** `chat-it-short`, `code-long-greedy` e `prose-it-greedy` hanno raggiunto il limite token; solo `json-structured` ha raggiunto `stop`.
5. **Confronto `llama.cpp` con MTP ancora mancante:** `llama_off` usa `--spec-type none` (ignora `blk.40.*`). Un confronto completo speculazione-vs-speculazione richiederà testare `llama.cpp` con MTP abilitato se supportato da questa build.
6. **Stato swap host preesistente:** l'host partiva già con `15,82 GiB` di swap occupati da altri processi del sistema prima dell'avvio.

---

## 8. Piano di esperimenti consigliato (nuovo ordine P0)

| Priorità | Esperimento | Ipotesi / Domanda | Criterio di successo |
|---|---|---|---|
| **P0.1** | **Korgis Native `mmap` / residenza ampia vs `llama_off`** (MTP OFF e ON) | Rimuovere il collo di bottiglia dei `2 GiB` di streaming porta Korgis Native alla pari o oltre `llama.cpp`? | Misura throughput, TTFT, RSS picco e pressione a **parità di strategia di memoria** (`mmap` vs `mmap`) |
| **P0.2** | **Sweep controllato della cache Korgis Native** (es. `8 GiB` / `12 GiB` vs `mmap`) | Esiste uno sweet spot intermedio che batte `llama.cpp` mantenendo pressione `1`? | Pareto velocità vs RSS picco vs pressione |
| **P0.3** | **`llama.cpp` MTP ON vs Korgis Native MTP ON** | Come si confrontano le due implementazioni speculative a parità di modello? | Confronto diretto su tempo totale e acceptance |
| **P1.1** | **Qualità MCB** (`llama.cpp` vs Korgis Native OFF/ON) | Le differenze di output (`same_text=False`, tie-break su `prose-it-greedy`) impattano la qualità reale? | Nessuna regressione statistica su MCB |
| **P1.2** | **Allineare `cached=0` tra i motori** nel benchmark script | Isolare esattamente il TTFT puro senza il bonus di 13 token di `llama.cpp` | TTFT apples-to-apples |

---

*Artefatti grezzi locali conservati fuori da Git sotto run ID `qwen4-llama-20261226-151746-59221` (`report.json`, `summary.json`, `memory.jsonl`, log e testi generati per ciascun round).*
