# Qwen4 su M6 | Hybrid Direct e mappa dei costi per layer

KN-17/19/22 · Esperimento locale, non qualificato. Branch `experiment/qwen4-hybrid-direct`,
base `80d4920` (P0.1 strict completato). Profilo di riferimento `static2`
(cache statica 2 GiB, 701 slot, chunk 128, quattro worker `pread` utility).

## Ipotesi e criteri di uscita

**H1.** Eseguire i primi N layer trunk sui kernel resident, leggendo gli esperti
direttamente dal GGUF mappato, elimina per quei layer readback del router,
lookup in cache, `pread`, staging e soprattutto il drain completo della GPU
che il percorso streamed esegue all'ingresso di ogni layer. Il guadagno per
layer dovrebbe superare la stima lineare (~1,1 ms/token per layer) perché
rimuove anche il tempo in cui la GPU resta senza lavoro.

**H2.** Le pagine dei layer diretti non restano pageable: Metal le rende
wired durante l'uso. Vanno quindi contate come memoria fissa in admission,
non come cache recuperabile.

Criteri (coding, MTP on, pressione 1, swap invariato, testo identico):

| Esito | Soglia |
|---|---|
| Primo segnale positivo | ≥ 16 tok/s con budget pianificato ≤ 10 GiB |
| Interessante | ≥ 20 tok/s entro 14 GiB |
| Stop | guadagno < 5% a N=8, testo diverso da `static2`, pressione ≥ 2 |

## Implementazione

- `--ssd-streaming-full-layers N` era rifiutato per Qwen4. Ora, solo con Metal
  e SSD streaming, imposta `qwen4_direct_layers = min(N, layer trunk)`. I layer
  MTP restano in streaming. Il percorso con N=0 è invariato.
- Dispatch: `qwen4_graph_moe_impl` usa il ramo streamed solo per `il >= N`
  (`ds4.c`, `if (g->ssd_streaming && il >= g->direct_layers)`). Gli altri layer
  usano esattamente il ramo resident esistente.
- Mappa Metal: `weights_model_map_qwen4_hybrid_spans` aggiunge agli span
  statici i tensori `ffn_{gate,up,down}_exps` dei layer diretti.
- Admission: i byte diretti sono **additivi** rispetto al target di cache
  (diverso da GLM, dove i layer pieni sono sottratti dal budget). Cache,
  staging e slot restano identici a `static2`, così l'A/B isola N.
  Log: `kn-hybrid-direct layers=N bytes=... policy=additive lock=pageable|mlock`.
- `DS4_QWEN4_DIRECT_LOCK=1` esegue `mlock` dei byte diretti, per separare
  l'effetto della page cache dall'accesso GPU.
- `DS4_KN_LAYER_COST=1` registra per layer il tempo CPU dentro il MoE streamed,
  diviso tra drain iniziale (`sync`) e resto (`rest`: readback, lookup, letture,
  staging, encode), con hit/miss/pread per layer. Le righe `kn-layer-cost`
  sono stampate alla chiusura del motore. Parser: `scripts/kn_layer_cost.py`.
- Runner: profili `hybrid4/8/12/16`, identici a `static2` (stesso ambiente,
  inclusa la telemetria per layer) più il flag. Lo screen verifica la riga
  `kn-hybrid-direct` e aggiunge i confronti `hybridN/static2`.

## Smoke CLI (2026-12-26, M6, MTP off, 256 token, codice, non qualificazione)

Ordine 0, 4, 8, 8, 4, 0 in processi separati, stessa cache di sistema.
Output identico bit per bit a `static2` in tutte e sei le esecuzioni.

| N | Budget diretto | tok/s (a / b) | Wired di sistema max | Pressione |
|---:|---:|---:|---:|---:|
| 0 | 0 | 10,98 / 12,29 | 10,1 GiB | 1 |
| 4 | 1,69 GiB | 13,10 / 14,70 | 11,6 GiB | 1 |
| 8 | 3,38 GiB | 15,30 / 14,68 | 13,3 GiB | 1 |

Il wired cresce quanto i byte diretti (+1,57 e +3,2 GiB): H2 confermata.
Il guadagno medio (+20% a N=4, +29% a N=8) supera la stima lineare
(+7% e +15%), ma il campione è piccolo e contiene effetti di riscaldamento.

### Mappa dei costi, `static2`, MTP off

Decode 81,4 ms/token. Dentro il MoE streamed: 71,9 ms/token, di cui
48,9 ms di drain e **23,0 ms di lavoro CPU con GPU ferma**. Il costo `rest`
per layer va da 0,34 ms (L19, hit 0,79) a 0,92 ms (L14, hit 0,37) ed è
guidato dall'hit rate. Layer più costosi: L14, L26, L0, L18, L22, L13, L12, L2.
Con N=8 il resto dei 32 layer streamed scende a 18,7 ms/token.

## Campagna HTTP rigorosa (2026-12-26, `62fa0cc`)

`probe` 6/6 e `screen --rounds 2` 12/12 su `static2 hybrid4 hybrid8`, MTP off/on,
48 richieste misurate, `cached=0`, pressione `[1]` in ogni configurazione,
swap +0,00 MiB, 701 slot, staging 0,84 GiB, cache 1,16 GiB, quattro worker.
Comandi: `run-qwen4-cross-runtime.py prepare --llama-server <build cross-20261226>`,
`probe --profiles static2 hybrid4 hybrid8`, `screen --rounds 2 --profiles static2 hybrid4 hybrid8`.
Risultati locali in `korgis-native-results/hybrid-20261226-231957`.

**Correttezza.** Hash del testo identico per ciascun carico tra `static2`,
`hybrid4` e `hybrid8`, in entrambi i giri, MTP off e on. La prosa differisce
solo tra off e on, la stessa differenza di tie-break già osservata in P0.1.
JSON valido e completo 2/2 in ogni configurazione. Le altre risposte
terminano per limite di token, come nei confronti precedenti.

Mediane client tok/s (due giri):

| Config | Diretto | Chat | Coding | Prosa | JSON |
|---|---:|---:|---:|---:|---:|
| static2 off | 0 | 12,38 | 12,63 | 15,51 | 10,32 |
| static2 on | 0 | 14,24 | 15,90 | 13,72 | 16,37 |
| hybrid4 off | 1,69 GiB | 15,36 | 16,31 | 17,44 | 16,45 |
| hybrid4 on | 1,69 GiB | 17,60 | **20,56** | 16,06 | 19,06 |
| hybrid8 off | 3,38 GiB | 13,17 | 16,42 | 15,38 | 15,73 |
| hybrid8 on | 3,38 GiB | 18,22 | **22,02** | 15,75 | 17,68 |

Rapporti accoppiati di decode con MTP on, contro `static2_on`:
hybrid4 `1,24 / 1,29 / 1,17 / 1,16` e hybrid8 `1,28 / 1,39 / 1,15 / 1,08`
(chat, coding, prosa, JSON). Coding: −14,2 e −17,3 ms/token.

**Stabilità.** Il runner segnala 12 mediane instabili (due giri). Esempi:
`static2_off` coding 14,9 → 10,3, `hybrid8_on` chat 22,2 → 14,2. La
direzione su coding MTP on è robusta: entrambi i giri di hybrid4 (21,6; 19,5)
e hybrid8 (20,4; 23,7) superano il massimo di `static2_on` (16,5). La
differenza tra hybrid4 e hybrid8 resta entro il rumore, tranne su coding on.

**Mappa dei costi (server, MTP on, per ciclo di verifica).** `static2_on`:
94,0 ms nel MoE streamed, di cui 44,6 ms di `rest` con GPU ferma. La verifica
MTP raddoppia circa il costo CPU per ciclo rispetto a MTP off (20,6 ms), perché
due token selezionano più esperti distinti. Con hybrid8: 33 layer streamed,
`rest` 31,6–32,0 ms. Layer più costosi stabili tra giri e profili: L14, L18,
L13, L39, L22, L12, L0 (L0–L7 già diretti in hybrid8). L40 è lo strato MTP,
sempre in streaming.

**Decisione.** Primo segnale positivo raggiunto: coding MTP on 20,56 tok/s
con budget pianificato ~9,6 GiB (hybrid4) e 22,02 con ~11,3 GiB (hybrid8),
pressione 1, testo identico. Non è qualificazione: due giri, rumore alto,
memoria wired non campionata dal runner HTTP. Prossimo passo:
conferma a quattro giri con `hybrid12`, poi selezione dei layer basata sui
miss (L14, L18, L13, L22, L12...) con prompt di calibrazione separati.

## Stop di `hybrid12` (2026-12-26, `59b6782`)

Il `probe --profiles hybrid12` (+5,06 GiB diretti, piano 7,86 + 5,06 GiB) si è
fermato per pressione 2 dopo circa 38 s, durante il warmup e prima di ogni
richiesta misurata. Swap invariato. Su questo host, con 3,4–4,1 GiB di swap
già occupati dal sistema, 12 layer diretti pageable non sono ammissibili con
pressione 1. Non ripetere la stessa configurazione. Una prova futura deve
cambiare un fattore, ad esempio ridurre la cache dinamica in proporzione o
usare la selezione dei layer basata sui miss con meno byte diretti.

La riga `ds4: memory: ... planned` ora include `+ direct layers` (prima
riportava 7,86 GiB anche con layer diretti).

## Conferma a quattro giri (2026-12-27, `c6a9137`)

`screen --rounds 4 --profiles static2 hybrid4 hybrid8`. Giri 1–3 completi
(18 configurazioni, 72 richieste, pressione 1). Il giro 4 si è fermato dopo
`static2_off` con un singolo campione a pressione 2 durante `hybrid8_on`
(prima richiesta), mentre sull'host erano attive altre applicazioni utente
(Chrome, IDE, language server, ~5 GB). Swap sceso durante la campagna
(3,44 → 2,96 GiB). Il summary del runner non contiene mediane perché lo stato
è `stopped`; le mediane seguenti sono calcolate da `report.json` sui giri 1–3.
Hash del testo identico tra i tre profili per ogni carico e modalità in tutte
le 76 richieste completate.

Mediane client tok/s, giri 1–3 (chat / coding / prosa / JSON):

| Config | Chat | Coding | Prosa | JSON |
|---|---:|---:|---:|---:|
| static2 off | 13,86 | 11,97 | 10,57 | 11,50 |
| static2 on | 13,00 | 16,58 | 14,06 | 14,91 |
| hybrid4 off | 15,30 | 15,33 | 14,34 | 15,95 |
| hybrid4 on | 16,34 | 19,34 | 16,46 | 18,27 |
| hybrid8 off | 18,37 | 15,12 | 15,73 | 16,60 |
| hybrid8 on | **19,65** | **20,41** | **18,01** | **21,71** |

Rapporti accoppiati per giro, mediana [min–max]:

| Coppia | Chat | Coding | Prosa | JSON |
|---|---|---|---|---|
| hybrid4_on / static2_on | 1,24 [1,06–1,45] | 1,33 [0,99–1,38] | 1,14 [1,14–1,17] | 1,22 [1,07–1,35] |
| hybrid8_on / static2_on | 1,51 [0,98–1,77] | 1,26 [1,00–1,41] | 1,18 [1,12–1,38] | 1,46 [1,26–1,58] |
| hybrid4_off / static2_off | 1,15 [0,89–1,30] | 1,28 [1,17–1,31] | 1,36 [1,01–1,64] | 1,36 [1,13–1,65] |
| hybrid8_off / static2_off | 1,33 [1,00–1,56] | 1,19 [1,13–1,32] | 1,56 [1,17–1,58] | 1,45 [0,94–1,72] |
| hybrid8_on / hybrid4_on | 1,22 [0,79–1,42] | 1,01 [0,91–1,06] | 1,03 [0,98–1,18] | 1,18 [1,08–1,29] |

**Decisione.** Hybrid Direct migliora tutti i carichi rispetto a `static2`,
MTP off e on, con testo identico e costo di +1,69 GiB (N=4) o +3,38 GiB (N=8)
di memoria wired. hybrid8 è la configurazione migliore misurata (MTP on
18–22 tok/s); rispetto a hybrid4 guadagna su chat e JSON ma non su coding e
prosa. N=12 non è ammissibile a pressione 1 su questo host. Resta
esplorativo: non qualificato, host non dedicato, wired non campionato dal
runner HTTP. Prossimi passi: (1) selezione dei layer basata sui miss a
parità di byte (calibrazione su prompt separati), (2) campionamento del
wired nel runner, (3) riduzione del drain per layer nel percorso streamed.
