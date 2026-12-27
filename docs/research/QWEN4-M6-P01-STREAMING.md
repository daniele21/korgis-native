# P0.1 | DwarfStar e Korgis Native in streaming sul Mac mini M6

26 dicembre 2026 · KN-06/07/21/22 · REVIEW · Campagna `p01-20261226-223137`

**Decisione.** Usare Korgis Native `static2` come controllo per [Hybrid](QWEN4-M6-HYBRID.md).
Sul Mac da 32 GiB entrambi i motori completano la prova con pressione 1. Con MTP
attivo Native risparmia il 3,34% sul tempo HTTP sommato. Il vantaggio varia
molto tra i due giri. Il risultato giustifica un prototipo isolato. Restano
aperti la qualificazione, i test di qualità e la scelta dei default.

## Dati e metodo

[Misure per richiesta](QWEN4-M6-P01-STREAMING.csv) · [Procedura sul Mac](QWEN4-M6-CROSS-RUNTIME.md) · [Runner misurato](https://github.com/daniele21/korgis-native/blob/19fe11afc23e4e2f5092d6f37a511922deab593d/scripts/run-qwen4-cross-runtime.py)

Il probe contiene quattro richieste da 48 token per controllare l'avvio e MTP.
Lo screen contiene 32 richieste misurate, escluse le otto di riscaldamento.
Il CSV distingue le due fasi. Le celle vuote indicano dati mancanti o non applicabili.
I valori di `hash` sono SHA-256 del testo generato. Sono esclusi prompt, testo, log,
percorsi locali e identificativi delle richieste.

- Mac mini M6, 32 GiB, macOS 27.0.1 rilevato nel probe. Metal, una sessione,
  contesto 4096, chunk 128, modalità greedy, seed 42, thinking disattivato.
- Stesso GGUF verificato, staging 0,84 GiB, cache 1,16 GiB, 701 slot.
  Entrambi richiedono quattro lettori `pread`. Upstream usa normalmente
  un limite di nove. Solo Native conferma il pool di quattro e la QoS utility.
- `DS4_QWEN4_MTP_PREFILL=off`. Per ogni motore MTP spento e acceso.
  Nel primo giro DwarfStar OFF, DwarfStar ON, Native OFF, Native ON.
  Secondo giro inverso. Nuovo processo per configurazione, nessuna pulizia
  della cache di sistema. Zero token di prompt riutilizzati nelle 32 richieste.
- `probe_complete_review_required` e `screen_complete_review_required`,
  `qualification=false`. Il report completo allegato è del probe. Per lo screen
  sono disponibili i riepiloghi JSON e Markdown dell'archivio. Le identità
  di build, modello e runner coincidono. Nessun log grezzo dello screen
  è stato usato per dedurre cause o attribuire traffico SSD al singolo processo.

## Risultati dello screen

Tempi in secondi. Ogni riga somma le quattro durate HTTP per configurazione.
Il caricamento e il riscaldamento sono esclusi. La riduzione complessiva è
`1 − somma(Native) / somma(DwarfStar)`. I casi lunghi pesano di più.

| Stato MTP | Giro | DwarfStar | Native | Riduzione |
|---|---:|---:|---:|---:|
| OFF | 1 | 121,798 | 110,859 | 8,98% |
| OFF | 2 | 113,675 | 106,965 | 5,90% |
| OFF | Totale | 235,473 | 217,824 | 7,50% |
| ON | 1 | 85,674 | 80,452 | 6,10% |
| ON | 2 | 84,163 | 83,704 | 0,55% |
| ON | Totale | 169,837 | 164,156 | 3,34% |

Con Native l'attivazione di MTP riduce il totale del 24,64%.
La tabella seguente usa le mediane dei tok/s client con MTP attivo. Le
variazioni percentuali usano i rapporti Native/DwarfStar calcolati per giro.

| Caso | DwarfStar | Native | Δ giro 1 | Δ giro 2 | Δ mediano ON | Δ mediano OFF |
|---|---:|---:|---:|---:|---:|---:|
| Chat IT | 13,12 | 13,24 | −2,32% | +4,39% | +1,04% | +11,22% |
| Codice | 14,20 | 14,57 | +6,60% | −1,23% | +2,68% | +13,46% |
| Prosa IT | 13,79 | 14,86 | +11,85% | +3,87% | +7,86% | +3,77% |
| JSON | 13,99 | 14,67 | +9,60% | +0,29% | +4,94% | −3,17% |

Il segno cambia tra i giri per chat e codice con MTP. Sul codice ON il TTFT
Native passa da 1,416 a 1,886 s contro 1,421 e 1,411 s. Anche il TTFT JSON ON
è maggiore per Native in entrambi i giri. Il runner segnala dispersione su
chat e prosa DwarfStar OFF. Due osservazioni non bastano per concludere
equivalenza, assenza di regressioni o superiorità stabile.

### Cosa possiamo confrontare

- Le 16 coppie tra motori a parità di giro, caso e stato MTP hanno testo,
  conteggi prompt, cache e lunghezza di risposta uguali. Questo controllo
  non dimostra parità dei logits né dei token interni.
- 24 richieste hanno raggiunto il limite di 128, 512 o 384 token. Misurano la
  velocità a budget fisso. Solo il JSON ha 8/8 risposte con stop naturale,
  97 token e validazione positiva. Con MTP attivo il tempo mediano JSON è
  7,94 s contro 8,07 s, con esiti per giro di segno opposto.
- La prosa italiana cambia hash fra OFF e ON su entrambi i motori. Prima
  di attribuire la differenza al tie-break occorre individuare il primo token
  divergente e confrontare logits e margine fra i primi due candidati.
- MTP ON per giro produce 494 prime accettazioni su 613 cicli Native
  misurati. DwarfStar registra 494 su 614 a livello di sessione incluso
  il warmup. I denominatori coprono intervalli diversi.

### Memoria e costo dello streaming

| Profilo | Avvio osservato (s) | RSS di picco campionato (MiB) | Vision nei log |
|---|---:|---:|---|
| DwarfStar OFF | 0,65–0,66 | 7.790–7.831 | sì |
| Native OFF | 0,32–0,33 | 6.967–6.968 | no |
| DwarfStar ON | 0,65–0,66 | 7.910–7.912 | sì |
| Native ON | 0,32–0,33 | 7.046–7.053 | no |

Nelle otto esecuzioni pressione osservata sempre 1, crescita di picco dello
swap pari a zero e nessuno swapout. La differenza RSS accoppiata è
823–866 MiB. La presenza di vision è coerente con questo scarto, ma manca
un test isolato. L'RSS non misura da solo l'intera memoria unificata.
Il controllo di disponibilità interroga il server a intervalli di circa 300 ms.
Lo scarto di avvio è vicino a un solo intervallo e non stabilisce un fattore 2
ripetibile. I page-in dell'host variano da 21,64 a 26,95 GiB per esecuzione.

Sul codice Native i due giri hanno gli stessi conteggi per stato. OFF registra
74.942 miss e 123,50 GiB logici, ON 77.261 miss e 127,32 GiB logici.
Con ON si osservano 261 verifiche e 240 prime e 10 seconde accettazioni.
A parità di conteggi il tempo `pread` ON passa da 12,43 a 13,15 s e il tempo
di verifica da 32,08 a 33,72 s. I tempi possono sovrapporsi. Per Hybrid
misurare i costi per layer e la latenza effettiva oltre ai byte letti.

## Riproducibilità

Ripetere la procedura del runbook sul commit misurato in una directory nuova.
Selezionare `--profiles dwarfstar_static2 static2` sia per `probe` sia per
`screen --rounds 2`. La compilazione di llama.cpp fa parte di `prepare`,
ma il motore non parte in questa prova.

| Identità | Revisione o SHA-256 |
|---|---|
| Native | `19fe11afc23e4e2f5092d6f37a511922deab593d` |
| DwarfStar | `3386db4074203644fe089be721aa20a4c8069b7a` |
| Server Native | `1ee369d87958d17113dcce701cedb18f6cdd8097d61731fe8b7e8dca881196da` |
| Server DwarfStar | `2c925eb2b6dc36aacfeb75a2f9b20cff127da1532d7c7409be646043e66a6d04` |
| GGUF | `9f4ec1d7a5d00d838ff14ba914076367dd5fa9e58bcb502d0b958de1673ba956` |
| Runner | `ba44f11db28faac5471a8e2910587f046cfce7226e58afbb8982966a9956ba67` |
| Riepilogo probe | `333a1d370dce6ee32b4731f250427ad37ace33955afe8fc4fadb50e4d14dbfd8` |
| Riepilogo screen | `97fb8f23f1228ecc276b28fd9f96e4c60443fed405ef7f7b01e5fe32c82c6c64` |
