# Hybrid | Accesso diretto agli esperti Qwen4 su Metal

> Documento storico. Per gli esiti successivi consultare il [registro delle campagne](../EXECUTION.md).

26 dicembre 2026 · KN-06/07/21/22 · Proposta per il Mac mini M6 da 32 GiB.
Base `19fe11afc23e4e2f5092d6f37a511922deab593d`. La modifica al runtime è
ancora da implementare. L'opzione con N positivo oggi viene rifiutata su Qwen4.

## Decisione sperimentale

Il [confronto P0.1](QWEN4-M6-P01-STREAMING.md) rende `static2` il controllo
locale per le prove di posizionamento dei pesi. L'obiettivo è ridurre il tempo
di risposta entro il budget di memoria del Mac. La metrica diagnostica
principale è il tempo di decode per token sul codice con MTP attivo. Per
decidere l'adozione servono anche risposte complete e corrette, TTFT, costo
d'avvio e memoria osservata. MTP resta opzionale e il riferimento OFF resta attivo.

Nel caso codice ON, 512 token richiedono 77.261 miss e 127,32 GiB di letture
logiche in entrambi i giri. La sola variazione tra i due giri di Native vale
circa il 5% sul decode. Il confronto con DwarfStar ON cambia segno tra i giri.
Ridurre i miss ha valore se accorcia le attese che ritardano la risposta.
La prova deve distinguere tre meccanismi.

| Configurazione | Cosa cambia | Cosa misurare |
|---|---|---|
| A · `static2` | Tutti gli esperti instradati passano per lo streaming | Controllo nello stesso binario, stesso stato MTP |
| B · Hybrid con viste dirette | Si associano direttamente a Metal i tensori degli esperti di N layer | Chiamate evitate, attese residue, fault, page-in, tempo HTTP |
| C · Memoria dedicata, solo se motivata | Stessi layer di B con copie di durata pari al motore e budget esplicito | Costo di caricamento e duplicazione, stabilità del riuso, vantaggio su B |

B viene prima di C. Se B accelera già le risposte senza pressione, la copia
aggiuntiva richiede una motivazione misurata. Una vista Metal sul GGUF lascia
a macOS la gestione delle pagine. Nel [backend Metal](../../ds4_metal.m)
`ds4_gpu_model_residency_request_views` termina subito quando
`g_ssd_streaming_mode` è attivo. Anche una richiesta di residenza al driver
non prova da sola che tutte le pagine restino in memoria fisica.

## Contratto del prototipo B

- Riutilizzare `--ssd-streaming-full-layers N` con `--ssd-streaming`
  esclusivamente sul percorso Qwen4 Metal della prova, una sessione,
  chunk 128, contesto 4096 e budget per cache e staging di 2 GiB.
  Nessun cambiamento alle altre famiglie o ai loro significati del flag.
- Flag assente o zero conserva il percorso attuale, la mappa, i 701 slot e
  le impostazioni del profilo. N positivo indica i primi N layer del tronco,
  intervallo `[0,N)`. La scelta fissa è riproducibile e indipendente dai prompt.
  Il layer ausiliario MTP resta in streaming. N deve lasciare almeno un layer
  del tronco in streaming. Rifiutare valori negativi, overflow, intervalli
  illegali e configurazioni prive del budget richiesto prima di aprire il server.
- Conservare il rifiuto del preload per popolarità. Rifiutare nel primo
  prototipo policy dinamiche, sessioni multiple e configurazioni non provate.
  Registrare N richiesto, N effettivo, modalità, indici, dimensioni e motivo
  di ogni rifiuto. Mai ridurre N, ridurre la cache o cambiare backend di nascosto.
- Stesso GGUF, stessi offset, routing top-8 su 256, quantizzazione, esperto
  condiviso, riduzione, tokenizer e distribuzione di campionamento. Nessun
  riordinamento dei token o copia dei pesi per token.

## Dove intervenire

I riferimenti sono relativi al [sorgente misurato](https://github.com/daniele21/korgis-native/blob/19fe11afc23e4e2f5092d6f37a511922deab593d/ds4.c).
Il percorso di riferimento resta disponibile nello stesso eseguibile.

1. **Piano di memoria del motore.** I parser di `ds4_cli.c`, `ds4_bench.c` e
   `ds4_server.c` già ricevono il flag. Sostituire il rifiuto Qwen4 in `ds4.c`
   solo dopo aver verificato il piano. Costruire una selezione immutabile
   dai metadati dei tensori. Per ciascun layer controllare tipo, dimensioni,
   numero di esperti, offset e limiti del file per `ffn_gate_exps`,
   `ffn_up_exps` e `ffn_down_exps`. Verificare che siano quelli del tronco,
   senza includere i tensori condivisi una seconda volta.
2. **Ammissione prima delle allocazioni.** In `qwen4_streaming_memory_admit`
   contare i nuovi intervalli una volta per motore, sia all'apertura sia al
   controllo di una sessione. Conservare il limite minimo fra 7/8 della RAM
   e la raccomandazione Metal, la riserva runtime di 2 GiB, i costi della
   sessione, vision quando presente e lo staging per i layer rimanenti.
   Verificare i limiti anche nel percorso di generazione diretta. Calcolare il
   massimo numero di esperti in cache sui soli layer ancora in streaming.
   Non assegnare slot ai layer diretti né sottrarli dai 701 richiesti.
3. **Viste del modello.** Derivare dalla mappa statica Qwen4 una variante
   dedicata che includa i tre intervalli per ogni layer diretto prima di
   `model_map_span_vec_finish`. Riusare `model_map_span_vec_include_one`
   e `ds4_gpu_set_model_map_spans`. Conservare `max_tensor_bytes` e verificare
   che ogni tensore sia interamente coperto da una vista valida per
   `ds4_gpu_wrap_model_range`. Contare separatamente byte utili e byte delle
   viste allineate. Verificare che i buchi fra i tensori non trascinino
   interi layer non selezionati o la tabella n-gram nella mappa.
4. **Propagazione al grafo.** Copiare la selezione del motore nei grafi
   di `generate_qwen4_metal_argmax` e di sessione quando viene impostato
   `ssd_streaming`. Mantenerla durante reset, prefisso riusato, snapshot,
   rollback e cancellazione. Nessuna mutazione globale del modo streaming.
5. **Dispatch MoE.** In `qwen4_graph_moe_impl` lasciare invariati router,
   top-k e preparazione `last_only`. Chiamare `ds4_gpu_qwen4_moe_stream_tensor`
   solo per i layer in streaming. Per gli altri riusare i rami diretti già
   presenti, compresi GEMM di prefill, batch corti e riduzione. Il wrapper
   streaming sincronizza la GPU prima di leggere gli ID sul processore.
   Nei layer diretti evitare questa lettura e l'accesso alla cache. Verificare
   il tempo della successiva sincronizzazione e dello svuotamento finale.
6. **Durata dei buffer.** Le viste appartengono al motore. I buffer di staging,
   gli slot e i lavori asincroni rimangono soggetti ai vincoli del percorso
   streaming. Attendere il completamento prima del riuso o rilascio, anche
   in caso di inizializzazione parziale, annullamento o errore Metal.
   Una vista mancante interrompe il caricamento. Non recuperare mediante
   un caricamento residente completo.
7. **Build e osservabilità.** Aggiornare in modo esplicito il manifest
   `profiles/qwen4/native-source.json` insieme alle modifiche native verificate.
   Conservare la provenienza del riferimento. Estendere il runner con profili
   distinti e controllo della configurazione effettiva. Selezionare Hybrid
   da un braccio esplicito. Non cambiare i significati di `static2` e `native`.

## Budget prima delle misure

Nel GGUF in esame un esperto instradato occupa 1.769.472 byte. Il costo
logico di 256 esperti è 432 MiB per layer. Ricalcolarlo dai tensori in
esecuzione. Il punto di partenza indicativo è 5,41 GiB di pesi statici,
0,46 GiB di grafo e 2 GiB complessivi di staging e cache. Il costo del
grafo potrebbe cambiare con contesto o modalità. Numeri arrotondati.

| N | Intervalli aggiunti (GiB) | Subtotale del piano (GiB) | Con riserva runtime (GiB) | Decisione proposta |
|---:|---:|---:|---:|---|
| 0 | 0 | 7,87 | 9,87 | Controllo |
| 1 | 0,42 | 8,29 | 10,29 | Canary di correttezza |
| 4 | 1,69 | 9,56 | 11,56 | Prima prova di tempo |
| 8 | 3,38 | 11,25 | 13,25 | Solo dopo esito positivo |
| 12 | 5,06 | 12,93 | 14,93 | Primo candidato nella fascia obiettivo |
| 16 | 6,75 | 14,62 | 16,62 | Condizionato al margine reale |
| 20 | 8,44 | 16,31 | 18,31 | Fuori dal primo ciclo |

La fascia 12–16 GiB riguarda il subtotale pianificato del modello e del grafo.
La riserva serve per l'ammissione. Queste colonne non stimano l'RSS né
garantiscono pressione 1. Misurare separatamente picco fisico del processo,
RSS, allocazioni Metal, memoria compressa, page-in e swap. Non sommare
contatori sovrapposti della memoria unificata. Tenere d'occhio le allocazioni
lazy di MTP. Verificare se sono già incluse nella stima del grafo.

## Sequenza di lavoro e decisioni

### P0.2 · Riferimento ripetibile

Prima di cronometrare B, ripetere A con lo stesso input e output forzato
su 256 posizioni, più codice greedy HTTP a 512 token. Tenere separati
prefill, primo token, decode e fine HTTP. Misurare sia OFF sia ON con
gli stessi limiti. Registrare byte logici per token, miss e stato termico
disponibile. Se a conteggi uguali il rapporto massimo/minimo del decode
supera 1,10 su due prove, ripetere. Se supera 1,20 sospendere il confronto
e diagnosticare il regime lento. Non eliminare i giri sfavorevoli.

Integrare almeno un caso breve per chat, codice e prosa con stop naturale,
con criteri di correttezza fissati prima del confronto. Conservare i quattro
casi P0.1 per continuità. Non combinare i tempi dei casi nuovi con quelli
troncati. Rivedere la divergenza OFF/ON sulla prosa separatamente da A/B.

### P1.1 · Dalla correttezza al tempo

| Passo | Criterio di uscita |
|---|---|
| Test offline | N omesso e zero identici. Provare layer di confine, esclusione del draft, tensori mancanti, overflow, sovrapposizione, ammissione insufficiente, costo cache e rilascio dopo errore. |
| Canary N=1 | Confrontare con A prima OFF, poi ON. Stessi hash dei logits per posizioni forzate, top-k e token greedy. Verificare prefill 64/65/128 e coda, decode T=1, verifica T=2/3, accettazione, rifiuto, rollback e ripresa. Ogni differenza interrompe la progressione. |
| Controllo del percorso | Layer 0 servito direttamente e layer 1 ancora in streaming. Verificare ID, conteggi, zero lookup, zero byte di caricamento esplicito e zero letture CPU degli ID nel ramo diretto. Verificare i layer finali del tronco e il draft separatamente. |
| A/B N=4 | A e B nello stesso binario e stessa modalità MTP. Primo screen in ordine AB e BA. Solo dopo parità e un segnale ripetuto provare N=8. |
| Conferma | Almeno 3 coppie per stato, 5 se rumorose, ordine alternato. Ripetere sul binario di riferimento misurato per controllare che N=0 non sia regredito. Valutare N=12 e 16 una taglia per volta. |

Per ogni layer raccogliere visite per fase, accessi diretti, attese di
sincronizzazione, letture CPU degli ID, hit reali, duplicati nel batch, miss,
byte logici, tempi di preparazione, lettura e invio. Tenere i risultati in
memoria e scaricarli a fine richiesta nel profilo diagnostico. Evitare nuove
barriere GPU. Cronometrare separatamente una build senza diagnostica pesante.
Gli intervalli possono sovrapporsi. Un'attesa spostata al prossimo layer
o alla fine della risposta non costituisce un guadagno.

### Quando fermarsi

- Arresto immediato per pressione diversa da 1, osservazione ignota, aumento
  swap oltre 64 MiB, fallback, errore di parità o mancato rilascio. Niente
  override. Indagare ogni crescita persistente dello swap anche sotto soglia.
- Per passare da 4 a 8 layer richiedere riduzione verificata delle operazioni
  streaming e beneficio sul tempo per token in entrambe le coppie sul codice
  ON. Se il costo si sposta sulle pagine del GGUF, misurare i fault e il tempo
  della prima richiesta prima di decidere se studiare C.
- Per proporre un'integrazione puntare ad almeno il 10% di riduzione mediana
  dei ms/token sul codice ON oltre la variabilità del controllo, senza
  regressioni di correttezza. Approfondire ogni peggioramento oltre il 5%
  di TTFT o tempo a risposta completa rispetto al rumore. Nessuna promozione
  se il costo complessivo su richieste complete peggiora stabilmente.
- Se il vantaggio si ferma ai contatori interni, tenere A e localizzare la
  prima attesa esposta sui layer ancora in streaming. Solo allora valutare
  P1.2, sovrapposizione mirata fra letture e GPU. Nessuna previsione di
  throughput è un risultato fisico. La promozione richiede revisione esplicita.
