# Qwen4 su Mac mini M6 32 GiB | Confronto HTTP tra tre motori

KN-06/07/21/22 · Esperimento locale. Il [confronto a 2 GiB](QWEN4-M6-P01-STREAMING.md) è stato eseguito il 26 dicembre 2026. Per riprodurlo usare il commit `19fe11a`.

Confrontiamo il tempo necessario per ottenere la stessa risposta e il costo in
memoria. Prima misuriamo quanto cambia ciascun motore attivando MTP. Poi
confrontiamo i motori a parità di modalità. L'opzione `static2` serve a capire
quanto incide la gestione degli esperti dentro Korgis Native.

| Profilo | Revisione o build | Percorso dei pesi e MTP |
|---|---|---|
| `llama` | [llama.cpp 7b923e60](https://github.com/ggml-org/llama.cpp/commit/7b923e60af99239b876f33c192b736623ab573cf) con `--build-llama` | `mmap`, offload Metal completo, cache prompt disattivata, `none` o `draft-mtp` con massimo due draft |
| `dwarfstar` | [DwarfStar upstream 3386db40](https://github.com/antirez/ds4/commit/3386db4074203644fe089be721aa20a4c8069b7a) | Metal senza streaming esplicito degli esperti, MTP off/on |
| `native` | Korgis Native compilato da `git archive HEAD` | Stessa politica degli esperti di DwarfStar, MTP off/on |
| `static2`, opzionale | Stesso binario di `native` | Streaming SSD, budget 2 GiB, 701 slot effettivi, quattro worker utility, MTP off/on |
| `dwarfstar_static2`, opzionale | Stesso binario di `dwarfstar` | Streaming SSD, budget 2 GiB, 701 slot richiesti dal controllo, limite di quattro lettori, MTP off/on |

Il percorso chiamato `resident` nel report indica l'assenza dello streaming
esplicito. Non garantisce che ogni pagina del GGUF resti in RAM. Il confronto
`static2/native` include cache, staging e worker. Da solo non isola il costo
di una chiamata `pread`. La baseline congelata `bcead18` resta separata.

## P0.1 · Confronto a 2 GiB sul Mac

I tentativi precedenti con i pesi residenti si sono interrotti per pressione
di memoria. Il confronto seguente esegue soltanto i due profili in streaming,
con i controlli rigorosi. La build deve appartenere alla revisione corrente.
Usare una cartella nuova e conservare quella di `3956785` per i risultati storici.

Usare un terminale arm64 sul Mac inventariato, Git, Python 3, strumenti di
compilazione Apple con Metal e CMake. Lasciare liberi la porta 18195 e il Mac
da altri server di inferenza e benchmark. La preparazione scarica i sorgenti
esterni alle revisioni indicate. Il modello deve già trovarsi in
`~/Personal/ds4-qwen4/gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf`.
Per un altro percorso aggiungere `--model "/percorso/modello.gguf"` sia a
`probe` sia a `screen`. Servono gli stessi byte. SHA-256 atteso
`9f4ec1d7a5d00d838ff14ba914076367dd5fa9e58bcb502d0b958de1673ba956`.

```bash
cd "$HOME/Personal/korgis-native" && (
  set -e
  git fetch origin experiment/qwen4-m6-cross-runtime
  T=$(date +%Y%m%d-%H%M%S)
  W="$HOME/Personal/korgis-cross-$T"
  D="$HOME/Personal/korgis-native-results/cross-$T"
  git worktree add --detach "$W" 19fe11afc23e4e2f5092d6f37a511922deab593d
  cd "$W"
  R=scripts/run-qwen4-cross-runtime.py
  echo "Worktree $W"
  echo "Risultati $D"
  python3 "$R" prepare --build-dir "$D/build" --build-llama
  python3 "$R" probe --build-dir "$D/build" --out "$D/probe" --profiles dwarfstar_static2 static2
  python3 "$R" screen --build-dir "$D/build" --out "$D/screen" --rounds 2 --profiles dwarfstar_static2 static2
  cat "$D/screen/summary.md"
)
```

Il probe esegue quattro richieste. Lo screen misura 32 richieste oltre a otto
riscaldamenti. Confrontare `static2_off/dwarfstar_static2_off` e
`static2_on/dwarfstar_static2_on`, poi il beneficio on/off per ciascun motore.
La colonna `Decode ms saved/token` è la mediana delle differenze per giro
`1000 / tok_s_riferimento - 1000 / tok_s_candidato`. Un valore positivo
indica un risparmio. Verificare sempre testo, lunghezza, stabilità e tempo totale.

Entrambi i profili usano chunk 128, lo stesso budget per staging e cache e
un limite di quattro thread `pread`. Il [codice upstream](https://github.com/antirez/ds4/blob/3386db4074203644fe089be721aa20a4c8069b7a/ds4_metal.m)
parte da nove. Il runner imposta `DS4_METAL_STREAMING_EXPERT_PREAD_THREADS=4`
anche per DwarfStar. Solo Korgis Native espone i log per verificare pool e QoS.
Il runner rifiuta capacità effettive diverse da 701 slot. Controllare anche
staging, memoria, presenza nei log dell'encoder vision e pressione. La memoria
totale può differire. Il confronto comprende le differenze tra revisioni dei
motori, incluse vision e telemetria, e non attribuisce il risultato a una singola patch.

I contatori numerici per richiesta di Korgis Native sono in
`summary.json → runs[].results.<caso>.mtp` e `.moe_decode`.
Per DwarfStar la verifica MTP rimane a livello di sessione. L'assenza dei
contatori per richiesta non equivale a zero letture o zero cicli.

## Altri profili e build

Senza `--profiles` il runner conserva i tre profili residenti. Il comando
sopra prepara tutti i binari ma non carica il modello in llama.cpp. Per usare un
`llama-server` già disponibile sostituire `--build-llama` con
`--llama-server "/percorso/llama-server"`. La versione e l'hash del binario
sono registrati. In questo caso la revisione del sorgente rimane sconosciuta.
I log della compilazione sono `build/external-build.log` e `build/native/build.log`.

`probe` prova una richiesta di codice con limite di 48 token per configurazione.
Controlla avvio, backend, streaming HTTP e attività MTP. Non usare le latenze
di questa fase come confronto. Il blocco si interrompe al primo errore.

`screen` avvia un server alla volta su loopback, esegue un riscaldamento di
massimo otto token e invia quattro richieste senza riavviare il processo.
Ogni configurazione parte in un processo nuovo. Il secondo giro inverte
l'ordine delle configurazioni. L'ordine delle richieste resta fisso. Non viene
svuotata la cache di sistema. Per approfondire un risultato stabile usare
`--rounds 4` o `--rounds 6` su `screen` con una nuova directory di output.

I messaggi sintetici sono quelli del [runner HTTP MTP](../../scripts/run-qwen4-mtp-http-local.py).
Tutti ricevono lo stesso payload per caso, contesto 4096, temperatura 0, seed
42 e thinking disattivato. I limiti sono 128 token per la chat italiana, 512
per il codice, 384 per la prosa italiana e 256 per il JSON. I due server DS4
usano chunk 128 e `DS4_QWEN4_MTP_PREFILL=off` per evitare che la politica
automatica cambi con lo streaming. Le implementazioni e le profondità di
speculazione possono differire tra motori.

## Interpretazione

1. Controllare `screen/summary.md`. Solo `screen_complete_review_required`
   contiene tutti gli abbinamenti. Leggere avvisi, risposte complete e
   dispersione tra i giri prima di interpretare i rapporti.
2. Partire da `native_on/native_off`, `dwarfstar_on/dwarfstar_off` e
   `llama_on/llama_off`. Confrontare poi `native_off/llama_off` e
   `native_on/llama_on`. Un rapporto di tempo di 0,80 equivale al 20% di
   tempo in meno. Un rapporto di decode di 1,20 equivale al 20% di tok/s in più.
   I rapporti sono calcolati per giro prima della mediana.
3. Il TTFT misura il primo contenuto visibile. Il decode lato client usa
   `(completion_tokens - 1) / (ultimo evento testuale - primo evento testuale)`.
   Il raggruppamento dei token in SSE può alterare la stima, soprattutto per
   risposte brevi. Il tempo totale HTTP include il prefill ed esclude l'avvio.
4. Le mediane grezze includono i troncamenti. `Matched complete time ratio`
   richiede in ogni coppia fine naturale, identico hash del testo, stessa
   quantità di token di prompt, cache e risposta, senza errori del validatore
   JSON dove applicabile. `n/a` indica che manca un confronto omogeneo.
   Conteggi uguali non dimostrano l'identità dei token di input. Rivedere i
   testi prima di trarre conclusioni sulla correttezza.
5. In `summary.json` consultare `runs[].mtp`. llama.cpp espone draft generati
   e accettati, Korgis Native cicli di verifica e primi draft accettati per
   richiesta nel report completo. DwarfStar espone solo il totale di sessione
   allo shutdown. Include il riscaldamento e deve mostrare più cicli dei token
   di warmup. Evitare confronti diretti tra tassi con denominatori diversi.
6. Confrontare RSS campionato, pressione, swap e variazioni VM. L'RSS del
   processo e le statistiche dell'intero Mac si sovrappongono. Per `static2`
   leggere anche `arms[].results.<caso>.metrics.moe_decode` in `report.json`.
   I byte logici di `pread` possono essere serviti dalla cache del sistema.

## Arresti e verifica

Il runner controlla l'identità del modello e delle build. Pressione diversa
da 1, crescita dello swap oltre 64 MiB rispetto all'inizio, backend inatteso
o MTP non verificabile interrompono la campagna. Leggere `report.json`
(campo `error`), `memory.jsonl` e il `server.log` della configurazione.
Le misure incomplete non producono una classifica. Se un profilo non entra
in memoria, documentare lo stop. Per isolare un'altra coppia usare ad esempio
`--profiles native static2` con lo stesso worktree e `--build-dir`, dando
nuove destinazioni a `--out`. Non unire campagne separate come giri abbinati.

Condividere `summary.md` e `summary.json`. Tenere locali `report.json`,
log e risposte testuali, che possono contenere percorsi e informazioni
sull'host. Per controllare la matrice e i test sintetici senza caricare il GGUF
eseguire dalla radice del repository

```bash
python3 scripts/run-qwen4-cross-runtime.py plan --profiles dwarfstar_static2 static2
python3 tests/test_qwen4_cross_runtime.py -v
```
