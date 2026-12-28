# Qwen4 su Mac mini M6 · Maximum e llama.cpp

28 dicembre 2026 · KN-06/07/19/22 · PR #5 · campagna `maximum-m6-20261228-133036`

**Maximum è il profilo predefinito del launcher HTTP Qwen4.** In questa prova
ha generato più token al secondo in 7 confronti su 8. Il vantaggio medio
è stato del 4,34%. Il secondo giro ha dato risultati più vicini, con un
leggero vantaggio di llama.cpp sul codice.

## Risultati

| Compito | llama.cpp tok/s | Maximum tok/s | Δ delle medie | Δ giro 1 | Δ giro 2 | Tempo HTTP medio llama.cpp → Maximum |
|---|---:|---:|---:|---:|---:|---:|
| Chat | 28,96 | 30,58 | +5,58% | +9,29% | +2,17% | 4,74 → 4,41 s |
| Codice | 36,76 | 38,93 | +5,90% | +12,70% | −0,47% | 14,30 → 13,44 s |
| Prosa | 31,48 | 32,87 | +4,42% | +8,47% | +0,54% | 12,52 → 12,00 s |
| JSON | 37,36 | 38,03 | +1,79% | +1,16% | +2,42% | 3,05 → 2,83 s |

[Dati delle 16 richieste](./2026-12-28-maximum-vs-llama-cpp-m6.csv). Per ciascun motore si calcola
la media aritmetica degli otto valori client_tps, dando lo stesso peso
a ogni richiesta. Il rapporto fra le medie non arrotondate (35,1017 e
33,6407 tok/s) dà +4,34%. Il massimo singolo di Korgis è 40,07 tok/s
sul codice. Il tempo HTTP sommato scende da 69,22 a 65,36 secondi
(−5,57%), esclusi avvio e riscaldamento. Sul codice il primo token
visibile arriva in media dopo 302 ms contro 382 ms.

## Metodo e limiti

- Mac mini M6 da 32 GiB, Metal, Qwen4-35B-A3B da 61,7 GiB,
  SHA-256 `9f4ec1d7a5d00d838ff14ba914076367dd5fa9e58bcb502d0b958de1673ba956`.
- Korgis Native `4b680db5f7521dce899308784582a882104fcc0c` e llama.cpp
  1.2.0 build 13368 `7b923e60a`. Ordine llama.cpp, Maximum, Maximum,
  llama.cpp. Due giri, quattro richieste misurate per avvio, contesto 4096,
  zero token di prompt riutilizzati. Entrambi con MTP verificato dai
  contatori nativi. I contatori dei due motori hanno semantiche diverse.
- In ciascun motore gli hash del testo si ripetono. Fra motori differiscono
  in tutti i casi. Chat, codice e prosa raggiungono il limite di 128, 512
  e 384 token. Solo i JSON terminano spontaneamente, entrambi validi,
  97 token con Maximum contro 102 con llama.cpp. Nessuna conclusione di
  equivalenza qualitativa o superiorità generale da due giri.
- Pressione di sistema 1 e 2 per entrambi, nessun campione a 4. Swap di
  sistema da 6,44 GiB a un picco di 13,69 GiB nell'intera campagna.
  Le misure RSS dei processi con pesi mappati non consentono di attribuire
  tutta la memoria Metal. Il [risparmio RSS del 52–62%](2026-12-26-llama-cpp-vs-korgis-native-m6.md)
  riguarda Static2 con MTP spento in una prova distinta.
- Il confronto misura l'intero motore derivato da DwarfStar di Salvatore
  Sanfilippo. Per isolare il contributo di Korgis serve il controllo upstream.

## Riproduzione

Seguire la [procedura HTTP](../QWEN4-ENGINE-V0.1.md#http-placement-and-validation)
con la stessa build di llama.cpp e `screen --maximum --rounds 2`.
Il runner avvia i binari direttamente. Il test fisico riguarda la configurazione
residente, mentre la scelta implicita del launcher è coperta dai test offline.
Per ridurre la memoria scegliere esplicitamente `--profile memory`,
`balanced`, `performance` o `auto`. CLI e bench restano su Static2.
