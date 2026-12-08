# ADDENDUM AL PIANO: FASE 6b, REPLICA CONFERMATIVA DEL FILTRO TIMA

Versione 1.0, 10 novembre 2026. Scritto e congelato PRIMA di qualunque generazione della fase 6b.
Questo addendum si aggiunge a PIANO_ANALISI_TIMA.md e non modifica l'esito confermativo della fase 6 (H1 non rifiutata, gerarchia ferma), che resta riportato così com'è.

---

## 1. MOTIVAZIONE

Nella fase 6 i constraint TIMA imposti durante l'addestramento del CTGAN (G1, G-TIMA) hanno ridotto l'AUC rispetto ai controlli. Un'analisi esplorativa post hoc (REPORT_ESPLORATIVA_FILTRO.md) ha mostrato che le stesse regole applicate solo come filtro a posteriori sui sintetici di G0 costano quasi nulla in AUC (−0,011) ed eliminano tutte le righe clinicamente impossibili. Nel GIROC la curatela ha inoltre aumentato le colonne apprese da 49 a 63, in gran parte derivabili.

Poiché questi risultati sono stati osservati guardando i dati, la fase 6b li sottopone a una replica confermativa con generatori nuovi, mai visti, e con ipotesi e analisi fissate in anticipo.

## 2. BRACCI NUOVI

Seed del generatore per tutta la fase 6b: **20261110** (mai usato prima). CTGAN con gli iperparametri congelati (30000 epoche, batch 190 COVID e 240 GIROC, altri parametri di default). Stessi 50 split della fase 2, stessa imputazione in-fold.

**COVID**
- **G0n**: CTGAN senza constraint, addestrato sul curato.
- **G0n-filt**: i sintetici di G0n, filtrati a posteriori con le regole TIMA COVID (A, B1-B8). Nessun nuovo addestramento.

**GIROC**
- **G-base-TIMA**: CTGAN addestrato sul curato ridotto alle sole colonne di base, con le colonne derivate ricavate dopo il campionamento e il filtro TIMA applicato a posteriori.
  - Colonne NON apprese dal generatore (14), ricavate dopo il campionamento:
    - IE_X = 1 se LESIONE_X diversa da "nessuna", altrimenti 0 (4 colonne);
    - PROTESI_X_TESTUALE = 1 se LESIONE_X = "non specificata", altrimenti 0 (4 colonne);
    - N_VALVOLE_COINVOLTE, IE_MULTIVALVOLARE, SEDE_IE dalle IE_* (3 colonne);
    - PREGRESSAPROTESI_DER = 0 se TIPO_PREGRESSAPROTESI_DER = "nessuna", altrimenti 1 (1 colonna);
    - EUROSCORE_IMPUTATO e VALVOLE_IMPUTATE: indicatori tecnici, esclusi (2 colonne).
  - Colonne apprese: 49, come nel grezzo.
  - Filtro a posteriori: tutte le regole A e G1-G14; G1-G6, G9 e G14 sono soddisfatte per costruzione, le altre (G7, G8, G10-G13 e dominio) agiscono come filtro.

**Dimensione dopo il filtro.** Per confrontare file della stessa dimensione: si campiona 10× il training, si applica il filtro, e si prendono le prime righe accettate fino a 5× il training. Se ne restano meno di 5×, si usano tutte e lo si riporta.

**Comparatori della fase 6** (già disponibili, non rigenerati): G1, G-raw, G-cur, con il seed principale 20261104. I confronti sono appaiati per split.

## 3. IPOTESI CONFERMATIVE (in ordine gerarchico)

Modello: regressione logistica elastic net con la griglia congelata, regime TSTR, sintetico 5×. Test su pazienti reali di test mai visti.

- **H1b (COVID, non inferiorità)**: AUC(G0n-filt) − AUC(G0n) non inferiore a −0,03.
- **H2b (COVID, superiorità)**: AUC(G0n-filt) > AUC(G1).
- **H3b (GIROC, non inferiorità)**: AUC(G-base-TIMA) − AUC(G-raw) non inferiore a −0,03.
- **H3c (GIROC, superiorità)**: AUC(G-base-TIMA) > AUC(G-cur).

**Gerarchia**: H1b, poi H2b, poi H3b, poi H3c, a livello 0,05. Se un'ipotesi non è confermata, le successive sono solo descrittive.

**Statistica**
- Differenze appaiate sui 50 split.
- Non inferiorità: confermata se il limite inferiore dell'intervallo di confidenza al 95% bilaterale, corretto con Nadeau-Bengio, è superiore a −0,03.
- Superiorità: test t corretto di Nadeau-Bengio, unilaterale, alfa 0,025.
- Bootstrap delle predizioni out-of-fold (2000 repliche) come conferma, come nella fase 6.
- Il margine −0,03 è stato scelto a priori come differenza di AUC clinicamente trascurabile, pari a circa un terzo della variabilità fra split osservata in fase 6.

## 4. ANALISI SECONDARIE (descrittive)

- Righe impossibili prima e dopo il filtro, per regola, in G0n e G-base-TIMA.
- Righe rimaste dopo il filtro e prevalenza dei decessi prima e dopo, confrontata con i reali.
- Calibrazione (intercetta, slope), Brier, decision curve per tutti i bracci.
- TRSTR per tutti i bracci.
- Random forest e XGBoost.
- Distribuzione dell'AUC per split (minimo, quartili, massimo, split con AUC < 0,65) per G0n, G0n-filt, G-base-TIMA, confrontata con G1 e G-TIMA.
- Replica dell'analisi post hoc: confronto G0n-filt contro G0-filt della fase esplorativa (stabilità fra seed).

## 5. REGOLE OPERATIVE

- Il file dei sintetici non filtrati va sempre salvato accanto a quello filtrato.
- Stessa robustezza delle fasi 4-6: done.json, ripresa, blocco anti doppia istanza, avanzamento, heartbeat, avvio automatico (logs/fase_corrente = 6b).
- Nessuna analisi della fase 6b può essere vista prima che tutti i lavori siano completati.
- Questo addendum va salvato con il suo SHA256 in DEVIAZIONI.md prima di lanciare la generazione.

## 6. LIMITI DA DICHIARARE

- L'idea del filtro a posteriori è nata da un'analisi post hoc; la fase 6b la conferma con generatori nuovi, ma sugli stessi pazienti.
- I comparatori G1, G-raw e G-cur provengono dalla fase 6 con un seed diverso.
- Nel GIROC il braccio G-base-TIMA cambia due cose insieme (colonne di base e filtro): l'effetto separato è stimabile solo in modo descrittivo, dal confronto con G-cur-filt della fase esplorativa.
