# ADDENDUM AL PIANO: FASE 6c, VALIDAZIONE ESTERNA MULTICENTRICA DEL FILTRO TIMA

Versione 1.0, 13 novembre 2026. Scritto e congelato PRIMA di qualunque generazione e di qualunque analisi dell'esito sulla coorte multicentrica.
Si aggiunge a PIANO_ANALISI_TIMA.md e ad ADDENDUM_FASE_6B.md. Non modifica gli esiti confermativi delle fasi 6 e 6b, che restano riportati come sono.

## 1. MOTIVAZIONE

Nella fase 6b la non inferiorità del filtro TIMA a posteriori (H1b) non è stata dimostrata per mancanza di precisione: ΔAUC +0,007, limite inferiore −0,034 contro un margine di −0,03, con 30 eventi. Nel GIROC centro SANDON (38 eventi) le analisi di sensibilità S1-S2 hanno mostrato che il vantaggio apparente dei dati grezzi dipendeva in parte da ADD_EUROSCORE e distanza_in_gg (mancanti in circa l'80% dei pazienti e imputate con l'esito) e da codifiche eterogenee.

La fase 6c ripete le ipotesi principali su una coorte indipendente di dimensione adeguata, con validazione esterna per centro.

Prima della stesura sono stati guardati solo: numero di pazienti per centro, numero totale di eventi, percentuale di mancanti per variabile. Nessuna associazione con l'esito.

## 2. DATI

- File: SALSANO.xlsx, foglio analisi2 (5.255 pazienti, registro GIROC).
- Esclusi: tutti i pazienti del centro SANDON (305, già usati nelle fasi 1-6b) e i pazienti con DECESSO_EARLY mancante (38 in totale).
- Coorte della fase 6c: 4.912 pazienti, 527 decessi a 30 giorni (conteggi da confermare dallo script, senza guardare altro).
- Esito: DECESSO_EARLY (mortalità a 30 giorni, in ospedale o in altro ospedale).
- Nomi dei centri normalizzati togliendo gli spazi iniziali e finali (es. "Molinette - Torino").

### 2.1 Variabili

- Solo variabili preoperatorie, come nel piano: le stesse colonne usate da G-base-TIMA nella fase 6b.
- Escluse a priori: ADD_EUROSCORE e distanza_in_gg (motivo: risultati di S1 nel centro SANDON; distanza_in_gg ha significato non documentato).
- Armonizzazione di PREGRESSAPROTESI e NEOPLASIA con la stessa regola del curato SANDON, applicata in modo automatico:
  - NEOPLASIA: 1 e varianti di "sì" → 1; 0, NO e varianti → 0; cella vuota → 0.
  - PREGRESSAPROTESI: B, M, U → tipo corrispondente; SI e varianti → "non specificato"; 0, NO e varianti → "nessuna"; cella vuota → "nessuna".
- Lesioni e protesi (LESIONE_X, TIPO_PREGRESSAPROTESI_DER e colonne derivate): stessa tabella di conversione da PATOLOGIADERIVATADALLENDOCARDITE usata per il SANDON. Prima della generazione lo script elenca i codici non presenti nella tabella con la loro frequenza (senza esito); il PI ne decide la conversione e la decisione si registra in DEVIAZIONI.md prima del lancio.
- Continue mancanti (FE, LOGISTIC_EUROSCORE): MICE come in fase 4, adattato solo sui centri di sviluppo. Nello sviluppo usa anche l'esito, come previsto dal piano; nel test si applica il modello di imputazione dello sviluppo, senza esito.

## 3. SPLIT ESTERNO PER CENTRO

- I pazienti con CENTRO vuoto (608) stanno sempre nello sviluppo.
- I 22 centri con nome si mettono in ordine casuale con seed 20261113. Si assegnano al test, nell'ordine, finché il test raggiunge almeno 1.200 pazienti. Tutti gli altri centri vanno nello sviluppo.
- Lo split si fa una sola volta, prima di qualunque generazione, e si salva (elenco dei centri di test, numero di pazienti ed eventi per gruppo).
- Se il test ha meno di 100 eventi, si aggiunge il centro successivo nell'ordine casuale. È l'unica regola di aggiustamento consentita.

## 4. BRACCI

CTGAN con gli altri iperparametri congelati della fase 4. Batch 240.
Epoche: 2.000. Motivo: con circa 3.700 righe di sviluppo e batch 240 si hanno circa 15-16 passi per epoca, quindi circa 31.000 passi di ottimizzazione, equivalenti ai circa 30.000 del SANDON (1 passo per epoca × 30.000 epoche). Scelta fatta sui passi, non sui risultati.
Seed del generatore: 20261113, 20261114, 20261115, 20261116, 20261117 (5 ripetizioni per braccio).

- M0: CTGAN senza constraint sulle colonne di base; colonne derivate ricavate dopo il campionamento come in G-base-TIMA; nessun filtro.
- M0-filt: lo stesso campione di M0, filtrato a posteriori con tutte le regole A e G1-G14 (con la correzione su G2 registrata il 10/11). Nessun nuovo addestramento.
- M1: CTGAN con i constraint TIMA imposti durante l'addestramento, con lo stesso metodo di G-TIMA della fase 6, sulle stesse colonne.

Dimensione dei file: si campiona 10× lo sviluppo; M0 = prime 5n righe; M0-filt = prime righe accettate fino a 5n; M1 = prime 5n righe. Se dopo il filtro restano meno di 5n righe si usano tutte e lo si riporta.

Riferimento reale: TRTR, modello addestrato sui pazienti reali di sviluppo e testato sui centri di test.

## 5. IPOTESI CONFERMATIVE (in ordine gerarchico)

Modello: regressione logistica elastic net con la griglia congelata. Regime TSTR: addestramento sui sintetici 5×, test sui pazienti reali dei centri di test, mai visti dal generatore né dal modello.

- H1c (non inferiorità): AUC(M0-filt) − AUC(M0) non inferiore a −0,03.
- H2c (superiorità): AUC(M0-filt) > AUC(M1).

Gerarchia: H1c, poi H2c, livello 0,05. Se H1c non è confermata, H2c è solo descrittiva.

Statistica:
- Per ogni seed si calcola ΔAUC sugli stessi pazienti di test. La stima principale è la media dei ΔAUC sui 5 seed.
- Intervallo di confidenza al 95%: bootstrap dei pazienti di test (2.000 repliche, stratificato per esito, seed 20261113); in ogni replica si ricalcola la media dei ΔAUC sui 5 seed, con i modelli fissi.
- Non inferiorità confermata se il limite inferiore è superiore a −0,03.
- Superiorità confermata se il limite inferiore dell'intervallo al 95% bilaterale è superiore a 0 (equivale a un test unilaterale con alfa 0,025).
- Conferma: test di DeLong appaiato per ciascun seed, riportato accanto.
- Si riporta anche la deviazione standard dei ΔAUC fra seed.

## 6. ANALISI SECONDARIE (descrittive)

- Righe clinicamente impossibili per regola in M0 e M1 prima del filtro; righe rimaste dopo il filtro in M0-filt.
- Prevalenza dei decessi nei sintetici prima e dopo il filtro, confrontata con lo sviluppo reale.
- Calibrazione (intercetta, slope), Brier e scaled Brier, decision curve (soglie 0,05-0,40) per M0, M0-filt, M1 e TRTR.
- Distanza di ogni braccio dal TRTR in AUC.
- XGBoost e random forest con le griglie congelate.
- AUC per singolo centro di test (solo descrittiva, senza test se un centro ha meno di 10 eventi).

## 7. REGOLE OPERATIVE

- Prima della generazione: split salvato, codici non mappati risolti, tabella di armonizzazione salvata, tutto registrato in DEVIAZIONI.md.
- Prova breve in _test (20 epoche, un seed) senza guardare metriche; poi misura dei tempi su un addestramento completo e stima della durata totale.
- Il file non filtrato si salva sempre accanto a quello filtrato.
- Stessa robustezza delle fasi precedenti: done.json, ripresa, blocco anti doppia istanza, avanzamento, heartbeat, avvio automatico (logs/fase_corrente = 6c).
- Nessun risultato della fase 6c viene visto prima che tutti i lavori siano completati.
- Questo addendum va salvato con il suo SHA256 in DEVIAZIONI.md prima di qualunque calcolo sull'esito.

## 8. LIMITI DA DICHIARARE

- Le regole A e G1-G14 e la scelta di escludere ADD_EUROSCORE e distanza_in_gg derivano dal lavoro sul centro SANDON, ma la coorte della fase 6c non contiene nessun paziente del SANDON.
- Il curato multicentrico non esiste: il confronto grezzo contro curato (H3) non si ripete sulla fase 6c; resta l'analisi del SANDON.
- Lo stesso registro GIROC è usato in EndoSysScore e nel lavoro EHJ Digital Health (TSTR con CTGAN); la domanda della fase 6c è diversa (filtro a posteriori contro constraint in addestramento).
- I 608 pazienti senza centro non possono entrare nel test esterno.
- Un solo split esterno: la variabilità fra centri è descritta, non stimata.
