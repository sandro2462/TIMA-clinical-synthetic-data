# ADDENDUM AL PIANO: FASE 6c-S, SENSIBILITÀ CON LA SCALA DELL'EUROSCORE CORRETTA

Versione 1.0, 6 dicembre 2026. Scritto e congelato PRIMA di qualunque calcolo della fase 6c-S (generazione, imputazione, predizione o analisi dell'esito).
Si aggiunge a PIANO_ANALISI_TIMA.md, ADDENDUM_FASE_6B.md e ADDENDUM_FASE_6C.md (SHA256 `64f5655c…`). Non modifica l'esito confermativo della fase 6c, che resta quello riportato in REPORT_FASE_6C.md.

## 1. MOTIVAZIONE

Nella fase 6c LOGISTIC_EUROSCORE è stato usato come registrato. In due centri il valore è in frazione invece che in percentuale (DEVIAZIONI.md, 17/11 e 06/12/2026). Il controllo per centro (passo 1, 06/12/2026, `02_generazione/fase6c/preparazione/scale_per_centro.csv`, senza esiti né AUC) mostra:

- TV (sviluppo): 137 valori osservati su 137 sotto 1, mediana 0,07;
- Molinette - Torino (test): 93 valori osservati su 95 sotto 1, mediana 0,16; 2 valori già in percentuale (12,46 e 49);
- nessun altro centro con scala in frazione. VERONA, SANRAF, LE (mediane 3,4-4,5, alcuni valori fra 0,5 e 0,95) e GE (un valore 0,08) restano come registrati per decisione del PI.

La fase 6c-S ripete la 6c con la scala corretta, come analisi di sensibilità.

## 2. DISEGNO: IDENTICO ALLA 6c

- Dati: SALSANO.xlsx, foglio analisi2 (SHA256 `7e26e847…`), stessa armonizzazione (decisioni del PI del 15/11/2026).
- Coorte: stesse esclusioni della 6c, 4820 pazienti (sviluppo 3595, test 1225).
- Split: stessi centri di sviluppo e di test (test = CUNEO, SACCO, Molinette - Torino, VA, BG), letti da `02_generazione/fase6c/preparazione/split_pazienti.csv`.
- Generazione: CTGAN, stessi 5 seed (20261113-20261117), 2000 epoche, batch 240.
- Bracci: M0, M0-filt e M1, costruiti come nella 6c.
- Regole: le stesse regole congelate (A e G1-G14), compreso il dominio di LOGISTIC_EUROSCORE 0,7-79, con l'adattamento di ACCESSO già usato nella 6c.
- Predizione: TSTR con sintetico 5× e TRTR sullo sviluppo reale; stesso modello primario (elastic net con griglia congelata, CV interna a 5 fold) e, descrittivi, XGB e RF con le griglie congelate.
- Statistiche: stesso bootstrap (2000 repliche dei pazienti di test, stratificato per esito, seed 20261113, stessa estrazione per tutti i confronti) e stessi test di DeLong appaiati per seed.

## 3. UNICA DIFFERENZA

Nei centri TV e Molinette - Torino, i valori di LOGISTIC_EUROSCORE sotto 1 si moltiplicano per 100, sia nello sviluppo sia nel test, dopo l'armonizzazione e prima dell'imputazione. I valori già ≥ 1 restano come registrati. Tutti gli altri centri restano come registrati.

## 4. IMPUTAZIONE

MICE rifatta da capo con i valori corretti, con la stessa procedura della 6c: adattata sul solo sviluppo, con l'esito come predittore nello sviluppo; nel test si applica il modello dello sviluppo senza esito; stesso seed (20261113); stesso arrotondamento (FE intero, EuroSCORE a 2 decimali).

## 5. ANALISI

- **H1c** (M0-filt − M0, non inferiorità con margine −0,03) e **H2c** (M0-filt − M1, superiorità, valutata secondo la stessa gerarchia), con le stesse statistiche della 6c: ΔAUC medio sui 5 seed, DS fra seed, IC 95% bootstrap, DeLong appaiato per seed.
- È un'analisi di sensibilità: il risultato confermativo resta quello della 6c congelata; la 6c-S si riporta accanto.
- Si riportano anche, in modo descrittivo:
  - violazioni per regola prima del filtro in M0 5×, con e senza la regola A di dominio;
  - mortalità nei sintetici (M0, M0-filt, M1) e nei reali di sviluppo;
  - calibrazione (intercetta e slope), Brier e scaled Brier;
  - AUC del TRTR;
  - AUC per centro di test (centri con meno di 10 eventi segnalati come solo descrittivi).

## 6. ROBUSTEZZA ED ESECUZIONE

- Come nella 6c: un lavoro è completo solo con done.json atomico; ripresa dopo interruzione; blocco anti doppia istanza; file di avanzamento con soli conteggi e tempi; riavvio automatico con `logs/fase_corrente` = 6cs.
- Output separati da quelli della 6c (`02_generazione/fase6cs/`, `04_predizione/fase6cs/`); i file della 6c non si modificano.
- Nessun risultato si guarda prima che tutti i lavori siano finiti.
- A fine calcolo: REPORT_FASE_6CS.md, con i risultati della 6c-S accanto a quelli della 6c.
- Questo addendum va salvato con il suo SHA256 in DEVIAZIONI.md prima di qualunque calcolo.
