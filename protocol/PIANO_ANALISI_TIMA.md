# PIANO DI ANALISI STATISTICA: TIMA (versione 1.0, 4 novembre 2026)

Rivista obiettivo: NEJM AI. Reporting: TRIPOD+AI.
Questo piano va congelato prima di qualunque generazione o modello. Ogni deviazione va registrata in `DEVIAZIONI.md` con data e motivo.

---

## 0. ISTRUZIONI PER CLAUDE CODE

- Lavora in Python, ambiente con versioni fissate (`requirements.txt` con versioni esatte).
- Seed globale 20261104; ogni seed derivato va registrato.
- Non modificare i file di input; verifica SHA256 all'avvio.
- Esegui per fasi (sezione 13). Al termine di ogni fase: report, poi fermati e attendi approvazione del PI.
- Prima del run completo esegui un pilota (fase 3) e stima i tempi di calcolo.
- Nessuna scelta analitica non prevista da questo piano senza approvazione del PI.
- Ambiente conda: `GIANMARCONEJMAI`.
- GPU: NVIDIA RTX 5070 (Blackwell, 12 GB). Usare PyTorch con CUDA 12.8 o successivo. Nella fase 1 verificare `torch.cuda.is_available()` e il nome della GPU; se la GPU non è vista, fermarsi e segnalarlo (non proseguire su CPU in silenzio).
- Attivare la GPU in CTGAN e TVAE (parametro GPU di SDV, verificare il nome nella versione installata) e in XGBoost (`device="cuda"`).
- Parallelizzare per fold: più addestramenti dei generatori contemporanei sulla GPU; il numero di processi paralleli si decide nel pilota (fase 3) in base a VRAM e tempi misurati.
- La CPU è condivisa con un altro progetto: limitare i processi CPU (random forest, MICE) a metà dei core disponibili.

---

## 1. DOMANDA E IPOTESI

**Domanda.** La supervisione clinica TIMA (curatela del database e constraint clinici di generazione) migliora i dati sintetici tabulari in coerenza clinica, fedeltà statistica, utilità predittiva per la mortalità e realismo percepito, senza peggiorare la privacy?

**Ipotesi primarie**
- H1 (COVID): un modello addestrato su sintetici TIMA (G1) ha AUC sui pazienti reali maggiore di un modello addestrato su sintetici senza constraint (G0).
- H2 (GIROC): un modello addestrato su sintetici TIMA completi (G-TIMA) ha AUC sui pazienti reali maggiore di un modello addestrato su sintetici da dati grezzi (G-raw).

**Ipotesi secondarie**
- H3: G0 e G-raw producono una quota misurabile di record clinicamente impossibili; G1 e G-TIMA zero per costruzione.
- H4: TSTR-TIMA è più vicino a TRTR (riferimento) di TSTR senza TIMA, in discriminazione e calibrazione.
- H5 (GIROC): la sola curatela (G-cur vs G-raw) e i soli constraint (G-TIMA vs G-cur) contribuiscono ciascuno al miglioramento.
- H6: il guadagno TIMA è presente con tutte le famiglie di generatori e di modelli predittivi.

---

## 2. DATI

| Coorte | File | N | Eventi | Outcome |
|---|---|---|---|---|
| COVID Brussels 2020 | `covid_TIMA_clean.csv` | 238 | 30 (12.6%) | `Death` |
| GIROC centro singolo, curato | `GIROC_SANDON_FINALE.csv` | 303 | 38 (12.5%) | `DECESSO_EARLY` |
| GIROC centro singolo, grezzo | `GIROC_CENTRO_ANONIMIZZATO.csv` | 305, usare i 303 con stesso `PAZ_ID` | 38 | `DECESSO_EARLY` |

- `PAZ_ID` è la chiave comune: i fold di cross-validation sono definiti su `PAZ_ID` e sono **identici per tutti i bracci** della stessa coorte.
- GIROC grezzo: escludere 2 record [ID REDATTI] (esclusi dal PI, patologia non interpretabile), così grezzo e curato hanno gli stessi 303 pazienti.
- COVID: 3 valori di `HospitalDays` già corretti (errore di battitura, `HospitalDays = ICUlength`).
- Outcome GIROC: mortalità a 30 giorni, in ospedale o in altro ospedale.
- Solo variabili preoperatorie nel GIROC.

**Variabili escluse come predittori** (restano nei dati per la generazione, non entrano nel modello di mortalità):
- COVID: `HospitalDays`, `ICUlength`, `Intubation` (eventi del ricovero, successivi alla baseline). Sono generate e vincolate, ma il modello predittivo usa solo le variabili di ammissione.
- GIROC: `EUROSCORE_IMPUTATO`, `VALVOLE_IMPUTATE` (indicatori tecnici), `PAZ_ID`.

---

## 3. BRACCI DI GENERAZIONE

### COVID (effetto dei soli constraint)
| Braccio | Dati di partenza | Constraint |
|---|---|---|
| G0 | curato | nessuno |
| G1 | curato | TIMA COVID (sezione 4.1) |

### GIROC (effetto di curatela e constraint)
| Braccio | Dati di partenza | Constraint |
|---|---|---|
| G-raw | grezzo, solo pulizia tecnica | nessuno |
| G-cur | curato | nessuno |
| G-TIMA | curato | TIMA GIROC (sezione 4.2) |

**Pulizia tecnica del grezzo (G-raw), e niente di più:** rimozione spazi iniziali e finali; stringa vuota = mancante; variabili numeriche convertite a numero; codici testuali lasciati come categorie distinte (es. `NO`, `no`, `0` restano tre categorie); mancanti numerici imputati con la stessa MICE in-fold usata per il curato, ma senza alcuna regola clinica. Il braccio G-raw usa il proprio schema di variabili anche per i reali di test (confronto end-to-end: cosa si ottiene senza curatela).

---

## 4. CONSTRAINT TIMA (vincoli rigidi, 0 violazioni nei reali)

### 4.1 COVID
**A. Dominio**: Age intero 24-99; BMI 17.3-47.84; Sex in {m, f}; Ethnicity in {Caucasian, Arab, African, Turk, Asian, Hispanic}; binarie in {0,1}; lobi intero 0-5; CTScore intero 0-25; Leukocytes 2.2-43.0; Neutrophil e Lymphocyt 0-100; CRP e CK > 0; AST, ALT interi > 0; HospitalDays, ICUlength interi >= 0.

**B. Coerenza clinica**
- B1 Intubation = 1 ⇒ ICUlength >= 1
- B2 Neutrophil + Lymphocyt <= 100
- B3 lobi = 0 ⇔ CTScore = 0
- B4 lobi <= CTScore <= 5 × lobi
- B5 ACE.i + ARB.s <= 1
- B6 StatinsPreH = 1 ⇒ (Hypercholesterolemia = 1 oppure Diabetes = 1)
- B7 Death = 1 ⇒ HospitalDays >= 1
- B8 HospitalDays >= ICUlength

### 4.2 GIROC (verificate a 0 violazioni sul file curato)
**A. Dominio**: binarie in {0,1}; FE intero 10-80; LOGISTIC_EUROSCORE 0.7-79; NUMERODIREDO in {0,1,2,3}; ACCESSO in {0,1,2}; categorie ammesse come osservate per ETA_FASCIA, SEDE_IE, LESIONE_*, TIPO_PREGRESSAPROTESI_DER.

**B. Coerenza clinica e strutturale**
- G1 N_VALVOLE_COINVOLTE = IE_AORTICA + IE_MITRALICA + IE_TRICUSPIDALE + IE_POLMONARE
- G2 N_VALVOLE_COINVOLTE >= 1
- G3 IE_MULTIVALVOLARE = 1 ⇔ N_VALVOLE_COINVOLTE >= 2
- G4 SEDE_IE = concatenazione A, M, T, Pol delle IE_* = 1
- G5 LESIONE_X = "nessuna" ⇔ IE_X = 0 (per ogni valvola)
- G6 PROTESI_X_TESTUALE = 1 ⇒ IE_X = 1
- G7 almeno una PROTESI_X_TESTUALE = 1 ⇒ PREGRESSAPROTESI_DER = 1
- G8 PREGRESSAPROTESI_DER = 1 ⇒ REDOSI_NO = 1
- G9 TIPO_PREGRESSAPROTESI_DER = "nessuna" ⇔ PREGRESSAPROTESI_DER = 0
- G10 ND = 1 ⇒ nessun altro indicatore di patogeno = 1
- G11 REDOSI_NO = 0 ⇔ NUMERODIREDO = 0
- G12 DIALISI = 1 ⇒ irc = 1
- G13 IMAlt48H + IMAlt90GG <= 1 (categorie esclusive: infarto entro 48 ore oppure entro 90 giorni)

G11 e G12 sono diventate rigide dopo due correzioni di codifica nei reali decise dal PI, applicate solo al curato. [Dettagli a livello individuale omessi nella copia pubblica.]

**Regole valutate e NON imposte (situazioni clinicamente possibili, decisione del PI):**
- INTUBPRE = 1 ⇒ SHOCK = 1: regola non imposta, per controesempi clinicamente possibili. [Dettagli di piccoli gruppi omessi.]
- Emocoltura_negativa = 1 ⇒ ND = 1: regola non imposta, per controesempi clinicamente possibili. [Dettagli di piccoli gruppi omessi.]

**Implementazione**: constraint nativi SDV dove disponibili (Inequality, ScalarRange, FixedCombinations), altrimenti campionamento con rifiuto. Registrare per ogni generazione il tasso di rifiuto. Un constraint deve agire solo in generazione, mai sui reali.

---

## 5. GENERATORI

- **Primario**: CTGAN (SDV, versione fissata).
- **Controllo**: TVAE e Gaussian Copula (SDV), ognuno in tutti i bracci.
- **Iperparametri CTGAN**: fissati a priori dopo il pilota (fase 3) e poi congelati: epoche scelte con la curva di quality score su training del primo fold (griglia 1000, 3000, 10000, 30000), batch size multiplo di 10 compatibile con N di training, altri parametri di default. Lo stesso valore per tutti i bracci della coorte.
- **Seed del generatore**: 3 per ogni fold esterno (analisi primaria); variabilità tra seed riportata separatamente.
- **Dimensione del sintetico**: 1×, 5×, 10× il training (primaria 5×); 50× come sensibilità.
- Il generatore vede **solo** il training del fold esterno.

---

## 6. SCHEMA DI VALIDAZIONE (anti-leakage)

- Cross-validation esterna **5 fold stratificata sull'outcome, ripetuta 10 volte** (50 split), definita su `PAZ_ID`, uguale per tutti i bracci della coorte.
- In ogni split, nell'ordine e solo sul training:
  1. imputazione (solo GIROC: MICE con outcome sul training; per il test un imputatore stimato sul training **senza** outcome, applicato ai pazienti di test);
  2. addestramento del generatore e campionamento del sintetico;
  3. tuning del modello predittivo con CV interna 5 fold sui dati di addestramento del braccio (reali per TRTR, sintetici per TSTR);
  4. valutazione su test reale mai visto.
- Nessun dato del test entra in imputazione, generazione, selezione delle variabili o tuning.

**Regimi di addestramento del modello predittivo**
| Sigla | Addestramento | Test |
|---|---|---|
| TRTR | reali di training | reali di test |
| TSTR-x | sintetici del braccio x | reali di test |
| TRSTR-x | reali + sintetici del braccio x (augmentation) | reali di test |

---

## 7. MODELLI PREDITTIVI

- Regressione logistica penalizzata (elastic net; alpha e l1_ratio tunati in CV interna).
- Random forest.
- XGBoost.
- Variabili continue standardizzate nel training; categoriche one-hot con categorie fissate sul training.
- Analisi primaria: regressione logistica penalizzata. Le altre due sono secondarie (H6).

---

## 8. METRICHE

**8.1 Utilità predittiva (sul test reale)**
- Discriminazione: AUC. Endpoint primario: ΔAUC = AUC(TSTR-TIMA) − AUC(TSTR-controllo), stimata come media sui 50 split; IC 95% con bootstrap stratificato (2000 repliche) delle predizioni out-of-fold di ciascuna ripetizione, combinato fra ripetizioni.
- Calibrazione: intercetta e slope di calibrazione (regressione logistica del logit predetto), curve di calibrazione con loess, Brier score e scaled Brier.
- Utilità clinica: decision curve analysis, net benefit fra soglie di rischio 5% e 40%.
- Distanza da TRTR: |AUC(TSTR) − AUC(TRTR)| e differenza di slope.

**8.2 Coerenza clinica (H3)**: percentuale di righe sintetiche che violano ciascuna regola della sezione 4, per braccio, con IC 95% (Wilson).

**8.3 Fedeltà statistica**
- SDV Quality Report: column shapes (KS complement, TV complement) e column pair trends (correlation e contingency similarity), per variabile e complessivi.
- Distinguibilità: AUC di un classificatore reale vs sintetico (gradient boosting, CV 5 fold); pMSE.
- Conservazione delle associazioni: coefficienti del modello logistico non penalizzato reale vs sintetico (confronto di segno e grandezza).

**8.4 Privacy**
- DCR (distance to closest record) sintetico-training confrontata con test-training (rapporto e quinto percentile).
- NNDR.
- Copie esatte (conteggio).
- Membership inference: AUC dell'attacco basato su distanza (training vs test come membri e non membri).

**8.5 Spiegabilità e stabilità**: SHAP sul modello logistico e su XGBoost; correlazione di Spearman dei ranghi d'importanza fra modello TRTR e modelli TSTR.

**8.6 Equità (sottogruppi)**: AUC e calibrazione per sesso, fascia d'età (< 65, ≥ 65), etnia (COVID), tricuspide coinvolta sì/no (GIROC). Solo descrittivo, con IC 95%; nessun test se eventi < 10 nel sottogruppo.

---

## 9. CONFRONTI E TEST

**Gerarchia (controllo dell'errore di tipo I, test a cascata a livello 0.05):**
1. H1: ΔAUC G1 − G0, COVID, regressione logistica, 5×.
2. H2: ΔAUC G-TIMA − G-raw, GIROC, regressione logistica, 5×.
3. H5: ΔAUC G-cur − G-raw e G-TIMA − G-cur.
4. Tutto il resto è secondario ed esplorativo, riportato con IC 95% senza p-value aggiustati.

**Test della differenza fra bracci**: test t corretto per CV ripetuta (Nadeau-Bengio) sulle 50 differenze appaiate di AUC; il bootstrap del punto 8.1 come conferma.

---

## 10. TEST DI REALISMO (in cieco)

- Profili: per ogni coorte 60 reali + 60 sintetici controllo (G0 o G-raw) + 60 sintetici TIMA (G1 o G-TIMA), ordine casuale; il sintetico è campionato dal generatore addestrato su tutta la coorte (non dai fold).
- Valutatori: almeno 5 clinici per coorte, non coinvolti nello studio, ignari della proporzione.
- Risposta: reale o sintetico, confidenza 1-5, e un campo libero facoltativo "motivo".
- Analisi: accuratezza per braccio con IC 95% e test contro 50%; sensibilità e specificità per il riconoscimento del sintetico; area sotto la curva usando la confidenza come punteggio; accordo fra valutatori (kappa di Fleiss); confronto TIMA vs controllo con modello logistico a effetti misti (valutatore e profilo come effetti casuali).
- Analisi qualitativa dei motivi indicati per i profili riconosciuti come sintetici.
- Questa fase produce solo i file di somministrazione; la raccolta delle risposte è manuale.

---

## 11. CALCOLO E POTENZA

- Con 30 e 38 eventi la precisione dell'AUC è limitata: riportare la semiampiezza attesa dell'IC 95% per AUC 0.75 (circa ± 0.09 con 30 eventi) e dichiarare lo studio come valutazione metodologica, non come sviluppo di un modello clinico.
- Stima dei tempi nel pilota: numero di addestramenti dei generatori = split (50) × seed (3) × bracci × generatori. Se il tempo stimato supera la capacità disponibile, ridurre **nell'ordine**: TVAE e Gaussian Copula a 5×2 CV; seed da 3 a 1 per i generatori secondari; dimensione 50× eliminata. L'analisi primaria (CTGAN, 5×10, 3 seed) non si riduce senza approvazione del PI.

---

## 12. OUTPUT ATTESI

**Tabelle**
1. Caratteristiche delle due coorti (reali).
2. Reali vs sintetici per braccio (descrittiva).
3. Violazioni dei constraint per regola e per braccio.
4. Fedeltà statistica e distinguibilità per braccio.
5. Utilità predittiva: AUC, slope, intercetta, Brier per regime, braccio, modello.
6. Privacy per braccio.
7. Test di realismo.

**Figure**
1. Disegno dello studio (flusso dati, fold, bracci).
2. ΔAUC con IC 95% per coorte, generatore, modello (forest plot).
3. Curve di calibrazione TRTR vs TSTR per braccio.
4. Decision curve.
5. Violazioni dei constraint (barre per regola).
6. Concordanza SHAP.

**Riproducibilità**: tutti gli script, i fold (file con `PAZ_ID` e fold), i seed, le versioni dei pacchetti, i log, gli SHA256 di input e output.

**Struttura cartelle**: `00_input/`, `01_fold/`, `02_generazione/`, `03_metriche_fedelta/`, `04_predizione/`, `05_privacy/`, `06_realismo/`, `07_tabelle_figure/`, `logs/`.

---

## 13. FASI DI ESECUZIONE (fermarsi alla fine di ognuna)

1. **Setup**: ambiente, verifica SHA256, lettura dati, controllo N ed eventi, verifica dei constraint sui reali (devono dare 0 violazioni).
2. **Fold**: creazione dei 50 split per coorte su `PAZ_ID`, salvati su file; controllo della stratificazione.
3. **Pilota**: 1 split, 1 seed, CTGAN in tutti i bracci; curva epoche e quality score; tempi di calcolo; proposta degli iperparametri da congelare. **Approvazione PI.**
4. **Generazione completa** di tutti i bracci e fold, con log del tasso di rifiuto.
5. **Coerenza e fedeltà** (8.2, 8.3).
6. **Predizione** (sezioni 6-9).
7. **Privacy** (8.4).
8. **Spiegabilità ed equità** (8.5, 8.6).
9. **Materiale del test di realismo** (sezione 10).
10. **Tabelle e figure finali**, report complessivo.

---

## 14. LIMITI DA DICHIARARE

- Due coorti piccole, monocentriche, con 30 e 38 eventi.
- Nella coorte COVID la curatela non è valutabile (il grezzo non è disponibile); lo è solo nel GIROC.
- Le regole TIMA sono definite dal PI sui dati osservati: rischio di adattamento al dataset, mitigato dalla verifica su due malattie diverse.
- Il test di realismo dipende dalla competenza dei valutatori.
