# TEST DI REALISMO (piano, sezione 10): confronto fra bracci sintetici con modello logistico a effetti misti,
# effetti casuali incrociati per valutatore e per profilo. glmer di lme4 (decisione del PI del 18/11/2026,
# dopo la prova su risposte simulate: 06_realismo/simulazione/REALISMO_PROVA_SIMULATA.md, sezione 4).
#
# STATO: provato SOLO su risposte simulate. Nessuna risposta reale è stata letta.
#
# Modello (analisi primaria, solo profili sintetici):
#   logit P(risposta = "sintetico") = b0 + b1 * [braccio = confronto] + u_valutatore + v_profilo
#   glmer(y ~ x_conf + (1 | valutatore) + (1 | profilo), family = binomial), Laplace, impostazioni predefinite.
#   b1 < 0: i profili del braccio di confronto sono riconosciuti come sintetici meno spesso di quelli di riferimento.
# Inferenza su b1: odds ratio, intervallo di Wald al 95% (b1 ± 1,96 ES), P di Wald (decisione del PI del 18/11/2026).
# Con --con-reali il modello usa tutti i profili, con il tipo a tre livelli; b1 resta il contrasto confronto - riferimento.
#
# Stima singolare o avvisi di convergenza (regola fissata prima di vedere le risposte reali, confermata dal PI il 18/11/2026):
#   - stima singolare (una DS degli effetti casuali pari a zero): si riporta il modello così com'è, come nella prova
#     simulata, dove le repliche singolari erano incluse nella taratura; la colonna "singolare" lo segnala;
#   - avviso di convergenza: si ristima una sola volta con optimizer = "bobyqa", maxfun = 1e5; si riporta la seconda
#     stima e si conservano tutte e due nel file; se l'avviso resta, lo script si ferma senza scrivere il risultato.
#
# File delle risposte (CSV, una riga per valutatore e profilo): valutatore, profilo, tipo, risposta[, confidenza]
#   tipo = reale | <braccio di riferimento> | <braccio di confronto>;  risposta = reale | sintetico
# Uso: Rscript realismo_glmer.R risposte.csv --rif NOME --conf NOME [--con-reali] [--out cartella]
suppressPackageStartupMessages(library(lme4))
a <- commandArgs(trailingOnly = TRUE)
opt <- function(k) { i <- match(k, a); if (is.na(i) || i == length(a)) NA else a[i + 1] }
con_reali <- "--con-reali" %in% a
rif <- opt("--rif"); conf <- opt("--conf"); outdir <- opt("--out")
path <- a[1]
if (is.na(path) || startsWith(path, "--") || is.na(rif) || is.na(conf))
  stop("uso: Rscript realismo_glmer.R risposte.csv --rif NOME --conf NOME [--con-reali] [--out cartella]")
f <- commandArgs(FALSE); root <- normalizePath(file.path(dirname(sub("--file=", "", f[grep("--file=", f)])), ".."))
if (is.na(outdir)) outdir <- file.path(root, "06_realismo")
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)

# ---------------------------------------------------------------- lettura e controlli (gli stessi di realismo_misto.py)
d <- read.csv(path, colClasses = "character", na.strings = character(0), check.names = FALSE)
need <- c("valutatore", "profilo", "tipo", "risposta")
if (!all(need %in% names(d))) stop("colonne mancanti: ", paste(setdiff(need, names(d)), collapse = ", "))
for (c in need) d[[c]] <- trimws(d[[c]])
if (any(is.na(d[need])) || any(d[need] == "")) stop("valori mancanti: decidere prima come trattarli (non previsto dal piano)")
if (any(duplicated(d[c("valutatore", "profilo")]))) stop("coppie valutatore-profilo ripetute")
if (max(tapply(d$tipo, d$profilo, function(x) length(unique(x)))) > 1) stop("un profilo ha più di un tipo")
bad <- setdiff(unique(d$risposta), c("reale", "sintetico")); if (length(bad)) stop("risposte non previste: ", paste(bad, collapse = ", "))
bad <- setdiff(unique(d$tipo), c("reale", rif, conf)); if (length(bad)) stop("tipi non previsti: ", paste(bad, collapse = ", "))
if (!all(c(rif, conf) %in% d$tipo)) stop("manca il braccio di riferimento o di confronto")
d$y <- as.integer(d$risposta == "sintetico")

# ---------------------------------------------------------------- modello
if (con_reali) {
  d$x_conf <- as.numeric(d$tipo == conf); d$x_reale <- as.numeric(d$tipo == "reale")
  form <- y ~ x_conf + x_reale + (1 | valutatore) + (1 | profilo)      # riferimento = braccio rif
} else {
  d <- d[d$tipo %in% c(rif, conf), ]; d$x_conf <- as.numeric(d$tipo == conf)
  form <- y ~ x_conf + (1 | valutatore) + (1 | profilo)
}
stima <- function(nome, ctrl) {
  w <- character(0)
  m <- withCallingHandlers(glmer(form, data = d, family = binomial, control = ctrl),
                           warning = function(e) { w <<- c(w, conditionMessage(e)); invokeRestart("muffleWarning") },
                           message = function(e) invokeRestart("muffleMessage"))
  co <- coef(summary(m)); vc <- as.data.frame(VarCorr(m)); b <- co["x_conf", 1]; es <- co["x_conf", 2]
  data.frame(stima = nome, modello = if (con_reali) "tutti i profili" else "solo sintetici", riferimento = rif,
             confronto = conf, n_risposte = nrow(d), n_valutatori = length(unique(d$valutatore)),
             n_profili = length(unique(d$profilo)), b1 = b, b1_es = es, odds_ratio = exp(b),
             or_lo = exp(b - 1.96 * es), or_hi = exp(b + 1.96 * es), p_wald = co["x_conf", 4], intercetta = co[1, 1],
             ds_valutatore = vc$sdcor[vc$grp == "valutatore"], ds_profilo = vc$sdcor[vc$grp == "profilo"],
             singolare = isSingular(m), avviso_convergenza = length(w) > 0, avvisi = paste(unique(w), collapse = " || "))
}
r <- stima("predefinita", glmerControl())
if (r$avviso_convergenza) r <- rbind(r, stima("bobyqa", glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 1e5))))
r$riportata <- seq_len(nrow(r)) == nrow(r)
r$R <- as.character(getRversion()); r$lme4 <- as.character(packageVersion("lme4"))
print(t(r))
if (r$avviso_convergenza[nrow(r)]) stop("avviso di convergenza anche dopo la seconda stima: nessun risultato scritto; decide il PI")
write.csv(r, file.path(outdir, if (con_reali) "modello_misto_glmer_con_reali.csv" else "modello_misto_glmer.csv"), row.names = FALSE)
