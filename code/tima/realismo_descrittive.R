# TEST DI REALISMO (piano, sezione 10): analisi descrittive.
#   accuratezza per gruppo con IC 95% e test contro il 50%; sensibilità e specificità per il riconoscimento del
#   sintetico; AUC con la confidenza come punteggio; accordo fra valutatori (kappa di Fleiss).
# STATO: provato SOLO su risposte simulate (scripts/realismo_descrittive_simulato.R). Nessuna risposta reale letta.
#
# Definizioni
#   Risposta corretta: "sintetico" per un profilo sintetico, "reale" per un profilo reale.
#   Gruppi: reale, braccio di riferimento, braccio di confronto, sintetici (i due bracci insieme), tutti.
#   Sensibilità = accuratezza sui sintetici (totale e per braccio); specificità = accuratezza sui reali.
#   Punteggio per l'AUC: +confidenza se la risposta è "sintetico", -confidenza se è "reale" (da -5 a +5).
#     AUC su tutte le risposte riunite: sintetici contro reali, e ciascun braccio contro i reali.
#   Kappa di Fleiss a due categorie: su tutti i profili e per tipo di profilo.
# Incertezza (ogni valutatore giudica ogni profilo: le risposte non sono indipendenti)
#   a) binomiale esatto (IC di Clopper-Pearson e test contro 0,5): tratta le risposte come indipendenti;
#   b) bootstrap a due vie (si ricampionano i valutatori e, dentro ogni tipo, i profili), IC a percentili;
#   c) test contro il 50% con modello misto: glmer(corretta ~ 1 + (1 | valutatore) + (1 | profilo)), P di Wald
#      dell'intercetta; stessa regola di realismo_glmer.R per stime singolari e avvisi di convergenza.
#   Kappa: bootstrap sui profili (valutatori fissi), IC a percentili.
#   Lo script riporta a), b) e c); quale va nel manoscritto lo decide il PI in base alla prova simulata.
#
# File delle risposte (CSV): valutatore, profilo, tipo, risposta, confidenza (intero da 1 a 5); disegno completo.
# Uso: Rscript realismo_descrittive.R risposte.csv --rif NOME --conf NOME [--out cartella] [--B 5000] [--seed 20261120]
suppressPackageStartupMessages(library(lme4))

auc <- function(score, pos) {            # Mann-Whitney con ranghi medi; pos = TRUE per i sintetici
  r <- rank(score); n1 <- as.numeric(sum(pos)); n0 <- as.numeric(sum(!pos))
  (sum(r[pos]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}
fleiss <- function(Y) {                  # Y: valutatori x profili, 0/1
  n <- nrow(Y); n1 <- colSums(Y); n0 <- n - n1
  Pbar <- mean((n1^2 + n0^2 - n) / (n * (n - 1))); p <- mean(n1) / n; Pe <- p^2 + (1 - p)^2
  if (Pe == 1) NA_real_ else (Pbar - Pe) / (1 - Pe)
}
GRUPPI <- c("reale", "rif", "conf", "sintetici", "tutti")
sel <- function(tipo, g) switch(g, sintetici = tipo != "reale", tutti = rep(TRUE, length(tipo)), tipo == g)
stat <- function(Y, S, tipo) {           # accuratezze (5) e AUC (3)
  C <- Y; C[, tipo == "reale"] <- 1 - C[, tipo == "reale"]
  a <- sapply(GRUPPI, function(g) mean(C[, sel(tipo, g)]))
  pos <- rep(tipo != "reale", each = nrow(Y)); tt <- rep(tipo, each = nrow(Y)); s <- as.vector(S)
  c(a, auc_sintetici = auc(s, pos), auc_rif = auc(s[tt != "conf"], pos[tt != "conf"]),
    auc_conf = auc(s[tt != "rif"], pos[tt != "rif"]))
}
boot2 <- function(Y, S, tipo, B) {       # bootstrap a due vie, profili ricampionati dentro il tipo
  ix <- split(seq_along(tipo), tipo)
  t(replicate(B, {
    ri <- sample.int(nrow(Y), replace = TRUE)
    pj <- unlist(lapply(ix, function(i) i[sample.int(length(i), replace = TRUE)]))
    stat(Y[ri, pj, drop = FALSE], S[ri, pj, drop = FALSE], tipo[pj])
  }))
}
p_misto <- function(Cg) {                # test contro il 50%: intercetta del modello misto
  d <- data.frame(y = as.vector(Cg), valutatore = factor(rep(seq_len(nrow(Cg)), ncol(Cg))),
                  profilo = factor(rep(seq_len(ncol(Cg)), each = nrow(Cg))))
  f <- function(ctrl) {
    w <- character(0)
    m <- withCallingHandlers(glmer(y ~ 1 + (1 | valutatore) + (1 | profilo), data = d, family = binomial, control = ctrl),
                             warning = function(e) { w <<- c(w, conditionMessage(e)); invokeRestart("muffleWarning") },
                             message = function(e) invokeRestart("muffleMessage"))
    co <- coef(summary(m))
    list(b0 = co[1, 1], es = co[1, 2], p = co[1, 4], singolare = isSingular(m), avviso = length(w) > 0)
  }
  r <- tryCatch(f(glmerControl()), error = function(e) list(b0 = NA, es = NA, p = NA, singolare = NA, avviso = TRUE))
  r$ristimato <- FALSE
  if (r$avviso) { r <- tryCatch(f(glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 1e5))),
                                error = function(e) list(b0 = NA, es = NA, p = NA, singolare = NA, avviso = TRUE))
                  r$ristimato <- TRUE }
  r
}
corrette <- function(Y, tipo) { C <- Y; C[, tipo == "reale"] <- 1 - C[, tipo == "reale"]; C }

if (!exists("SOLO_FUNZIONI")) {
  a <- commandArgs(trailingOnly = TRUE)
  opt <- function(k, def = NA) { i <- match(k, a); if (is.na(i) || i == length(a)) def else a[i + 1] }
  rif <- opt("--rif"); conf <- opt("--conf"); outdir <- opt("--out")
  B <- as.integer(opt("--B", 5000)); seed <- as.integer(opt("--seed", 20261120)); path <- a[1]
  if (is.na(path) || startsWith(path, "--") || is.na(rif) || is.na(conf))
    stop("uso: Rscript realismo_descrittive.R risposte.csv --rif NOME --conf NOME [--out cartella] [--B 5000] [--seed N]")
  f <- commandArgs(FALSE); root <- normalizePath(file.path(dirname(sub("--file=", "", f[grep("--file=", f)])), ".."))
  if (is.na(outdir)) outdir <- file.path(root, "06_realismo")
  dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
  # ------------------------------------------------------------ lettura e controlli
  d <- read.csv(path, colClasses = "character", na.strings = character(0), check.names = FALSE)
  need <- c("valutatore", "profilo", "tipo", "risposta", "confidenza")
  if (!all(need %in% names(d))) stop("colonne mancanti: ", paste(setdiff(need, names(d)), collapse = ", "))
  for (c in need) d[[c]] <- trimws(d[[c]])
  if (any(d[need] == "")) stop("valori mancanti: decidere prima come trattarli (non previsto dal piano)")
  if (any(duplicated(d[c("valutatore", "profilo")]))) stop("coppie valutatore-profilo ripetute")
  if (max(tapply(d$tipo, d$profilo, function(x) length(unique(x)))) > 1) stop("un profilo ha più di un tipo")
  bad <- setdiff(unique(d$risposta), c("reale", "sintetico")); if (length(bad)) stop("risposte non previste: ", paste(bad, collapse = ", "))
  bad <- setdiff(unique(d$tipo), c("reale", rif, conf)); if (length(bad)) stop("tipi non previsti: ", paste(bad, collapse = ", "))
  if (!all(c("reale", rif, conf) %in% d$tipo)) stop("manca un tipo di profilo (reale, riferimento o confronto)")
  bad <- setdiff(unique(d$confidenza), as.character(1:5)); if (length(bad)) stop("confidenza non prevista: ", paste(bad, collapse = ", "))
  val <- sort(unique(d$valutatore)); pro <- sort(unique(d$profilo))
  if (nrow(d) != length(val) * length(pro)) stop("disegno non completo: non tutti i valutatori hanno giudicato tutti i profili")
  i <- cbind(match(d$valutatore, val), match(d$profilo, pro))
  Y <- S <- matrix(NA_real_, length(val), length(pro)); Y[i] <- as.numeric(d$risposta == "sintetico")
  S[i] <- ifelse(d$risposta == "sintetico", 1, -1) * as.numeric(d$confidenza)
  tipo <- d$tipo[match(pro, d$profilo)]; tipo <- ifelse(tipo == "reale", "reale", ifelse(tipo == rif, "rif", "conf"))
  nome <- c(reale = "reale", rif = rif, conf = conf, sintetici = "sintetici (i due bracci)", tutti = "tutti i profili")
  # ------------------------------------------------------------ stime
  set.seed(seed); C <- corrette(Y, tipo); oss <- stat(Y, S, tipo); bt <- boot2(Y, S, tipo, B)
  q <- apply(bt, 2, quantile, c(0.025, 0.975), na.rm = TRUE)
  A <- do.call(rbind, lapply(GRUPPI, function(g) {
    Cg <- C[, sel(tipo, g), drop = FALSE]; b <- binom.test(sum(Cg), length(Cg), 0.5); m <- p_misto(Cg)
    if (m$avviso) stop("modello misto, gruppo ", g, ": avviso di convergenza anche dopo la seconda stima; decide il PI")
    data.frame(gruppo = nome[[g]], misura = switch(g, reale = "accuratezza = specificità", tutti = "accuratezza", "accuratezza = sensibilità"),
               n_profili = ncol(Cg), n_risposte = length(Cg), corrette = sum(Cg), accuratezza = mean(Cg),
               ic_binomiale_lo = b$conf.int[1], ic_binomiale_hi = b$conf.int[2], p_binomiale = b$p.value,
               ic_bootstrap_lo = q[1, g], ic_bootstrap_hi = q[2, g], p_modello_misto = m$p,
               misto_singolare = m$singolare, misto_ristimato = m$ristimato)
  }))
  U <- data.frame(confronto = c("sintetici contro reali", paste(rif, "contro reali"), paste(conf, "contro reali")),
                  auc = oss[6:8], ic_bootstrap_lo = q[1, 6:8], ic_bootstrap_hi = q[2, 6:8])
  kap <- function(Yk) { k <- fleiss(Yk); b <- replicate(B, fleiss(Yk[, sample.int(ncol(Yk), replace = TRUE), drop = FALSE]))
                        c(k, quantile(b, c(0.025, 0.975), na.rm = TRUE)) }
  K <- do.call(rbind, lapply(c("tutti", "reale", "rif", "conf"), function(g) {
    k <- kap(Y[, sel(tipo, g), drop = FALSE])
    data.frame(profili = nome[[g]], n_profili = sum(sel(tipo, g)), n_valutatori = nrow(Y), kappa_fleiss = k[1],
               ic_bootstrap_lo = k[2], ic_bootstrap_hi = k[3]) }))
  V <- do.call(rbind, lapply(seq_along(val), function(r) {
    s <- stat(Y[r, , drop = FALSE], S[r, , drop = FALSE], tipo)
    data.frame(valutatore = val[r], accuratezza = s[["tutti"]], sensibilita = s[["sintetici"]], specificita = s[["reale"]],
               auc_sintetici_contro_reali = s[["auc_sintetici"]], confidenza_media = mean(abs(S[r, ]))) }))
  info <- sprintf("R %s, lme4 %s, B = %d, seed %d", getRversion(), packageVersion("lme4"), B, seed)
  for (x in c("A", "U", "K", "V")) { o <- get(x); o$nota <- info
    write.csv(o, file.path(outdir, paste0("descrittive_", c(A = "accuratezza", U = "auc", K = "kappa", V = "valutatori")[[x]], ".csv")), row.names = FALSE) }
  options(width = 200); print(A[, -ncol(A)], digits = 3, row.names = FALSE); print(U, digits = 3, row.names = FALSE)
  print(K, digits = 3, row.names = FALSE); print(V, digits = 3, row.names = FALSE)
}
