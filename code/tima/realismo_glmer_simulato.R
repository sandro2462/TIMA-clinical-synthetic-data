# TEST DI REALISMO: prova di glmer (lme4) sulle STESSE risposte simulate di realismo_misto.py --simula.
# Solo risposte simulate (06_realismo/simulazione/SIMULATO_risposte.csv.gz). Nessuna risposta reale.
#
# Modello: y ~ x_conf + (1 | valutatore) + (1 | profilo), famiglia binomiale, approssimazione di Laplace
# (nAGQ = 1, l'unica disponibile con effetti casuali incrociati), impostazioni predefinite di lme4.
# Inferenza su b1: (a) Wald, b1 ± 1,96 ES e P da z; (b) rapporto di verosimiglianza contro il modello senza x_conf.
# Uso: Rscript realismo_glmer_simulato.R
suppressPackageStartupMessages({library(lme4); library(parallel)})
args <- commandArgs(trailingOnly = FALSE)
root <- normalizePath(file.path(dirname(sub("--file=", "", args[grep("--file=", args)])), ".."))
out <- file.path(root, "06_realismo", "simulazione")
D <- read.csv(gzfile(file.path(out, "SIMULATO_risposte.csv.gz")), stringsAsFactors = FALSE)
D$x_conf <- as.numeric(D$tipo == "conf")
L <- split(D, list(D$scenario, D$rep), drop = TRUE)

fit1 <- function(d) {
  w <- character(0)
  h <- function(e) { w <<- c(w, conditionMessage(e)); invokeRestart("muffleWarning") }
  m1 <- withCallingHandlers(glmer(y ~ x_conf + (1 | valutatore) + (1 | profilo), data = d, family = binomial),
                            warning = h, message = function(e) invokeRestart("muffleMessage"))
  m0 <- withCallingHandlers(glmer(y ~ 1 + (1 | valutatore) + (1 | profilo), data = d, family = binomial),
                            warning = function(e) invokeRestart("muffleWarning"),
                            message = function(e) invokeRestart("muffleMessage"))
  co <- coef(summary(m1)); vc <- as.data.frame(VarCorr(m1))
  lr <- as.numeric(2 * (logLik(m1) - logLik(m0)))
  data.frame(scenario = d$scenario[1], disegno = d$disegno[1], b1_vero = d$b1_vero[1], rep = d$rep[1],
             n_risposte = nrow(d), b1 = co["x_conf", 1], b1_es = co["x_conf", 2], p_wald = co["x_conf", 4],
             p_lrt = pchisq(max(lr, 0), 1, lower.tail = FALSE), intercetta = co[1, 1],
             ds_valutatore = vc$sdcor[vc$grp == "valutatore"], ds_profilo = vc$sdcor[vc$grp == "profilo"],
             singolare = isSingular(m1), avviso_convergenza = any(grepl("converge|unable|eigenvalue", w)),
             avvisi = paste(unique(w), collapse = " || "))
}
t0 <- Sys.time()
R <- do.call(rbind, mclapply(L, fit1, mc.cores = 12))
R <- R[order(R$scenario, R$rep), ]
stopifnot(nrow(R) == length(L), all(is.finite(R$b1)), all(is.finite(R$b1_es)))
R$lo <- R$b1 - 1.96 * R$b1_es; R$hi <- R$b1 + 1.96 * R$b1_es
big <- R[R$scenario == 0, ]; R <- R[R$scenario > 0, ]
write.csv(big, file.path(out, "SIMULATO_glmer_recupero_parametri.csv"), row.names = FALSE)
write.csv(R, file.path(out, "SIMULATO_glmer_repliche.csv"), row.names = FALSE)
S <- do.call(rbind, lapply(split(R, R$scenario), function(g) data.frame(
  disegno = g$disegno[1], b1_vero = g$b1_vero[1], repliche = nrow(g), b1_media = mean(g$b1),
  ds_empirica_di_b1 = sd(g$b1), es_medio = mean(g$b1_es),
  copertura_IC95_wald = mean(g$lo <= g$b1_vero & g$b1_vero <= g$hi),
  wald_p_sotto_0.05 = mean(g$p_wald < 0.05), lrt_p_sotto_0.05 = mean(g$p_lrt < 0.05),
  ds_valutatore_media = mean(g$ds_valutatore), ds_profilo_media = mean(g$ds_profilo),
  ds_profilo_zero = mean(g$ds_profilo < 1e-4), ds_valutatore_zero = mean(g$ds_valutatore < 1e-4),
  singolari = mean(g$singolare), avvisi_convergenza = mean(g$avviso_convergenza))))
write.csv(S, file.path(out, "SIMULATO_glmer_taratura.csv"), row.names = FALSE)
cat("R", as.character(getRversion()), "lme4", as.character(packageVersion("lme4")), "; minuti",
    round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "\n")
print(big[, c("b1", "b1_es", "p_wald", "p_lrt", "intercetta", "ds_valutatore", "ds_profilo", "singolare", "avvisi")])
print(S, digits = 3)
print(table(R$avvisi))
