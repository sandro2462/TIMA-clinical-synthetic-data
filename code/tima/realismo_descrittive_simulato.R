# Prova di realismo_descrittive.R su risposte SIMULATE: taratura di IC e test delle analisi descrittive del §10.
# Disegno registrato il 18/11/2026: 10 valutatori; 100 profili (40 reali, 30 + 30 sintetici). Nessuna risposta reale.
# Modello di simulazione: z = mu_tipo + u_valutatore + v_profilo + errore logistico; risposta "sintetico" se z > 0;
#   confidenza da 1 a 5 secondo |z| (soglie 0,6; 1,3; 2,1; 3,2). DS del valutatore 0,5, del profilo 0,7 (come nelle
#   prove precedenti). Scenario "nullo": mu = 0 per tutti (accuratezza vera 50%, AUC vera 0,5).
#   Scenario "effetto": mu = 0,4 (riferimento), -0,4 (confronto), -0,6 (reali), come nella prova del modello misto.
# Uso: Rscript realismo_descrittive_simulato.R [repliche = 1000] [B = 1000]
SOLO_FUNZIONI <- TRUE
f <- commandArgs(FALSE); here <- dirname(sub("--file=", "", f[grep("--file=", f)])); source(file.path(here, "realismo_descrittive.R"))
suppressPackageStartupMessages(library(parallel))
a <- commandArgs(TRUE); REP <- if (length(a) >= 1) as.integer(a[1]) else 1000L; B <- if (length(a) >= 2) as.integer(a[2]) else 1000L
out <- file.path(normalizePath(file.path(here, "..")), "06_realismo", "simulazione", "descrittive"); dir.create(out, showWarnings = FALSE)
SEED <- 20261121; SV <- 0.5; SP <- 0.7
SCEN <- list(nullo = c(reale = 0, rif = 0, conf = 0), effetto = c(reale = -0.6, rif = 0.4, conf = -0.4))
gen <- function(nv, n, mu) {             # n = c(reale, rif, conf)
  tipo <- rep(c("reale", "rif", "conf"), n)
  z <- outer(rnorm(nv, 0, SV), mu[tipo] + rnorm(length(tipo), 0, SP), "+") + rlogis(nv * length(tipo))
  Y <- (z > 0) * 1; S <- ifelse(z > 0, 1, -1) * (findInterval(abs(z), c(0.6, 1.3, 2.1, 3.2)) + 1)
  list(Y = Y, S = S, tipo = tipo)
}
# valori veri: accuratezza marginale per integrazione; AUC e kappa da una simulazione molto grande (300 valutatori, 10000 profili)
pmarg <- function(m) integrate(function(x) plogis(m + x) * dnorm(x, 0, sqrt(SV^2 + SP^2)), -Inf, Inf)$value
RNGkind("L'Ecuyer-CMRG"); set.seed(SEED)
VERO <- lapply(SCEN, function(mu) {
  ps <- c(reale = 1 - pmarg(mu[["reale"]]), rif = pmarg(mu[["rif"]]), conf = pmarg(mu[["conf"]]))
  g <- gen(300, c(4000, 3000, 3000), mu); s <- stat(g$Y, g$S, g$tipo)
  c(ps, sintetici = mean(ps[2:3]), tutti = sum(ps * c(.4, .3, .3)), s[6:8], kappa_tutti = fleiss(g$Y)) })
una <- function(i, mu) {
  g <- gen(10, c(40, 30, 30), mu); C <- corrette(g$Y, g$tipo); oss <- stat(g$Y, g$S, g$tipo)
  q <- apply(boot2(g$Y, g$S, g$tipo, B), 2, quantile, c(0.025, 0.975), na.rm = TRUE)
  r <- data.frame(rep = i, grandezza = names(oss), stima = oss, boot_lo = q[1, ], boot_hi = q[2, ], bin_lo = NA, bin_hi = NA,
                  p_bin = NA, p_misto = NA, singolare = NA, ristimato = NA, avviso = NA)
  for (k in 1:5) { Cg <- C[, sel(g$tipo, GRUPPI[k]), drop = FALSE]; b <- binom.test(sum(Cg), length(Cg), 0.5); m <- p_misto(Cg)
    r[k, 6:12] <- list(b$conf.int[1], b$conf.int[2], b$p.value, m$p, m$singolare, m$ristimato, m$avviso) }
  kk <- fleiss(g$Y); kb <- quantile(replicate(B, fleiss(g$Y[, sample.int(100, replace = TRUE)])), c(.025, .975), na.rm = TRUE)
  rbind(r, data.frame(rep = i, grandezza = "kappa_tutti", stima = kk, boot_lo = kb[1], boot_hi = kb[2], bin_lo = NA, bin_hi = NA,
                      p_bin = NA, p_misto = NA, singolare = NA, ristimato = NA, avviso = NA))
}
t0 <- Sys.time(); R <- NULL
for (s in names(SCEN)) { x <- do.call(rbind, mclapply(seq_len(REP), una, mu = SCEN[[s]], mc.cores = 12)); x$scenario <- s; R <- rbind(R, x) }
stopifnot(nrow(R) == 2 * REP * 9)
R$vero <- mapply(function(s, g) VERO[[s]][[g]], R$scenario, R$grandezza)
write.csv(R, file.path(out, "SIMULATO_descrittive_repliche.csv"), row.names = FALSE)
S <- do.call(rbind, lapply(split(R, list(R$grandezza, R$scenario), drop = TRUE), function(g) data.frame(
  scenario = g$scenario[1], grandezza = g$grandezza[1], valore_vero = g$vero[1], stima_media = mean(g$stima), ds_empirica = sd(g$stima),
  copertura_bootstrap = mean(g$boot_lo <= g$vero & g$vero <= g$boot_hi), copertura_binomiale = mean(g$bin_lo <= g$vero & g$vero <= g$bin_hi),
  bootstrap_esclude_0.5 = mean(g$boot_lo > 0.5 | g$boot_hi < 0.5), p_binomiale_sotto_0.05 = mean(g$p_bin < 0.05),
  p_misto_sotto_0.05 = mean(g$p_misto < 0.05, na.rm = TRUE), misto_singolare = mean(g$singolare), misto_ristimato = mean(g$ristimato),
  misto_avviso_finale = mean(g$avviso), kappa_ic_esclude_0 = if (g$grandezza[1] == "kappa_tutti") mean(g$boot_lo > 0 | g$boot_hi < 0) else NA)))
ord <- c(GRUPPI, "auc_sintetici", "auc_rif", "auc_conf", "kappa_tutti"); S <- S[order(match(S$scenario, names(SCEN)), match(S$grandezza, ord)), ]
write.csv(S, file.path(out, "SIMULATO_descrittive_taratura.csv"), row.names = FALSE)
cat("R", as.character(getRversion()), "lme4", as.character(packageVersion("lme4")), "repliche", REP, "B", B, "seed", SEED, "minuti",
    round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "\n"); options(width = 250); print(S, digits = 3, row.names = FALSE)
# un file di esempio nel formato delle risposte, per provare lo script da riga di comando
set.seed(SEED + 1); g <- gen(10, c(40, 30, 30), SCEN$effetto); ord <- sample(100)
E <- data.frame(valutatore = sprintf("V%02d", rep(1:10, 100)), profilo = sprintf("P%03d", rep(ord, each = 10)),
                tipo = rep(c(reale = "reale", rif = "senza_regole", conf = "filtro")[g$tipo], each = 10),
                risposta = ifelse(as.vector(g$Y) == 1, "sintetico", "reale"), confidenza = abs(as.vector(g$S)))
write.csv(E, file.path(out, "SIMULATO_esempio_risposte.csv"), row.names = FALSE)
