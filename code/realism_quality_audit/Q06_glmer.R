# Response-quality audit Q06: copy of I_07_glmer.R; only the set definitions (read from file) and output path differ.
# Investigation I, step 7: mixed-effects logistic models (lme4::glmer, Laplace, Wald), independent reproduction.
# Input: work/private/I_for_R.csv. Output: [audit] results/QS_glmer_models.csv
# Models (per analysis set):
#   M_group: judged_real ~ group + (1|rater) + (1|profile); reference = unfiltered (and releveled for filtered vs real)
#   M_acc:   correct ~ 1 + (1|rater) + (1|profile); Wald P of intercept = accuracy vs 50% (on the conditional logit scale)
#   M_imp4:  judged_real ~ group4 + (1|rater) + (1|profile), reference = real (impossible vs real, exploratory)
#   M_imp2:  same on the real + impossible subset only
# Singular/convergence rule as the project's realismo_glmer.R: one refit with bobyqa, maxfun 1e5, both kept.
suppressPackageStartupMessages(library(lme4))
V <- "/path/to/researcher_home/TIMA_NEJMAI_COMPUTATIONAL_VALIDATION"
d0 <- read.csv(file.path(V, "work/private/I_for_R.csv"), stringsAsFactors = FALSE)
sl <- read.csv("/path/to/researcher_home/TIMA_REALISM_QUALITY_AUDIT_WORK/private/QS_sets_long.csv", stringsAsFactors = FALSE)
sets <- lapply(split(sl$rater, sl$set), function(r) d0$rater %in% r)
fitw <- function(form, data) {
  run <- function(ctrl) { w <- character(0)
    m <- withCallingHandlers(glmer(form, data = data, family = binomial, control = ctrl),
           warning = function(e) { w <<- c(w, conditionMessage(e)); invokeRestart("muffleWarning") },
           message = function(e) invokeRestart("muffleMessage"))
    list(m = m, w = w) }
  r <- run(glmerControl()); refit <- FALSE
  if (length(r$w)) { r <- run(glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 1e5))); refit <- TRUE }
  r$refit <- refit; r }
row <- function(set, model, term, r, data) {
  co <- coef(summary(r$m)); vc <- as.data.frame(VarCorr(r$m))
  b <- co[term, 1]; se <- co[term, 2]
  data.frame(analysis_set = set, model = model, term = term, n = nrow(data), n_raters = length(unique(data$rater)),
             n_profiles = length(unique(data$profile)), estimate_logit = b, se = se, OR = exp(b),
             OR_lo = exp(b - 1.96 * se), OR_hi = exp(b + 1.96 * se), p_wald = co[term, 4],
             prob_at_estimate = if (term == "(Intercept)") plogis(b) else NA,
             sd_rater = c(vc$sdcor[vc$grp == "rater"], NA)[1], sd_profile = c(vc$sdcor[vc$grp == "profile"], NA)[1],
             singular = isSingular(r$m), warnings = paste(unique(r$w), collapse = " | "), refit_bobyqa = r$refit,
             R = as.character(getRversion()), lme4 = as.character(packageVersion("lme4")))
}
out <- list()
for (s in names(sets)) {
  d <- d0[sets[[s]], ]
  d$group <- factor(d$group, levels = c("unfiltered", "filtered", "real"))
  r <- fitw(judged_real ~ group + (1 | rater) + (1 | profile), d)
  out[[length(out) + 1]] <- row(s, "M_group_ref_unfiltered", "groupfiltered", r, d)
  out[[length(out) + 1]] <- row(s, "M_group_ref_unfiltered", "groupreal", r, d)
  d2 <- d; d2$group <- relevel(d2$group, "real")
  r <- fitw(judged_real ~ group + (1 | rater) + (1 | profile), d2)
  out[[length(out) + 1]] <- row(s, "M_group_ref_real", "groupfiltered", r, d2)
  r <- fitw(correct ~ 1 + (1 | rater) + (1 | profile), d)
  out[[length(out) + 1]] <- row(s, "M_acc_vs_50", "(Intercept)", r, d)
  d$group4 <- factor(d$group4, levels = c("real", "filtered", "unfiltered_possible", "impossible"))
  r <- fitw(judged_real ~ group4 + (1 | rater) + (1 | profile), d)
  out[[length(out) + 1]] <- row(s, "M_imp4_ref_real", "group4impossible", r, d)
  out[[length(out) + 1]] <- row(s, "M_imp4_ref_real", "group4unfiltered_possible", r, d)
  d3 <- d[d$group4 %in% c("real", "impossible"), ]; d3$imp <- as.numeric(d3$group4 == "impossible")
  r <- fitw(judged_real ~ imp + (1 | rater) + (1 | profile), d3)
  out[[length(out) + 1]] <- row(s, "M_imp2_real_plus_impossible_only", "imp", r, d3)
  # impossible vs real with fixed effect for rater instead of random (robustness), and without profile RE (naive)
  r <- fitw(judged_real ~ imp + (1 | rater), d3)
  out[[length(out) + 1]] <- row(s, "M_imp2_NO_profile_RE(naive)", "imp", r, d3)
}
o <- do.call(rbind, out)
write.csv(o, "/path/to/researcher_home/TIMA_REALISM_QUALITY_AUDIT_WORK/results/QS_glmer_models.csv", row.names = FALSE)
options(width = 250)
print(o[, c("analysis_set", "model", "term", "n", "OR", "OR_lo", "OR_hi", "p_wald", "prob_at_estimate", "sd_rater", "sd_profile", "singular", "refit_bobyqa")], digits = 3)
