# Statistical error catalogue

A working list of inferential mistakes I use when reading quantitative claims,
including statistical arguments produced under time pressure or without a
stated design. Each item is a pattern, not an accusation about a particular
paper. Examples are **illustrative** and, where numerical, **simulated or
arithmetic**; they are not empirical findings.

The intended use is review, not a scoring rubric. A claim can fail for more
than one reason. Correcting the slogan does not automatically validate the
study design.

---

## 1. Treating a p-value as P(null is true)

**Incorrect claim.** The p-value is the probability that the null hypothesis is
true given the data.

**Why it fails.** A p-value is computed *under* a specified null sampling
model. It is P(statistic at least as extreme as observed | H0 and the rest of
the model), not P(H0 | data). Moving from the former to the latter requires a
prior and a full probability model for the alternative.

**Corrected statement.** Report the p-value as a tail probability under the
null model that was actually used, and keep posterior statements for analyses
that specify priors.

**Example.** A two-sided test of a mean with p = 0.04 does not mean “there is a
4% chance that the mean is zero.”

---

## 2. Reading nonsignificance as “no effect”

**Incorrect claim.** p > 0.05, therefore the effect is zero (or the
intervention does nothing).

**Why it fails.** Failure to reject H0 is compatible with a small sample, a
noisy measure, a misspecified test, and a real but modest effect. Absence of
evidence is not evidence of absence.

**Corrected statement.** Interpret a large p-value as “the data are not
surprising under this null,” then look at the estimate, its interval, and
whether the study could have detected an effect worth caring about.

**Example.** `demonstrate_pvalue_misuse` in `statval.testing` draws a small
sample from a mean shift of 0.55. The p-value is often above 0.05 even though
the DGP is not a zero effect. See also item 21.

---

## 3. Equating correlation with causation

**Incorrect claim.** X and Y are correlated, so X causes Y.

**Why it fails.** Association is symmetric in a way that causation is not, and
it is produced by confounding, reverse causation, selection, and coincidence as
well as by a causal path.

**Corrected statement.** A causal reading requires a design or a set of
explicit identifying assumptions (exogeneity, no omitted common causes of a
particular form, a valid instrument, a discontinuity, and so on). Correlation
is not that design.

**Example.** Ice-cream sales and drowning incidents can move together through
temperature. The association does not identify a causal effect of ice cream.

---

## 4. Treating a high R² as causal validity

**Incorrect claim.** The model explains 90% of the variance, so the
coefficients are causal (or the specification is “the right model”).

**Why it fails.** R² is a description of in-sample linear fit. A misspecified
or confounded regression can fit well. Adding variables, including
post-treatment variables, can raise R² while ruining the estimand.

**Corrected statement.** Use R² as a fit diagnostic, not as a warrant for
causality or out-of-sample performance.

**Example.** In the omitted-variable DGP in `statval.regression_pathologies`,
the short regression of Y on X can have a substantial R² while the coefficient
on X is biased for the structural slope.

---

## 5. Ignoring overfitting

**Incorrect claim.** The model that fits the estimation sample best is the
model that will predict (or explain) new data best.

**Why it fails.** Flexible models absorb idiosyncrasies of the sample. In-sample
error is then an optimistic estimate of prediction error.

**Corrected statement.** Separate discovery from confirmation: hold-out data,
cross-validation, or a pre-registered test sample, with the splitting unit
matching the dependence in the data.

**Example.** A 15th-degree polynomial can interpolate a short noisy series and
then fail on the next points. The in-sample R² is not the relevant score.

---

## 6. Target leakage

**Incorrect claim.** A predictor that is a function of the outcome (or of
information that would not be available at decision time) is a legitimate
feature.

**Why it fails.** Leakage makes the learning problem easier than the real
task. Test metrics then describe a corrupted problem.

**Corrected statement.** Features must be functions of information that would
be known when the prediction is made. Time order, aggregation, and derived
targets need an explicit rule.

**Example.** Using “final diagnosis codes entered after the lab result” to
“predict” that lab result is not a forecast.

---

## 7. Incorrect denominator

**Incorrect claim.** Precision is TP / (TP + FN), or a rate is computed on the
wrong at-risk set.

**Why it fails.** Every ratio is defined by a denominator. Swapping
denominators changes the scientific question (among predicted positives versus
among actual positives, among people versus among episodes, and so on).

**Corrected statement.** Name the event, the at-risk set, and the time window
before reporting the number. In code, keep TP, FP, FN, TN visible.

**Example.** `metrics_from_counts` in `statval.classification_metrics` uses
TP/(TP+FP) for precision and TP/(TP+FN) for recall. If the predicted-positive
count is zero, precision is undefined (NaN), not a quiet 0.

---

## 8. Inappropriate aggregation

**Incorrect claim.** The average of subgroup rates equals the overall rate, so
either number may be quoted interchangeably.

**Why it fails.** Weighted averages depend on the weights. Mixing periods,
sites, or group sizes without the weights produces a different quantity, and
sometimes a different sign (item 12).

**Corrected statement.** State the unit of analysis and the weighting. If the
decision is about individuals, do not report only cluster-level means.

**Example.** A hospital can have a higher death rate than another in every age
band and still look better overall if it treats a younger mix. That is a
weighting fact, not a paradox in the arithmetic.

---

## 9. Wrong confidence-interval interpretation

**Incorrect claim.** A 95% confidence interval has a 95% probability of
containing the true parameter, as a statement about this realised interval
conditional on the data, without extra Bayesian assumptions.

**Why it fails.** In the frequentist construction, the randomness is in the
interval procedure. Coverage is a property of the *method* in repeated
sampling. After the interval is observed, the parameter is a fixed unknown; the
realised interval either covers or it does not.

**Corrected statement.** “This interval was produced by a procedure that covers
the target in 95% of repeated samples under these assumptions.” A posterior
interval requires a posterior.

**Example.** `simulate_mean_coverage` estimates that property by Monte Carlo
under a Normal DGP. The simulation does not turn one realised interval into a
posterior probability.

---

## 10. Neglect of multiple testing

**Incorrect claim.** Each of twenty tests was run at 5%, so the family of
claims is controlled at 5%.

**Why it fails.** The probability of at least one false rejection grows with
the number of tests if each is controlled only marginally.

**Corrected statement.** Declare the family of hypotheses, then use a method
that matches the error rate you care about (family-wise, FDR, or a single
pre-specified primary test).

**Example.** Twenty independent true-null tests at 5% yield about 0.64
probability of at least one false rejection: 1 − (0.95)^20.

---

## 11. Data snooping

**Incorrect claim.** After inspecting many specifications, the specification
with the smallest p-value is the confirmatory result.

**Why it fails.** Search over models, subgroups, and transformations is itself
a random experiment. The sampling distribution of the *selected* statistic is
not the sampling distribution used in the textbook p-value.

**Corrected statement.** Separate exploration from confirmation, or use a
procedure that accounts for the search (hold-out, multiplicity correction,
selective inference under a specified rule).

**Example.** Trying every subset of covariates and reporting only the “stars”
is a different procedure from a single pre-specified regression.

---

## 12. Misreading Simpson’s paradox

**Incorrect claim.** Because the association reverses after stratification,
one of the two associations must be a calculation error.

**Why it fails.** Both associations can be arithmetically correct. They answer
different questions (marginal versus conditional). Which one matches the
decision depends on the causal structure and the target population.

**Corrected statement.** Name the conditioning set. If treatment assignment
depends on the stratifying variable, the aggregate comparison is a mixture,
not an automatic estimate of a common effect.

**Example.** Two hospitals: A treats 90 easy cases (1 death) and 10 hard cases
(4 deaths); B treats 10 easy (0 deaths) and 90 hard (30 deaths). A is worse in
each stratum (1/90 > 0/10 and 4/10 > 30/90) but better overall (5/100 < 30/100)
because of case mix.

---

## 13. Base-rate neglect

**Incorrect claim.** A test that is 99% sensitive and 95% specific yields a
99% (or 95%) chance of disease after a positive result.

**Why it fails.** Posterior probability depends on prevalence. When the event
is rare, false positives can dominate true positives.

**Corrected statement.** Apply Bayes’ rule with an explicit prior (or
empirical prevalence). P(D | +) = P(+ | D) P(D) / P(+).

**Example.** With P(D) = 0.01, P(+ | D) = 0.99, P(+ | not D) = 0.05, the
posterior is 0.0099 / 0.0594 ≈ 0.167. The closed form and a population
simulation are in `statval.probability`.

---

## 14. p-hacking

**Incorrect claim.** The analysis that crossed p = 0.05 after optional
transforms, outlier rules, and covariate lists is the same test that the
reported p-value assumes.

**Why it fails.** The reported tail probability assumes a single pre-specified
test. Searching until p < 0.05 inflates Type I error.

**Corrected statement.** Pre-specify the primary analysis, or report the search
path and treat the result as exploratory.

**Example.** Recoding a continuous outcome into “responders,” dropping a
subgroup, and adding covariates until the star appears is a different
experiment from the one described by a single t-test.

---

## 15. Optional stopping without adjustment

**Incorrect claim.** Collecting data until p < 0.05, then stopping, still
yields a 5% Type I error.

**Why it fails.** Repeated looks at a stream of data are multiple tests on
dependent statistics. Unadjusted stopping rules inflate Type I error.

**Corrected statement.** Use a sequential design with an error-spending rule,
or analyse at a pre-declared sample size.

**Example.** Peeking every ten observations and stopping at the first
significant look is not equivalent to a single test at the final n.

---

## 16. Collider bias

**Incorrect claim.** Conditioning on a common effect of X and Y (or of
treatment and outcome) “controls for” that variable and therefore clarifies
the X–Y relationship.

**Why it fails.** Conditioning on a collider opens a non-causal path.
The induced association can have the wrong sign relative to the causal
effect of interest.

**Corrected statement.** Draw the dependence structure. Do not condition on
variables that are effects of both the treatment and the outcome, or of
other variables whose association you are trying to block.

**Example.** Restricting a sample to admitted patients (admission depends on
symptoms and on a test) can induce an association between the test and
severity even if none exists in the population.

---

## 17. Ecological fallacy

**Incorrect claim.** A regression of group means identifies the same slope as
the individual-level relationship.

**Why it fails.** Aggregation can mix within-group and between-group
structure. The group-level slope need not equal the individual slope.

**Corrected statement.** Keep the unit of analysis aligned with the
scientific claim. If the claim is about people, analyse people (or use a
model that states how group data identify a person-level parameter).

**Example.** States with higher average education can have higher average
income even if, within some states, the individual education–income slope
differs. The state-level scatter is not the individual scatter.

---

## 18. Regression to the mean

**Incorrect claim.** Units selected for being extreme at time 1 improved at
time 2 *because* of the intervention.

**Why it fails.** Extreme measurements include noise. The next measurement
tends to be closer to the mean even with no treatment.

**Corrected statement.** Use a control group, a randomised design, or an
explicit measurement-error model. Baseline selection on a noisy score is not
a causal design by itself.

**Example.** The worst 5% of a noisy test will, on average, score better next
time if the test is given again with no teaching.

---

## 19. Uncontrolled multiple comparisons (family of endpoints)

**Incorrect claim.** Several secondary endpoints were “significant,” which
confirms the primary story.

**Why it fails.** Secondary endpoints multiply opportunities for noise to look
like a pattern, especially after the primary test is already known.

**Corrected statement.** Distinguish primary from secondary, correct or
pre-specify the secondary family, and treat leftover stars as hypotheses.

**Example.** Ten correlated lab outcomes in a trial, each tested at 5%, do
not constitute ten independent confirmations.

---

## 20. HARKing (hypothesising after results are known)

**Incorrect claim.** The hypothesis written in the introduction was the
hypothesis that generated the analysis.

**Why it fails.** Presenting a post-hoc pattern as if it were predicted
converts exploration into false confirmation and wrecks Type I error and
replicability.

**Corrected statement.** Label post-hoc findings as post-hoc. Confirmatory
claims require a hypothesis that did not already see the same data.

**Example.** Scanning subgroups, writing a story about the one that “worked,”
and reporting that story as the original question is HARKing.

---

## 21. Underpowered studies treated as decisive

**Incorrect claim.** A small study that did not reject H0 has established a
null; a small study that did reject H0 has established a precise effect.

**Why it fails.** Low power means a high Type II error and, among studies that
do reject, a tendency toward exaggerated estimates (winner’s curse).

**Corrected statement.** Report power for a *pre-specified* effect of
interest, or equivalently the detectable effect at the actual n. Do not treat
the point estimate from an underpowered rejection as the effect size.

**Example.** `simulate_power` in this repository is a Monte Carlo power
curve. Power rises with n and with the mean shift; a single small-sample
p-value does not replace that calculation.

---

## 22. Confusing prediction with explanation

**Incorrect claim.** A model that predicts Y well has identified the causal
mechanism for Y.

**Why it fails.** Predictors can be proxies, downstream effects, or
colliders. Predictive success is about the conditional distribution of Y
given the chosen X in a population like the training population.

**Corrected statement.** Keep two questions separate: (i) what is
E[Y | X] or a scoring rule for new units from the same distribution, and
(ii) what happens to Y if we intervene on a coordinate of X.

**Example.** Last month’s bill can predict this month’s bill. That does not
identify the causal effect of changing a tariff rule.

---

## 23. Treating survey weights incorrectly

**Incorrect claim.** Weighted and unweighted estimates are interchangeable, or
weights may be ignored in the standard errors if they were used in the point
estimate (or vice versa).

**Why it fails.** Design weights, nonresponse weights, and post-stratification
change both the estimand and the variance. Using weights in the mean but not
in the variance, or dropping weights because they “did not matter much,”
answers a different question than the survey was built to answer.

**Corrected statement.** State the target population, use the weights the
design implies for that estimand, and use a variance estimator that respects
the design (strata, clusters, finite-population corrections as applicable).

**Example.** An unweighted mean of a stratified oversample of a rare group
describes the sample, not the population the survey was designed to represent.

---

## 24. Confusing statistical and practical significance

**Incorrect claim.** Statistical significance means the effect is large enough
to matter; lack of it means it is not.

**Why it fails.** With a large n, tiny effects reject sharp zeros. With a
small n, large effects may not. Importance is a subject-matter threshold, not
a p-value.

**Corrected statement.** Report the estimate and interval in original units,
and compare them to a smallest effect of interest chosen *before* seeing the
p-value.

**Example.** The large-n arm of `demonstrate_pvalue_misuse` can reject a mean
of zero at a shift of 0.06 sd. Whether 0.06 sd matters is not a property of
the t-test.

---

## 25. Assuming independent observations when they are not

**Incorrect claim.** Textbook standard errors apply because the software used
the default iid formula.

**Why it fails.** Clustering, serial correlation, and spatial dependence
change the variance of the estimator. The coefficient can still be consistent
under some of those DGPs; the default SE need not be.

**Corrected statement.** Match the variance estimator to the sampling
dependence (cluster, HAC, mixed model), or justify independence.

**Example.** Students in the same classroom are not independent draws. Treating
them as iid typically understates uncertainty for school-level questions.

---

## 26. Handling missing data as if it were missing completely at random

**Incorrect claim.** Dropping incomplete rows is harmless, or mean imputation
preserves associations.

**Why it fails.** Complete-case analysis is consistent for the complete-case
population, which need not be the target population. Mean imputation shrinks
variances and can distort covariances.

**Corrected statement.** State a missingness assumption (MCAR, MAR given
observed covariates, MNAR) and use a method that matches it, with sensitivity
analysis when the assumption is not innocuous.

**Example.** If high-income respondents skip an income item, the complete-case
mean income is not the population mean.

---

## 27. Using in-sample fit as predicted performance

**Incorrect claim.** Training-set accuracy (or R², or log-likelihood) is the
performance of the model on new data.

**Why it fails.** The same observations were used to fit and to score. That
double use is optimistic, especially after model search.

**Corrected statement.** Evaluate on data that did not determine the fit,
with a split that respects dependence (time, clusters).

**Example.** Item 5 is the modelling version; this item is the reporting
version of the same error.

---

## 28. Dichotomising a continuous variable and treating the split as a discovery

**Incorrect claim.** A median split (or an optimised cut) reveals a natural
binary effect and can be tested as if the cut were preordained.

**Why it fails.** Median splits discard information and, if the cut is chosen
to maximise a contrast, the subsequent test is biased.

**Corrected statement.** Analyse the continuous measure, or declare the cut
from a clinical or design reason that does not use the outcome.

**Example.** Searching over cut-points of blood pressure to maximise a
t-statistic is a form of item 11, not a confirmatory binary trial.

---

## 29. Interpreting odds ratios as risk ratios

**Incorrect claim.** An odds ratio of 2 means the risk is doubled.

**Why it fails.** Odds(p) = p / (1 − p). The odds ratio tracks the risk ratio
only when the baseline risk is small. At high baseline risk the two diverge.

**Corrected statement.** Report risks or risk differences when they are
identified; if reporting an odds ratio, say “odds,” not “risk.”

**Example.** Baseline risk 0.40 versus 0.70: the risk ratio is 1.75, the odds
ratio is (0.7/0.3) / (0.4/0.6) = 3.5.

---

## 30. Assuming OLS is unbiased under endogeneity

**Incorrect claim.** OLS coefficients are “the effects of the regressors”
because OLS is BLUE.

**Why it fails.** Gauss–Markov unbiasedness requires exogeneity (and other
conditions). Correlation between a regressor and the disturbance—omitted
variables, reverse causality, measurement error in X—makes OLS inconsistent
for the structural slope.

**Corrected statement.** OLS estimates a projection. A causal slope needs an
identifying assumption. The Gauss–Markov theorem does not supply it.

**Example.** The short regression in the omitted-variable simulation is OLS
and is biased for the structural coefficient on X.

---

## 31. Garden of forking paths without a pre-analysis plan

**Incorrect claim.** Because no *explicit* hunt for p < 0.05 occurred, the
reported p-value is unaffected by the many analyses that could have been run.

**Why it fails.** Data-dependent choices of transformations, inclusion rules,
and “reasonable” specifications change the sampling distribution even when
each step felt principled at the time.

**Corrected statement.** Pre-specify the analysis, or report a multiverse /
specification curve that shows how the conclusion depends on the forks.

**Example.** Deciding to log the outcome after seeing a skewed residual plot,
then reporting a single p-value as if that decision were fixed, is a quieter
cousin of p-hacking.

---

## 32. Post-treatment conditioning

**Incorrect claim.** Controlling for a mediator (or for an outcome-affected
covariate) “holds other things equal” and therefore isolates the total causal
effect of treatment.

**Why it fails.** The total effect operates partly through mediators.
Conditioning on them blocks those paths and can open collider paths.

**Corrected statement.** Decide whether the estimand is a total effect, a
direct effect, or something else, then choose covariates that are
pre-treatment (or use a mediation method with its own assumptions).

**Example.** Estimating the effect of a job programme on wages while
conditioning on post-programme employment mixes selection into employment
with the programme effect.

---

## 33. Treating bootstrap resampling as a free repair for dependence

**Incorrect claim.** Any statistic can be given valid standard errors by
drawing iid bootstrap samples from the rows.

**Why it fails.** The iid bootstrap mimics iid sampling. Time series,
clusters, and complex surveys need a resampling scheme that mimics *that*
dependence (block bootstrap, cluster bootstrap, and so on).

**Corrected statement.** The bootstrap is only as honest as the world it
resamples. `pairs_bootstrap_slope` in this repository is for iid pairs, which
is stated in the docstring.

**Example.** Bootstrapping adjacent days as independent observations
understates uncertainty for a serially correlated series.

---

## 34. Lindley-type over-certainty from large samples

**Incorrect claim.** With n in the tens of thousands, a tiny deviation from a
sharp null is a scientifically decisive result because p is microscopic.

**Why it fails.** A point null is almost never exactly true. Large n will
reject it. The scientific question is usually about magnitude.

**Corrected statement.** Shift attention to estimates, intervals, and
pre-specified equivalence or inferiority margins.

**Example.** Item 24 is the small-effect version of the same point; here the
emphasis is that “n is large” does not convert a sharp-null rejection into a
large effect.

---

## 35. Calibration neglected in probabilistic classifiers

**Incorrect claim.** Because accuracy (or AUC) is high, a predicted
probability of 0.80 can be treated as an 80% event chance.

**Why it fails.** Discrimination and calibration are different properties. A
model can rank well and still be systematically over- or under-confident.

**Corrected statement.** Inspect reliability diagrams or proper scoring rules
on held-out data. Threshold metrics at 0.5 do not establish calibration.

**Example.** `reliability_table` and the calibration figure in
`scripts/run_all.py` are Monte Carlo illustrations, not a deployed-model
audit.

---

## 36. Equating robust standard errors with a repaired specification

**Incorrect claim.** Switching to HC1 or HC3 makes the OLS model “correct”
under heteroskedasticity.

**Why it fails.** Heteroskedasticity-robust SEs change the variance estimator
for the same point estimator. They do not remove omitted variables, wrong
functional form, or dependence.

**Corrected statement.** Use robust SEs when the threat is heteroskedasticity
of the disturbance around a projection you actually want. Check whether the
projection is the estimand you want.

**Example.** `compare_ols_standard_errors` is a coverage simulation under a
heteroskedastic DGP. It does not claim that HC3 restores a causal reading.

---

## 37. Winner’s-curse reporting of the largest effect

**Incorrect claim.** Among many estimated effects, the largest one is an
unbiased summary of that effect.

**Why it fails.** Selection on the estimate (or on its t-ratio) biases the
reported magnitude away from zero.

**Corrected statement.** Pre-specify the primary effect, or use
selection-adjusted inference. Replication on new data is the practical check.

**Example.** Reporting only the market or subgroup with the most dramatic
lift, after looking at all of them, is not an unbiased estimator of that
lift.

---

## 38. Confusing Type I control with false discovery rate

**Incorrect claim.** Bonferroni (or any FWER procedure) and Benjamini–Hochberg
answer the same error question, so either may be described as “correcting for
multiple tests” without saying which error rate.

**Why it fails.** Family-wise error rate is the probability of *any* false
rejection. FDR is an expected proportion of false rejections among
rejections. They are different guarantees.

**Corrected statement.** Name the error rate. Choose FWER for a small family of
confirmatory tests; FDR is often used for large exploratory screens.

**Example.** In a genome-wide screen, controlling FWER at 5% and controlling
FDR at 5% are not interchangeable policies.

---

## 39. Using a single metric (RMSE or accuracy) without a baseline

**Incorrect claim.** The model is good because RMSE is 3.2 (or accuracy is
94%).

**Why it fails.** Every metric needs a comparator: a naive forecast, a
majority class, or a simpler model. Absolute numbers without a baseline do
not say whether the procedure is doing any work.

**Corrected statement.** Report the metric against a stated baseline on the
same sample split.

**Example.** Accuracy of 95% on a 5% event is worse than it looks; the
majority classifier already scores 95% with recall 0. That demonstration is
in `accuracy_misleading_demo`.

---

## 40. Treating software defaults as statistical assumptions

**Incorrect claim.** The printed standard errors, p-values, and R² are valid
because the command ran.

**Why it fails.** Defaults encode assumptions (iid errors, linear index,
treatment of missing data, reference levels, whether the intercept is
included). A successful return value is not a specification test.

**Corrected statement.** Read the variance estimator, the sample actually
used, and the column of the design matrix being tested. Then validate with
diagnostics or simulation when the DGP is known.

**Example.** This laboratory exists to make that last step routine: if the
DGP is known, Monte Carlo coverage and bias are checkable. If it is not
known, those checks are not a substitute for design.
