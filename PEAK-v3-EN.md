# PEAK — Risk-Aware Learning Rate Calibration for LoRA

**G. Biesse · 25 December 2026**

## Abstract

When a final training run can be afforded only once, an unusually high score on a preliminary sweep can be misleading. PEAK borrows from telescope autofocus to bracket a peak, fit a response in log learning rate and check a recorded prediction before committing more compute.

At 404,125 training cycles, two LoRA adapters improved simulated first-token acceptance by 0.903 and 0.878 percentage points (pp). Both predictions were within 0.01 pp of their outcomes. In a retrospective cubic simulation, the selected rates had 95th-percentile regret of 0.005 and 0.002 pp, versus 0.012 and 0.004 pp for the grid winners. A five-probe fit reduced tail regret relative to choosing the best of eleven probes under the assumed noise. Doubling the noise reversed that comparison.

On a 23% larger corpus, both forecasts were high. Rank 8 missed by 0.078 pp and rank 32 by 0.035 pp. Only the latter met the 0.045 pp tolerance. We report one model, a reused development set and mostly one seed. At one million cycles, both three-probe forecasts passed, as did a retrospective center-probe baseline.

## The cost of one more point
In my astrophotography practice, I took three exposures per focuser position. A sweep took seconds. If the two arms of the V were poorly defined, I could add exposures or repeat the entire sequence until the focus was precise. That habit shaped my first approach to tuning a learning rate.

A supernova explodes once. The sharpest frame from an earlier night may owe as much to steady air as to the focuser. What matters is where to focus tonight. Training presents a similar decision, except that two checks here took about 23 minutes together and a full sweep can take hours.
[Figure — forecast](reproduction/figures/forecast.pdf)

*Initial calibration at 404,125 cycles. Filled dots show the eight and eleven observations available for fitting. Open circles are the two later controls. Both controls and one late rank-8 observation were excluded from fitting. The vertical scale starts above zero.*

## Experiment and estimand
### Which model changes?
Low-rank adaptation (LoRA) [1] represents a weight update as a product of two thin matrices. The study uses the local Qwen4-35B-A3B-oQ3h-mtp checkpoint with PLOUF's Mixture of Heterogeneous Predictors (MoHP) [2]. At the first speculative position after the anchor, mode 30 combines scores from DFlash2 and the target's native multi-token prediction (MTP) layer. The base comparator is the same mixture with the original MTP weights.

The campaign's T configuration adapts attention projections, input and mixing transformations, routing and shared feed-forward projections, and the final mixer. It freezes the routed experts, DFlash2, shared embeddings, vocabulary head and target verifier. For an adapted projection $W$ the implementation forms $W'=W+AB$, where the inner dimension of $AB$ is $r\in\{8,32\}$. One factor starts at zero. The initial effective update is zero. The adapter rank does not describe the number of experts trained.

### Data and optimization
The original calibration pool combines four collections of recorded states. It contains 4,605 requests from 2,367 families and 404,125 eligible decoding cycles. The training harness checks family identifiers against a reserved set. The evaluation set consists of 124 distinct conversation families with 10,461 cycles. No evaluation family contributed a gradient. Repeated evaluation informed rate selection, so this set serves as a development set throughout.

The training code uses MLX AdamW with zero weight decay. Each update aggregates two requests, normalizes the gradient by their cycle count and clips its global norm at one. The rate warms up over approximately 5% of the updates and then follows a cosine decay. All rates in this paper are schedule peaks. Each 404,125-cycle control takes one shuffled pass with seed 5403, or 2,302 complete updates. The final unpaired request is omitted. Corpus size refers to eligible cycles. The code labels its halfway and final checkpoints e1 and e2.

### Training loss and replay endpoint
Let $p_i$ denote the recorded target distribution and $q_i(\theta)$ the mixed first-token proposal on cycle $i$. The 16-entry proposal list can admit up to two MTP-only candidates. Candidate identities are held fixed during each gradient calculation. The loss is the mean missing overlap
$$
 \mathcal L(\theta)=1-\frac{1}{N}\sum_{i=1}^{N}\sum_v\min\{p_i(v),q_i(v;\theta)\}.
$$
Evaluation uses the recorded number of first-position attempts rather than the single-draw loss. The replay samples 24 candidate orders without replacement per cycle using common Gumbel draws. After rejection, it updates the target residual and removes the rejected candidate from the proposal. Let $\widehat A_i$ denote the estimated probability of accepting a first proposal within the allowed attempts. The reported gain is
$$
 G(\theta)=\frac{100}{10,461}\sum_i\left[\widehat A_i(\theta)-\widehat A_i(0)\right]\quad\text{pp}.
$$
The baseline replay acceptance was 81.67%, versus 81.89% observed on the logged trajectories. The 0.22 pp gap is a reminder that replay approximates execution. It cannot update the future contexts that a different accepted token would induce.

## From optical focus to learning-rate selection
### What carries over from the telescope
For an idealized symmetric focus curve, equal defocus on either side of the focal plane produces a comparable blur. In practice the two arms need not match. The N.I.N.A. autofocus routine [3] collects observations on both sides, can average the intersection of two trends with a parabolic minimum, and checks a final exposure against the initial one. Its procedure provides a concrete precedent for the geometry used here.

We seek a rate with low downside in first-token acceptance. It treats the intersection of the two arms as a check on a smooth peak. The validation run asks a different question from the optical benchmark. Does the gain at the chosen rate agree with the value written down before training? A wide plateau could pass that check at many rates. The measurement tests the predicted gain at one rate and cannot locate the maximum.

**The four decisions.** Probe a range of rates, extend the side that remains poorly defined, assess the estimated peak against other fits and a fresh observation, then keep the rate only if its measured gain agrees with the forecast.

### Which curve should we fit?
Bjorck et al. [5] fit a quadratic in log learning rate separately for each token horizon and study how the minimizing rate changes with training duration. We follow that starting point. We also fit each arm with a straight line and compare the intersection with the quadratic peak. Both estimates use the same observations. Their agreement is a diagnostic of model sensitivity, with no independent evidential weight.

Z. Yang et al. [6] already fit cubics in log learning rate and quantify uncertainty using a pairs bootstrap. They identify potential bias near the boundary of the sweep. PEAK addresses that concern experimentally by probing farther along an unresolved arm before accepting a peak. A clear intersection makes the V easier to locate. Whether extension reduces error at a fixed budget requires an explicit comparison. Our noise perturbations also differ from resampling observed pairs.

### What should transfer?
Chen, Villar and Hayou [4] distinguish LoRA configurations in which the optimal rate remains roughly constant across ranks from others in which it falls inversely with rank. We therefore calibrate ranks separately. Rank controls the dimension of the update. Numerical precision enters later, when the trained update is merged and rounded.

G. Yang et al. [7] transfer tuned hyperparameters across model sizes under a specific parameterization. Wistuba and Grabocka [8] learn a shared response model that adapts to a new task from a few observations. Our question concerns a much smaller object. Can we reuse just two coefficients of a single previous curve for the same adapter rank when the training corpus changes?

### What counts as confirmation?
Confirmation at a chosen setting is standard experimental practice [9]. A single new run per rank checks a prediction conditional on that run. It cannot characterize variability at the selected rate. The NIST handbook recommends at least three confirmation runs to estimate that variability. We distinguish the two recorded checks from the proposed repeated experiment throughout.

## Initial calibration with PEAK
### Finding both sides of the peak

For the initial sweep we set $x=\ln\eta$, where $\eta$ is the peak learning rate. Equal distances in $x$ correspond to equal multiplicative changes in rate. We aim to measure a clear rise and fall, extending the uncertain side until two trend lines intersect within the sampled range with distinctly opposing slopes. The original campaign used visual judgment to decide when to extend.

At 14:57 the early pooled fits suggested rates of 240 and 100 millionths for ranks 8 and 32. Those estimates mixed corpus sizes. We subsequently restricted the main fit to 404,125 cycles. The low-rate side for rank 32 remained too flat to locate a peak reliably. Extending the sweep to 17, 11 and 5 millionths yielded gains of 0.815, 0.779 and 0.714 pp. The slowest run supplied a clear descending arm. These choices were adaptive. Only the two final rate checks used a frozen prediction.

### Three curves and one decision
We compared a concave quadratic, two straight lines meeting at a maximum (an inverted V), and a cubic. With $z=x-\bar x$, the final predictor was
$$
 f(x)=\beta_0+\beta_1z+\beta_2z^2+\beta_3z^3,\qquad
 \widehat\eta=\exp\left(\arg\max_{x\in[x_{\min},x_{\max}]}f(x)\right).
$$
The cubic allows unequal curvature on the two sides. Restriction to the observed interval avoids interpreting a polynomial tail as a second optimum. We rounded the selected rate to two significant digits and evaluated the frozen curve at that rate.
[Figure — models](reproduction/figures/models.pdf)

*Comparison at 404,125 cycles. Horizontal axes give rates in millionths on a log scale. Vertical axes give acceptance gain in pp. The thin segment joins the quadratic and broken-line peaks. Its open midpoint provides a diagnostic independent of the cubic's functional form.*

### A methodological correction
I initially blamed noise for the mismatch between the parabola and the two trends before recognizing that the two slopes might differ. That led me to consider Deming regression prematurely [10]. We retain the orthogonal cubic to reproduce the forecasts and compare it with a vertical cubic in Table 3, with no demonstrated reduction in uncertainty.

**Choice of peak.** The quadratic and broken-line fits peaked at 121 and 238 millionths for rank 8, and at 48 and 99 for rank 32. Their log-scale midpoints gave 170 and 69 millionths. The cubic placed both peaks below these midpoints. We recorded the rounded cubic rates before checking their gains. The risk analysis in Section 6 was added later.
## Prospective checks
### A time-stamped forecast
At 17:20:36 on 25 December the local campaign recorded both rates and expected gains. The acceptance criterion was an absolute prediction error no greater than 0.045 pp. The run logs record the final pre-export evaluations at 17:32:08 and 17:43:53. The forecast file was subsequently populated with the outcomes. This was an internal prospective check without external preregistration.
**Table 1.** Frozen predictions and replay evaluations. Rates are schedule peaks. Errors use the stored predictions before rounding to three decimals. All gains and errors are in pp.

| Rank | Rate | Predicted | Observed | Signed error | 95% interval for gain |
| --- | --- | --- | --- | --- | --- |
| 8 | 0.000150 | 0.89753 | 0.903 | $+0.00547$ | $[0.701,1.108]$ |
| 32 | 0.000062 | 0.87058 | 0.878 | $+0.00742$ | $[0.676,1.082]$ |

Both checks passed. The gain intervals resample conversation families with replacement 5,000 times, preserving all cycles of each family and recomputing the cycle-weighted mean. They are conditional on the trained weights and the selected rates. The fitting errors are much smaller than the uncertainty in either gain over the original mixture.

### Why not keep the best run?
The best sweep scores were 0.899 pp at 170 millionths and 0.879 pp at 55 millionths. Using those scores to predict the checks gives smaller absolute errors (0.004 and 0.001 pp) than the cubic. A check on a flat response tests whether the gain is plausible. It does not award the choice to the most accurate interpolator.

We simulated 20,000 noisy sweeps around vertical cubics at the observed rates. At a single-run scale of 0.0202 pp [0.011, 0.075], the best observation overstated its underlying gain in 77% and 91% of sweeps, by 0.013 and 0.020 pp on average across all sweeps. Peak estimates from cubic refits on the first 4,000 simulations averaged 0.002 and 0.001 pp above the generating curve at their selected rates. This illustrates selection bias under assumed curves. It cannot identify which observed run benefited from noise.

### What changes after export?
[Figure — controls](reproduction/figures/controls.pdf)

*Replay gains in pp with family bootstrap intervals. The filled points use the adapted weights before export. The open points use updates merged and rounded to the source formats.*

Among pre-control runs, the highest exported gains were 0.790 pp at 170 millionths and 0.777 pp at 110 millionths. The selected rates yielded 0.755 and 0.792 pp. Rank 8 therefore lost 0.035 pp against the strongest observed export. Rank 32 gained 0.015 pp.

Vertical cubics refitted to the pre-control exports place the peaks at 129 [105, 172] and 75 [64, 85] millionths across 1,500 perturbations. At the selected rates the curves give 0.775 and 0.774 pp, versus 0.771 and 0.766 at the strongest observed exports. Smoothing changes the rank-8 ordering. Only repetitions can resolve it. Across the grids the mean export losses were 0.102 and 0.111 pp, with standard deviations of 0.050 and 0.042 pp.
## How stable is the selected rate?
### Prediction between measured rates
We removed one interior rate at a time, refitted each curve, and predicted the omitted gain. Keeping both endpoints tests interpolation only. The broken-line comparator in this test scans 150 candidate breakpoints by vertical least squares. The midpoint diagnostic instead uses an orthogonal fit. We retain both procedures to reproduce the campaign analysis.
**Table 2.** Root mean squared prediction error in pp. The 16:38 snapshot precedes the two lowest rank-32 rates. The final rows use exactly the observations available before each check.

| Sweep | Held-out points | Quadratic | Cubic | Broken line |
| --- | --- | --- | --- | --- |
| Rank 32, 16:38 | 7 | 0.0199 | 0.0192 | 0.0386 |
| Rank 8, final | 6 | 0.0287 | 0.0249 | 0.0239 |
| Rank 32, final | 9 | 0.0177 | 0.0167 | 0.0416 |

The broken line gave the smallest error for rank 8 and the largest for rank 32. The cubic stayed within 0.001 pp of the best model in both final sweeps. These differences are small, and the folds share most of their observations.

### Rate uncertainty and sensitivity to individual runs
Three pairs of repeated runs differed by 0.020, $-0.041$ and 0.019 pp. Under independent, equal-variance training fluctuations the implied single-run scale is $(\sum_j d_j^2/6)^{1/2}=0.0202$ pp. Under Gaussian noise the 95% interval is 0.011--0.075 pp from three degrees of freedom. For each rank, we added independent Gaussian noise to the observed gains and refitted the cubic 250 times. For each rank we used the larger of the repeat estimate and the vertical residual scale $(\mathrm{SSE}/(n-4))^{1/2}$. The latter was 0.0230 pp for rank 8 and 0.0183 pp for rank 32.
**Table 3.** Peak estimates in millionths of a learning rate. The last column gives the central 95% of perturbed cubic peaks. The deletion range omits one interior observation at a time.

| Rank | Cubic | Vertical cubic | Midpoint | Deletion range | Perturbation range |
| --- | --- | --- | --- | --- | --- |
| 8 | 151.9 | 142.3 | 169.9 | 141.6--164.8 | 116.9--189.3 |
| 32 | 61.6 | 61.8 | 69.3 | 59.1--63.0 | 50.2--73.6 |

These ranges describe sensitivity under a chosen noise model. They omit systematic error from the curve family, adaptive sampling and repeated use of the same conversations. An earlier diagnostic stored alongside the predictions used 80 perturbations at a fixed 0.025 pp scale and gave ranges of 110--183 and 52--78 millionths. Neither calculation determined the pass criterion.

### Overshooting the rank-8 peak
At 404,125 cycles, multiplying the selected rate by four reduced gain from 0.903 to 0.609 pp. Dividing by 3.75 reduced it to 0.811 pp. The corresponding losses of 0.294 and 0.092 pp suggest a higher cost on the fast side. The two distances are only approximately symmetric in log rate. This comparison concerns one adapter and one schedule.

### How far below the peak might a choice fall?
Let $f_j(x)$ be a plausible response curve on the original search interval $I$. For a chosen log rate $x$, define the loss in acceptance gain, or regret, as
$$
 R_j(x)=\max_{u\in I} f_j(u)-f_j(x).
$$
We report the mean and 95th percentile of this quantity. The latter is the threshold exceeded in the worst 5% of simulations. It is distinct from the mean loss within that tail. Neither measure includes the random deviation of a future training run around its response curve.

We fitted an ordinary vertical cubic to each original sweep and generated 4,000 new curves by adding independent Gaussian errors to its fitted values and refitting. The standard deviation was the larger of the residual scale and 0.0202 pp. The repeat estimate has a wide 95% interval of 0.011--0.075 pp. We evaluated each curve on 600 log-spaced rates. This retrospective calculation used the same sweep that informed selection. The original decision used the orthogonal peak, before these risk estimates existed.

[Figure — risk](reproduction/figures/risk.pdf)

*Simulated regret in pp versus rate in millionths on a log scale. The dotted line marks the selected rate. For display, the campaign used a separate set of 3,000 refits on 400 grid points. The vertical range is cropped to show the neighborhood of the peak.*

**Table 4.** Conditional regret in pp. The grid winner is the rate with the highest pre-control score. The last row of each group minimizes the simulated mean on the numerical grid.

| Rank | Choice | $10^6\eta$ | Mean | 95th percentile |
| --- | --- | --- | --- | --- |
| 8 | Selected | 150 | 0.0014 | 0.0053 |
|  | Grid winner | 170 | 0.0043 | 0.0122 |
|  | Lowest simulated mean | 142 | 0.0011 | 0.0043 |
| 32 | Selected | 62 | 0.0005 | 0.0019 |
|  | Grid winner | 55 | 0.0012 | 0.0039 |
|  | Lowest simulated mean | 62 | 0.0005 | 0.0019 |

A broad range of rates had a simulated 95th percentile below 0.045 pp, roughly 77--233 millionths for rank 8 and 28--125 for rank 32. We use the forecast tolerance here only as a scale for comparison. Both grid winners lie inside these ranges. The small simulated differences give little reason to insist on a unique setting.

### What does fitting buy at the same probe budget?
For each rank and budget $n$, we placed one log-spaced grid of $n$ probes across the original range with a shared random offset uniform over one grid step. We drew independent Gaussian errors of 0.0202 pp around the original vertical cubic. This scale is uncertain [0.011, 0.075]. We compared the highest noisy score with the fitted peaks on those same probes in 4,000 trials per budget. Fitted choices were restricted to the sampled interval. Regret was measured against the noiseless peak over the full original range.
[Figure — budget](reproduction/figures/budget.pdf)

*Simulated 95th percentile of regret in pp versus number of probes. Curves use vertical residuals. The cubic series starts at five probes. Counts exclude confirmation and any extension of the initial range.*

**Table 5.** Sensitivity to response shape and noise. Entries give the simulated 95th percentile of regret in pp. The last two scenarios for each rank use 2,500 trials per condition.

| Rank | Response and noise | Best of 5 | Best of 11 | Quadratic, 5 | Cubic, 5 |
| --- | --- | --- | --- | --- | --- |
| 8 | Cubic, 0.0202 | 0.0295 | 0.0229 | 0.0081 | 0.0107 |
|  | Inverted V, 0.020 | 0.0491 | 0.0383 | 0.0432 | 0.0340 |
|  | Cubic, 0.040 | 0.0530 | 0.0449 | 0.0263 | 0.0480 |
| 32 | Cubic, 0.0202 | 0.0297 | 0.0243 | 0.0106 | 0.0074 |
|  | Inverted V, 0.020 | 0.0465 | 0.0388 | 0.0509 | 0.0340 |
|  | Cubic, 0.040 | 0.0566 | 0.0428 | 0.0467 | 0.0462 |

Under the baseline cubic, a five-probe fit yielded less tail regret than selecting the best of eleven. At five probes, the reduction in mean regret from fitting a cubic instead of choosing the highest observation was only 0.0045 pp for rank 8 and 0.0060 pp for rank 32. A quadratic had lower tail regret than the cubic at rank 8.

The five-versus-eleven ordering reversed for both ranks at 0.040 pp of noise. With an inverted V, the rank-8 cubic reduced tail regret relative to the best of five while slightly increasing mean regret (0.0191 versus 0.0185 pp). The metric matters.

**Scope of the comparison.** The original campaign used eight and eleven pre-control points. Five probes are a simulation scenario. These trials compare selection rules on a given range. They do not measure the cost of discovering that range, the benefit of extending an arm, or the end-to-end cost of PEAK.

## Dependence on training corpus size
[Figure — sweep](reproduction/figures/sweep.pdf)

*Observed gains in pp against peak learning rate in millionths. Lines connect measured settings within each corpus size. Smaller corpora have only four rates for rank 8 and three for rank 32. The full-corpus lines exclude the checks and late observation.*
At a rank-8 rate of 0.0006, gain rose from 0.173 pp on 24,857 cycles to 0.609 pp on 404,125. At 0.0001 it rose from 0.616 to 0.871 pp. The larger corpus reduced the cost of the aggressive schedule. The sparse smaller sweeps cannot locate five independent cubic peaks reliably.

### A descriptive model across corpus sizes
After the checks we fitted the original 50 observations, including the late result, separately by rank. Define $L=\log_2(N/404,125)$ and $u=\ln\eta-a-bL$. We model the response by
$$
 g=c+dL+\exp\{\mathrm{clip}(kL,-3,3)\}\big(-|e|u^2+f u^3\big).
$$
The local peak at $u=0$ moves by a factor $\exp(b)$ per doubling. We minimize squared residuals in units of 0.022 pp plus $(b/0.30)^2+(k/0.50)^2$. This penalty favors limited drift. We refit 300 Gaussian perturbations of the fitted values with residual scales of 0.049 and 0.026 pp.
[Figure — depth](reproduction/figures/depth.pdf)

*Jointly fitted rates and central 95% perturbation ranges. The vertical line marks the largest corpus used for this fit. Dashed extensions beyond it are extrapolations.*
The estimated multipliers per doubling are 0.982 [0.876, 1.074] and 1.021 [0.934, 1.298]. Both intervals include one. They leave room for appreciable drift, particularly for rank 32. The fitted rates at 404,125 cycles are 150.2 and 64.5 millionths. These retrospective estimates use more information than the frozen single-size predictions.

### A later check at 498,478 cycles
The next training pool added 94,353 eligible cycles (23.3%), reaching 4,772 requests from 2,534 families. We kept both rates and the original evaluation set. The campaign extrapolated the previously measured gains using slopes from saturating and non-saturating corpus-size fits. The recorded forecasts were 0.915 and 0.890 pp. We use the same absolute-error tolerance of 0.045 pp as in Table 1.

**Table 6.** Larger-corpus predictions and recorded replay results. All gains and errors are in pp. The error compares the pre-export outcome with the forecast.

| Rank | $10^6\eta$ | Forecast | Replay | Error | 95% interval | Export |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | 150 | 0.915 | 0.837 | $-0.078$ | [0.653, 1.025] | 0.740 |
| 32 | 62 | 0.890 | 0.855 | $-0.035$ | [0.666, 1.046] | 0.746 |

Both predictions were high. Rank 8 missed the tolerance, while rank 32 remained within it. Relative to the checks at 404,125 cycles, replay gains fell by 0.066 and 0.023 pp. Adding this tranche did not improve either observed score. The evaluation intervals describe variation across families conditional on the trained weights. They are not prediction intervals for a retraining run.

**Timing matters.** At 18:58:56 on 25 December, the rank-8 run began. Its midpoint score of 0.790 pp was logged at 19:06:02. The forecast record was written at 19:07, before the final score at 19:16:01. The campaign notes say that the midpoint entry had not been read. Its availability prevents us from treating the rank-8 forecast as a fully blind pre-run prediction. The rank-32 run began at 19:16:28 and its final score was logged at 19:29:56, both after the forecast.

### Height and location are separate questions
Only one rate was trained per rank at this corpus size. A change in the height of the whole curve, a shift in the peak, a change in shape and training variability can all affect that one observation. The rank-8 miss concerns the forecast at the selected rate. It cannot establish that a different rate would have recovered the shortfall.

The new observations also cannot distinguish an unusually unfavorable seed from a change in the distribution of training examples. Additional runs at the same rate would estimate variability. Runs on either side would begin to identify a location shift. Both are needed before attributing the result to the extra data.

**Decision for a costly run.** A failed forecast should prompt a review before committing more compute. First check whether the training pool, evaluation protocol or export format changed. Then repeat the selected rate if resources allow. If the shortfall persists, probe the two sides again. A curve fitted on the previous corpus cannot by itself justify a new performance forecast.

## Principle of three-probe recalibration
### Which quantities can be reused?
Near an interior maximum, translating the origin of a cubic to its stationary point gives
$$
 f(x)=H+s(x-\mu),\qquad s(z)=-az^2+bz^3,\quad a>0.
$$
Here $\mu$ is the log rate at the local maximum, $H$ its gain, $-2a$ the second derivative there and $6b$ the third derivative. At offsets $\pm t$, the difference $f(\mu+t)-f(\mu-t)=2bt^3$ isolates asymmetry. Negative $b$ predicts a steeper decline on the fast side. A cubic can turn again far from the peak. We interpret these coefficients locally.

**Table 7.** Reference shapes recovered from the pre-control orthogonal cubics. Logarithms are natural and gains are in pp. Rates below use analytic stationary points before operational rounding.

| Rank | $10^6\exp(\mu)$ | $H$ | $a$ | $b$ |
| --- | --- | --- | --- | --- |
| 8 | 151.96 | 0.89755 | 0.10396 | $-0.04206$ |
| 32 | 61.60 | 0.87060 | 0.05389 | $-0.01169$ |

### Estimating only location and height
For a new corpus we tentatively keep $a,b$ fixed for that rank. For three observed pairs $(x_i,y_i)$, define $h_i(m)=y_i-s(x_i-m)$ and $\bar h(m)=\sum_i h_i(m)/3$. Vertical least squares then reduces to a one-dimensional search:
$$
 \widehat\mu=\arg\min_{m\in[\min x_i,\max x_i]}
 \sum_{i=1}^{3}\big(h_i(m)-\bar h(m)\big)^2,\quad
 \widehat H=\bar h(\widehat\mu).
$$
Three points leave only one residual degree of freedom for a regular two-parameter fit. A low residual alone gives little protection against a change in shape. The fourth run is reserved for an observation at $\exp(\widehat\mu)$ after freezing the forecast.
[Figure — workflow](reproduction/figures/workflow.pdf)

*Proposed recalibration. The stored shape comes from a previous sweep of the same rank. The fourth observation tests the predicted gain. A failed check sends the experiment back to sampling.*
 The ideal direct cost is four equal-cost runs, half the cost of eight and one third of twelve. These are counts for a successful repeat campaign. A full cost comparison must include the initial sweep, extensions, failed checks and the confirmation policy of every comparator.

## A retrospective test of shape reuse
### What can be tested with the existing observations?
The rank-8 sweeps at four smaller corpus sizes contain four common rates, 40, 100, 300 and 600 millionths. We took the shape from the 404,125-cycle fit, withheld one observation from each smaller sweep in turn, and estimated only location and height from the other three. We evaluated 20,001 equally spaced candidate log rates between the extreme retained rates. No optimum landed on a search endpoint.

This analysis runs from a larger corpus to smaller ones. It tests a necessary practical concern about shape portability in a direction available from the data. A masked grid value generally differs from the estimated peak. No new training run was made at any relocated peak. The smaller rank-32 sweeps have only three observations each, leaving no fourth point to withhold.

[Figure — transfer](reproduction/figures/transfer.pdf)

*Rank-8 transfer errors in pp, predicted minus observed. Each column identifies a different omitted rate. The shaded band uses the original 0.045 pp tolerance as a descriptive reference. Rates in the headings are in millionths. The two middle columns test interpolation and the outer columns test extrapolation.*
**Table 8.** Mean absolute error in pp. The simpler comparator keeps the original peak rate and estimates only a shift in gain from the same three observations. Counts are within the reference tolerance.

| Parameters refitted | Error | Count | Error | Count |
| --- | --- | --- | --- | --- |
| Height alone | 0.0605 | 3/8 | 0.1078 | 3/8 |
| Height and position | 0.0684 | 3/8 | 0.1179 | 3/8 |

### Where the assumption breaks down
When we hid the highest rate on the smallest corpus, the shifted curve predicted 0.433 pp and the observed gain was 0.173 pp. The analogous error fell from 0.260 to 0.097 pp on the largest of the four smaller corpora. The fast arm changed enough to matter. Even among interior points, estimating a horizontal shift did not improve mean absolute error over a height shift alone.

The folds reuse observations, and we designed this diagnostic after seeing the sweeps. These counts cannot estimate a prospective success probability. They do show why locating a fairly stable peak across corpus sizes does not justify freezing both shape coefficients throughout the observed range.

Under exact shape reuse and Gaussian noise of 0.0202 pp [0.011, 0.075], 400 simulated repetitions averaged 7.4 of eight interior predictions within tolerance. At 0.040 pp the mean fell to 5.1 and 11% of repetitions produced three or fewer successes.
### Does the answer change nearer the peak?
Every interior holdout in the rank-8 diagnostic retained 600 millionths, four times the chosen rate. We therefore conducted a post hoc comparison with this fast point removed. We used the three available rates of 40, 100 and 300 millionths for rank 8 and 40, 75 and 150 for rank 32. These sets are closer to the peak overall but do not match the proposed half, equal and double design. In particular, 40 is below half the selected rank-8 rate.

For each smaller corpus we fitted height and location with the reference shape frozen. We summed squared residuals and compared them with 1,500 simulations at the original peak location under independent Gaussian noise of 0.0202 pp [0.011, 0.075]. We repeated the calculation with only height adjustable. The equivalent noise is the assumed scale times the square root of the observed sum of squares divided by its simulation mean.
**Table 9.** Post hoc residual checks. The final column counts simulations with residual sums at least as large as observed. The degrees of freedom are nominal.

| Data | Location | df | Equivalent noise (pp) | Exceedances |
| --- | --- | --- | --- | --- |
| Rank 8, three rates | Free | 4 | 0.027 | 184/1,500 |
| Rank 32, three rates | Free | 4 | 0.021 | 591/1,500 |
| Both, three rates | Free | 8 | 0.024 | 255/1,500 |
| Both, three rates | Fixed | 16 | 0.032 | 1/1,500 |
| Rank 8, including 600 | Free | 8 | 0.061 | 0/1,500 |

With three rates per corpus the pooled free-location residuals were compatible with that simulation ($p_{\rm MC}\simeq0.17$). Only eight residual degrees of freedom remain. These are in-sample fits, the subset was chosen after inspection and the noise scale is weakly determined. Compatibility leaves the transfer hypothesis open. It cannot establish predictive accuracy.

### How much would a moving peak cost?
We simulated 1,500 three-probe fits per shift, using the proposed rates and the same uncertain noise scale. The table assumes that both shape coefficients transfer exactly. The loss is measured on the noiseless response and excludes the cost of the probes.
**Table 10.** Simulated mean regret in pp. The multiplier acts on the learning rate at the peak.

| Peak shift | Keep, rank 8 | Refit, rank 8 | Keep, rank 32 | Refit, rank 32 |
| --- | --- | --- | --- | --- |
| $\times 1$ | 0.0000 | 0.0011 | 0.0000 | 0.0021 |
| $\times 1.25$ | 0.0047 | 0.0021 | 0.0026 | 0.0025 |
| $\times 1.5$ | 0.0143 | 0.0028 | 0.0081 | 0.0023 |
| $\times 2$ | 0.0359 | 0.0024 | 0.0220 | 0.0019 |
| $\times 0.5$ | 0.0640 | 0.0002 | 0.0298 | 0.0006 |

Keeping the rate avoids estimation noise when the peak stays put. Recalibration helps in the larger shifts shown here. The search was constrained to the probe interval, so a true peak at either endpoint benefits from clipping. Changing the scale of the shape can reverse small advantages.

## Discussion
### How much slower should a larger adapter learn?

At the original shared rate of 0.000300, gains were 0.846 pp for rank 8 and 0.657 pp for rank 32. Lowering the latter rate to 0.000075 raised its gain to 0.864 pp and reversed the observed ordering. Comparing adapter sizes at a single rate can obscure what each can achieve.
The ratio of selected rates is $150/62=2.42$ for a fourfold rank increase. A strict inverse-rank rule anchored at rank 8 would select 37.5 millionths for rank 32. The closest tested setting, 40 millionths, yielded 0.844 pp, only 0.034 pp below the check. Chen et al. [4] analyze how rank scaling depends on parameterization and initialization. Inverse scaling is one possible regime. Two ranks in a single implementation cannot identify a scaling law.

The apparent rank gap shrank from 0.189 pp at the shared starting rate to 0.025 pp at the selected rates. For orientation, independent training fluctuations of 0.0202 pp per run would give a difference scale of 0.0285 pp. The controls share a seed and evaluation set, and we lack an estimate of their covariance. These results establish neither a rank advantage nor statistical equivalence.

### A decision for the next experiment
We would retain 0.000150 and 0.000062 as starting settings for a one-million-cycle run. The joint model projects 147 [90, 202] and 66 [48, 100] millionths there. At ten million cycles its ranges widen to 60--254 and 38--236 millionths. Before committing to that scale we would measure rates on either side of each candidate and extend the sweep if the peak remains unbracketed. No observation above 404,125 cycles enters the joint fit.

### Protocol specified before the pilot
Freeze the following rules before training. Each trial starts from the original MTP weights on the enlarged corpus. Continuing from an already adapted model is a separate experiment.

1. Train each rank at half, equal to and twice its selected rate. In millionths these are 75, 150 and 300 for rank 8 and 31, 62 and 124 for rank 32.
2. Freeze the two shape coefficients in Table 7. Fit height and location using Section 8. Record the implied rate and expected gain before launching a fourth run at that rate.
3. Require both an absolute forecast error at most 0.045 pp and a measured gain no more than 0.045 pp below the old rate on the same new corpus. Publish any failure and repeat the full sweep for that rank.

This pilot costs eight runs across two ranks before any fallback. One seed cannot establish statistical non-inferiority. Under equal independent Gaussian fluctuations, a one-sided 5% normal approximation at 80% power and zero true difference suggests roughly three runs per rate at 0.020 pp noise and ten at 0.040 pp. Re-estimate noise first, then evaluate on fresh families and compare exported weights. Charge every failed check and extension to the procedure.

## Conclusion
PEAK combines established methods to make a rate choice explicit and testable. Both predictions held at the calibration size. On a larger corpus both were high and one missed the tolerance. Simulated tail benefits depended on training noise. At one million cycles both forecasts passed, as did the center-probe baseline. Benefit from changing the rate remains uncertain.
## Prospective recalibration at 1,009,917 cycles
On 26 December we ran the three-rate protocol on 1,009,917 cycles from 5,658 requests. Each run starts from the original MTP. The trois\_points.sh driver uses seed 5403 and one pass in relu mode. The halfway and final scores are checkpoints within that pass. The center rate reuses round 6. The shape coefficients calibrated at 404,125 cycles remain fixed.

We fitted peak location and height on the 124 tuning conversations. We compared gains on 359 other conversations excluded from training and rate selection. Several models had already been scored on the latter set, so it provides an assessment independent of rate selection with repeated use across the campaign.

**Table 12.** Pre-export gains in first-token acceptance, in pp. Bold lines identify the fourth training run.

| Rank | $10^6\eta$ | Tuning (124) | Assessment (359) |
| --- | --- | --- | --- |
| 8 | 75 | 0.839 | 0.885 |
| 8 | 150 | 0.856 | 0.918 |
| 8 | 300 | 0.818 | 0.897 |
| 8 | **157** | **0.886** | **0.928** |
| 32 | 31 | 0.828 | 0.895 |
| 32 | 62 | 0.872 | 0.916 |
| 32 | 124 | 0.867 | 0.930 |
| 32 | **87.3** | **0.896** | **0.932** |

The forecasts of 0.869 and 0.875 pp were frozen at 10:50:29 and 11:15:19, respectively. Their errors of $+0.017$ and $+0.021$ pp were within the prespecified 0.045 pp tolerance. Both recalibrated rates also met the pilot's second criterion, a gain no more than 0.045 pp below the center rate. A retrospective baseline using the center observation as the forecast would have erred by 0.030 and 0.024 pp and also passed. The tolerance could not distinguish the methods.

On the 359 conversations, the paired differences from the center rates were $+0.009$ pp [$-0.013$ to $+0.032$] for rank 8 and $+0.015$ pp [$-0.010$ to $+0.041$] for rank 32. At rank 32, the 124-millionths probe yielded 0.930 pp and the fourth run 0.932 pp. After export, tuning-set gains at recalibrated and center rates were 0.765 versus 0.751 pp for rank 8 and 0.784 versus 0.787 pp for rank 32. The pilot confirmed gains within its tolerance. A benefit from changing rates and the precise location of the maximum remain uncertain.

## Corpus size and measured throughput
At fixed rates, the estimated effect of moving from 404,125 to 1,009,917 cycles depends on the evaluation set. It was $-0.026$ pp [$-0.074$ to $+0.022$] on the tuning set and $+0.047$ pp [$+0.017$ to $+0.078$] on the assessment set, averaged over both ranks. On the latter, rank-8 gain rose from 0.855 to 0.918 pp and rank-32 gain from 0.885 to 0.916 pp. Most of the observed gain came by about 500,000 cycles. The conversation-level intervals condition on the trained weights. Each size used one training seed.

**Table 13.** Live comparison on 388 new prompts. Round-6 adapters use the center rates. Paired gains use log throughput ratios by prompt.

| MTP | tok/s | Tokens/cycle | ms/cycle | Paired gain |
| --- | --- | --- | --- | --- |
| Original | 99.19 | 2.668 | 26.90 | Reference |
| Rank 8 | 100.04 | 2.695 | 26.94 | $+0.92 %$ |
| Rank 32 | 100.31 | 2.698 | 26.90 | $+1.14 %$ |

The benchmark rotates the order of the three variants and caps generation at 256 tokens. The paired throughput intervals at 95% are [$-0.06 %$ to $+1.91 %$] and [$+0.22 %$ to $+2.04 %$]. The between-rank difference is $+0.22 %$ [$-0.64 %$ to $+1.07 %$]. The gain coincides with more tokens per cycle and similar cycle durations. The benchmark includes neither an A/A control nor an output-quality assessment. It tests the center-rate adapters, distinct from the fourth-run weights. Thus it measures a practical effect of adapting MTP at the center rates.

**Provenance.** This update draws on frozen forecasts and evaluations in eval/trois/, the final live comparison and the campaign's training logs. The live intervals use 20,000 paired resamples of the prompts. The corpus-size series comes from the million-cycle report. The external comparison with Splash is outside the estimate of PEAK's recalibration effect.

## Interpretation and reproducibility

**What the evidence covers.** Tables 1 and 6 compare written forecasts with trained models scored by replay. Tables 4 and 5 describe simulated regret. Table 8 uses withheld observations. Table 9 assesses in-sample residuals, and Table 10 simulates drift. Table 13 reports the separate throughput experiment.

**Geometry.** Machine load can change elapsed time. The programmed rate here follows the optimizer step index, with no evidence of measurement error in the horizontal coordinate. Classical Deming regression assumes error in both variables [10]. For the historical fits we instead used a geometric convention.
For the peak fits we minimize the sum of squared distances to a piecewise-linear approximation of each curve. We scale the horizontal axis by $\mathrm{range}(y)/\mathrm{range}(x)$ so the observed ranges match. The midpoint rate is $\sqrt{\eta_Q\eta_V}$, since the segment lies in log-rate coordinates. Its height is the mean of the two fitted peak heights.
**Scope.** This study concerns a single checkpoint, a single evaluation collection and mostly one training seed. The 124 evaluation families were unseen during weight updates but were consulted repeatedly during tuning. A live evaluation must measure tokens per cycle, elapsed time per cycle and output quality after export. Changes in future contexts cannot be reconstructed from the recorded first positions.

**Research record.** The calibration campaign contains 50 observations. Two further training runs at 498,478 cycles appear only in the follow-up comparison. The prediction log predates the final scores. The archive retains the time ordering and the rank-8 midpoint caveat.
## References

[1] E. J. Hu et al. [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685). ICLR, 2022. arXiv:2106.09685.
[2] G.Biesse. [Mixture of Heterogeneous Predictors (MoHP)](https://github.com/MalphasXIII/MoHP---Mixture-of-Heterogenous-Predictors). PLOUF project repository, 2026.
[3] Nighttime Imaging 'N' Astronomy. [Auto-Focus](https://nighttime-imaging.eu/docs/master/site/advanced/autofocus.html). N.I.N.A. documentation, Parabolic + Trends fitting option.
[4] N. Chen, S. Villar and S. Hayou. [Learning Rate Scaling across LoRA Ranks and Transfer to Full Finetuning](https://arxiv.org/abs/2602.06204). arXiv:2602.06204, 2026.
[5] J. Bjorck, A. Benhaim, V. Chaudhary, F. Wei and X. Song. [Scaling Optimal LR Across Token Horizons](https://proceedings.iclr.cc/paper_files/paper/2025/file/cffa22c56c0df3b3edb1df8a9ad67804-Paper-Conference.pdf). ICLR, 2025.
[6] Z. Yang, H. Zhang, J. Xu and J. Zhang. [On the Nonlinearity of Learning Rate Scaling for LLM Training](https://arxiv.org/abs/2606.29158). arXiv:2606.29158, 2026. See especially the discussion of sweep boundaries.
[7] G. Yang et al. [Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer](https://arxiv.org/abs/2203.03466). arXiv:2203.03466, 2022.
[8] M. Wistuba and J. Grabocka (2021). [Few-Shot Bayesian Optimization with Deep Kernel Surrogates](https://arxiv.org/abs/2101.07667). arXiv:2101.07667.
[9] NIST/SEMATECH. [How to confirm DOE results (confirmatory runs)](https://www.itl.nist.gov/div898/handbook/pri/section4/pri46.htm). e-Handbook of Statistical Methods, section 5.4.6.
[10] NIST. [Deming Fit, Deming Regression](https://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/demfit.htm). Dataplot reference manual. See also [SciPy's orthogonal distance regression documentation](https://docs.scipy.org/doc/scipy/reference/odr.html).}

## Complete learning-rate sweep
**Table 11.** All 50 pre-export replay gains in percentage points over the unadapted mixture. Rates are multiplied by $10^6$. A dash indicates an unmeasured setting. Bold rows are prospective checks. The dagger marks the late result, scored at 18:11 and excluded from selection.

| $10^6\eta$ | 24,857 | 50,059 | 100,603 | 201,413 | 404,125 |
| --- | --- | --- | --- | --- | --- |
| Rank 8 |  |  |  |  |  |
| 20$^\dagger$ | -- | -- | -- | -- | 0.767 |
| 40 | 0.527 | 0.653 | 0.705 | 0.732 | 0.811 |
| 65 | -- | -- | -- | -- | 0.859 |
| 100 | 0.616 | 0.707 | 0.716 | 0.753 | 0.871 |
| **150** | -- | -- | -- | -- | **0.903** |
| 170 | -- | -- | -- | -- | 0.899 |
| 300 | 0.615 | 0.661 | 0.703 | 0.777 | 0.846 |
| 350 | -- | -- | -- | -- | 0.764 |
| 420 | -- | -- | -- | -- | 0.758 |
| 600 | 0.173 | 0.183 | 0.250 | 0.539 | 0.609 |
| Rank 32 |  |  |  |  |  |
| 5 | -- | -- | -- | -- | 0.714 |
| 11 | -- | -- | -- | -- | 0.779 |
| 17 | -- | -- | -- | -- | 0.815 |
| 25 | -- | -- | -- | -- | 0.834 |
| 40 | 0.619 | 0.709 | 0.700 | 0.792 | 0.844 |
| 55 | -- | -- | -- | -- | 0.879 |
| **62** | -- | -- | -- | -- | **0.878** |
| 75 | 0.651 | 0.657 | 0.751 | 0.794 | 0.864 |
| 110 | -- | -- | -- | -- | 0.847 |
| 150 | 0.542 | 0.567 | 0.736 | 0.768 | 0.821 |
| 210 | -- | -- | -- | -- | 0.795 |
| 300 | -- | -- | -- | -- | 0.657 |

### Numerical reproduction
The cubic distance calculation uses 200 vertices. We locate the peak on 2,000 equally spaced log rates inside the observed range. To reproduce the recorded predictions exactly, we interpolate the fitted values on the campaign's auxiliary 160-point grid at the rounded rates. The retrospective size model includes both checks and the late result. The transfer test excludes all three.

### Data and code availability
The accompanying archive contains the 50 calibration observations and two follow-up scores, the timestamped prediction record with outcomes, four control logs, numerical routines, analysis scripts, figure sources and this manuscript. The initial analysis closed at 18:15 and follow-up logs extend through 19:30 on 25 December 2026. The archive reproduces the curve fits from aggregate scores. It does not contain model weights, training states or individual conversations. Repeating training or reconstructing the conversation bootstrap requires those underlying records.
