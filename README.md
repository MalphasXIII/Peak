# PEAK

**Probe · Extend · Assess · Keep**

### Risk-aware learning-rate calibration for LoRA

How do you choose a learning rate when a full sweep takes hours? PEAK borrows from telescope autofocus. Probe both sides of the response peak, extend the sweep where the peak is poorly constrained, then check a recorded prediction in a new training run.

| Read the paper | Reproduce the analysis |
| --- | --- |
| [English paper](PEAK-v2.pdf) · [Article en français](PEAK-v2-FR.pdf) | [Instructions](reproduction/README.md) · [Measurements](reproduction/measurements.csv) · [Follow-up runs](reproduction/followup.csv) |

## PEAK v3 · 26 December 2026

| Edition | PDF | Markdown | LaTeX |
| --- | --- | --- | --- |
| Français | [PDF](PEAK-v3-FR.pdf) | [Markdown](PEAK-v3-FR.md) | [LaTeX](sources/PEAK-v3-FR.tex) |
| English | [PDF](PEAK-v3-EN.pdf) | [Markdown](PEAK-v3-EN.md) | [LaTeX](reproduction/PEAK-v3-EN.tex) |

[Download the v3 source and follow-up data package](PEAK-v3-sources-et-donnees.zip).

At 1,009,917 training cycles, the three-probe procedure predicted the fourth-run gains within 0.045 percentage points at both LoRA ranks. The center-probe baseline also met that tolerance. A separate live comparison on 388 new prompts measured paired throughput gains of +0.92% and +1.14% for the rank-8 and rank-32 adapters trained at the center rates.

## Original calibration and follow-up (v2)

The experiments adapt Plouf's multi-token predictor at LoRA ranks 8 and 32. Gains are **percentage points of first-token acceptance in replay**, relative to the original predictor mixture.

| Training cycles | LoRA rank | Peak learning rate | Forecast | Observed |
| ---: | ---: | ---: | ---: | ---: |
| 404,125 | 8 | 0.000150 | +0.898 | +0.903 |
| 404,125 | 32 | 0.000062 | +0.871 | +0.878 |
| 498,478 | 8 | 0.000150 | +0.915 | +0.837 |
| 498,478 | 32 | 0.000062 | +0.890 | +0.855 |

Both initial controls were within 0.01 points of the forecast. On the larger corpus, the rank-8 result missed the 0.045-point tolerance. V3 reports the subsequent pilot at one million cycles.

## From telescope focus to model training

A telescope's focus curve can be characterized once and recalibrated after a filter change. Three series of three images supply FWHM measurements to relocate the focus minimum. A direct measurement at the calculated position checks the prediction. The French edition expands on this protocol and its connection to estimating the location and height of a learning-rate response peak.

## Editable sources

| Edition | Markdown | LaTeX |
| --- | --- | --- |
| Français | [Article](PEAK-v2-FR.md) | [Source](sources/PEAK-v2-FR.tex) |
| English | [Paper](PEAK-v2.md) | [Source](reproduction/PEAK-v2.tex) |

## Repository contents

- [Reproduction package](reproduction/) — aggregate measurements, analysis scripts, figures, control logs and English LaTeX.
- [French LaTeX and figures](sources/) — source of the revised French edition.

**Author** — G. Biesse

## Cite PEAK

G. Biesse (2026). *PEAK: Risk-Aware Learning Rate Calibration for LoRA*, v3. https://github.com/MalphasXIII/Peak

```bibtex
@misc{biesse2026peak,
  author = {Biesse, G.},
  title = {{PEAK}: Risk-Aware Learning Rate Calibration for {LoRA}},
  year = {2026},
  version = {3},
  url = {https://github.com/MalphasXIII/Peak}
}
```

The papers and figures use **CC BY 4.0** with attribution to G. Biesse. The implementations, scripts and reusable technical materials use **MIT**. See [licenses and attribution](LICENSE.md) and [citation metadata](CITATION.cff).
