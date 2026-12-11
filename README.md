# Antenna Theory Report

Report for the Antenna Theory course, Faculty of Engineering, Alexandria University. Submitted to Prof. Dr. Said El-Khamy.

**Author:** Yehia Said Gewily (21010705), December 2026

**Report PDF:** [`Antenna_Report_Gewily.pdf`](Antenna_Report_Gewily.pdf)

**Interactive graphs:** https://htmlpreview.github.io/?https://github.com/YehiaGewily/antenna-theory-report/blob/main/docs/index.html

## Topics

1. **Loop antennas and their applications.** Small- and large-loop radiation resistance and directivity, radiation efficiency, ferrite-rod receivers, radio direction finding, and RFID/NFC inductive coupling.
2. **Radiation resistance, directivity and normalized pattern for different L.** A thin centre-fed dipole from 0.1λ to 3λ: R<sub>r</sub>, R<sub>in</sub>, D<sub>0</sub>, HPBW, and 2-D/3-D patterns.
3. **H-plane sectoral and pyramidal horns.** Fresnel-integral and aperture-integration patterns, universal directivity curves, the effect of phase error, and an optimum-gain X-band pyramidal horn design.

## Key results

| Quantity | Value |
|---|---|
| Half-wave dipole | R<sub>in</sub> = 73.1 Ω, D<sub>0</sub> = 2.15 dBi |
| Maximum dipole directivity | 5.18 dBi at L ≈ 1.27λ |
| H-plane horn, ρ<sub>2</sub> = 10λ, optimum a<sub>1</sub> = 5.48λ | D<sub>H</sub> = 11.76 dBi |
| Pyramidal horn designed for 22.6 dB at 11 GHz (WR-90) | a<sub>1</sub> = 6.00λ, b<sub>1</sub> = 4.72λ, D = 22.51 dBi, aperture efficiency 50.1% |

Every closed-form dipole and horn result agrees with an independent numerical integration to better than 10⁻¹⁰.

## Repository layout

```
Antenna_Report_Gewily.pdf    final report
report_source/
  Antenna_Report_Gewily.tex  LaTeX source (compile with pdflatex, twice)
  antenna_sims.py            all simulations
  results.json               every number quoted in the report
  figs/                      generated figures
  Alexandria_University_logo.jpg
docs/index.html              interactive graphs (open via the link above)
```

## Reproduce

```bash
pip install -r requirements.txt
cd report_source
python antenna_sims.py        # regenerates figs/ and results.json (about 7 s)
pdflatex Antenna_Report_Gewily.tex && pdflatex Antenna_Report_Gewily.tex
```

## Main reference

C. A. Balanis, *Antenna Theory: Analysis and Design*, 4th ed., Wiley, 2016.
