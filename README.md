# Reproducing data in "Harmonic Aggregation Entropy: A Highly Discriminative Harmonic Feature Estimator for Time Series" with a random number generator

**Summary**

- The y positions of **1,000 plotted dots** in Figure 20 (four box-plot panels, five methods, 50 dots each) equal MATLAB `rng(seed)` streams: the Bispectrum dots are `rand` draws scaled `lo + width * u` in blocks of 10, 30 and 10 dots, and the STFT, CWT, SDP and Imposed Method dots are `mean + sd * randn` with round constants, drawn one after another from the same stream. Seeds 2, 8, 12 and 12 for panels (a) to (d).
- The caption presents the figure as "Performance differences of four harmonic detection methods for 2D images"; Section 4 describes the CNN results on sea trial data. The paper does not say any of the dots were generated.
- The Bispectrum entry of Table 2 equals the lower bound of the 30-dot block in all four panels, and 9 of the 20 Table 2 cells equal a recipe constant; Table 2 itself equals the metrics of the Figure 19 confusion matrices (20 of 20).
- 5 draws are consumed without a dot, the drawn boxes are not the quartiles of the dots, and the Figure 16 dots were not reproduced (see "Not explained").

## Paper

Ye Wang, Zhentao Yu, Cheng Chi, Bozhong Lei, Jianxin Pei, Dan Wang, "Harmonic Aggregation Entropy: A Highly Discriminative Harmonic Feature Estimator for Time Series", *Entropy* 27(7), 738 (2025). DOI: [10.3390/e27070738](https://doi.org/10.3390/e27070738); Europe PMC: [PMC12295265](https://europepmc.org/article/PMC/PMC12295265).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

The paper has no data table or spreadsheet for these values. They are the dots of Figure 20 (page 17), drawn as vector circles in the PDF next to each box: (a) Accuracy, (b) Precision, (c) Recall, (d) F1, each with Bispectrum, STFT, CWT, SDP and Imposed Method, 50 dots per method. `extract_points.py` reads every dot's y position and converts it to axis units with the axis ticks (`figure_points.csv`, 1,000 dots); `table2.csv` transcribes Table 2.

What the paper says. Figure 20 caption: "Performance differences of four harmonic detection methods for 2D images: (a) Accuracy. (b) Precision. (c) Recall. (d) F1." Section 4: "Using this model, we trained each of the five methods and conducted 100 tests on the test set. The average detection results are shown in Figure 19."; "From the distribution of box plots, it can be seen that the performance fluctuations of the method proposed in this paper are almost negligible." Data Availability: "The data that support the findings of this study are available from the corresponding author, [D.W.], upon reasonable request." The only simulation in the paper (Section 3) concerns the synthetic harmonic signals of Figures 9 to 14; no sentence about Figure 20 mentions simulated, random or generated values.

## Finding

The complete generating program in MATLAB (Octave's `rand` and `randn` are other algorithms, so `replay.m` rebuilds MATLAB's from the stored state there).

```matlab
% Figure 20: panels (a) Accuracy, (b) Precision, (c) Recall, (d) F1; methods Bispectrum, STFT, CWT, SDP, Imposed Method
seed = [2 8 12 12];
% Bispectrum: lo + width*rand in three consecutive blocks of 10, 30 and 10 draws, per panel [lo1 w1 lo2 w2 lo3 w3]
bisp = [0.930 0.030 0.938 0.010 0.945 0.005; 0.935 0.030 0.943 0.010 0.950 0.005; 0.927 0.030 0.932 0.010 0.938 0.005; 0.933 0.030 0.938 0.010 0.942 0.005];
% STFT, CWT, SDP, Imposed Method: mean + sd*randn, per panel one row [mean sd] per method
ms = zeros(4, 2, 4);
ms(:,:,1) = [0.900 0.0020; 0.895 0.0017; 0.902 0.0040; 0.968 0.0015];
ms(:,:,2) = [0.894 0.0020; 0.870 0.0020; 0.898 0.0030; 0.964 0.0019];
ms(:,:,3) = [0.915 0.0020; 0.925 0.0020; 0.924 0.0030; 0.972 0.0016];
ms(:,:,4) = [0.903 0.0020; 0.896 0.0020; 0.910 0.0030; 0.968 0.0015];
% draws of a group's randn(50 + k) that no dot shows (1-based): (a) STFT, (b) SDP, (c) STFT
drop = cell(4, 4);
drop{1,1} = 9;  drop{2,3} = 50;  drop{3,1} = [25 42 46];
dots = cell(4, 5);
for p = 1:4
  rng(seed(p));                              % one stream per panel, used in this order
  b = bisp(p, :);
  dots{p,1} = [b(1) + b(2)*rand(10,1); b(3) + b(4)*rand(30,1); b(5) + b(6)*rand(10,1)];
  for m = 1:4
    z = randn(50 + numel(drop{p,m}), 1);
    z(drop{p,m}) = [];
    dots{p,m+1} = ms(m,1,p) + ms(m,2,p)*z;   % 50 values, the y positions of the dots in axis units
  end
end
disp(dots{2,1}(1:3)')
```

- **Distributions.** Bispectrum: uniform, three blocks of 10, 30 and 10 consecutive draws, widths 0.030, 0.010 and 0.005 (panel (a): 0.930 to 0.960, 0.938 to 0.948, 0.945 to 0.950). The other four methods: normal with a round mean (3 decimals) and sd (0.0015 to 0.0040). The constants are the roundest values that fit (observation 4).
- **Stream positions.** Each panel is one stream: `rand(50)` uses words 0 to 99, then `randn` groups follow in the order STFT, CWT, SDP, Imposed Method. Dots follow draw order, one draw per dot; 5 draws are consumed without a dot (observation 6).
- **Derived values.** None: every dot is a direct draw. Table 2 is not generated here (observations 2 and 3).
- **The paper does not say the dots were generated.**
- **Tolerance.** A dot is reproduced when its y position is within 0.04 pt of the generated one. The figure's own coordinates are quantised (about 0.03 pt), and the differences lie between -0.002 and +0.036 pt (observation 9).

Run `python replay.py`; it ends with:

```
1000 of 1000 plotted dots reproduced within 0.04 pt (MATLAB rng seeds 2, 8, 12, 12; 5 draws not plotted)
```

`octave --no-gui --quiet replay.m` ends with `1000 of 1000 plotted dots reproduced within 0.04 pt (MATLAB rng seeds 2, 8, 12, 12)`.

## Published vs generated values

Figure 20(b) Precision, seed 8: the screen's finding was the first 10 Bispectrum dots of this panel; the recipe covers all 50 dots of all five methods. Axis units, from `compare.csv` (all 1,000 dots); Bispectrum dots 1 to 10, 11 to 40 and 41 to 50 are its three blocks.

<table>
<tr><th rowspan="2">dot</th><th colspan="2">Bispectrum</th><th colspan="2">STFT</th><th colspan="2">CWT</th><th colspan="2">SDP</th><th colspan="2">Imposed Method</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>1</td><td>0.96123</td><td>0.96120</td><td>0.89217</td><td>0.89214</td><td>0.86865</td><td>0.86863</td><td>0.89726</td><td>0.89725</td><td>0.96195</td><td>0.96194</td></tr>
<tr><td>10</td><td>0.94939</td><td>0.94935</td><td>0.89302</td><td>0.89300</td><td>0.86984</td><td>0.86983</td><td>0.89438</td><td>0.89438</td><td>0.96411</td><td>0.96410</td></tr>
<tr><td>11</td><td>0.94858</td><td>0.94855</td><td>0.89459</td><td>0.89456</td><td>0.87248</td><td>0.87246</td><td>0.89412</td><td>0.89411</td><td>0.96543</td><td>0.96543</td></tr>
<tr><td>40</td><td>0.94939</td><td>0.94938</td><td>0.89204</td><td>0.89201</td><td>0.86989</td><td>0.86988</td><td>0.89654</td><td>0.89654</td><td>0.96615</td><td>0.96615</td></tr>
<tr><td>41</td><td>0.95036</td><td>0.95034</td><td>0.89467</td><td>0.89465</td><td>0.87074</td><td>0.87073</td><td>0.89786</td><td>0.89782</td><td>0.96585</td><td>0.96585</td></tr>
<tr><td>50</td><td>0.95227</td><td>0.95223</td><td>0.89404</td><td>0.89402</td><td>0.87040</td><td>0.87036</td><td>0.89578</td><td>0.89575</td><td>0.96339</td><td>0.96338</td></tr>
</table>

## Figure overlays

Each overlay shows Figure 20 of the article as published (left) and with markers added (right): a red ring around every published dot that `replay.py` reproduces, a black `+` at the generated value (at the dot's own x position), and a label with each group's stream positions and constants; a grey ring would mark a dot that is not reproduced (none here). The two close-ups show that the `+` sit at the centre of their rings.

![Figure 20: 1000 of 1000 points reproduced](overlays/figure_20_overlay.png)

Figure 20 of Wang et al. 2025 (CC BY 4.0), with markers added.

![Figure 20(b) Bispectrum close-up: 50 of 50 points reproduced](overlays/figure_20_zoom_b_bispectrum.png)

Figure 20(b), Bispectrum dots, of Wang et al. 2025 (CC BY 4.0), with markers added.

![Figure 20(b) STFT close-up: 50 of 50 points reproduced](overlays/figure_20_zoom_b_stft.png)

Figure 20(b), STFT dots, of Wang et al. 2025 (CC BY 4.0), with markers added.

## Supporting observations (`python checks.py`)

1. **Dots per group.** Every one of the 20 groups has 50 dots; the text says "conducted 100 tests on the test set".
2. **Table 2 and Figure 19.** Table 2 equals accuracy, precision, recall and F1 computed from the five Figure 19 confusion matrices (500 test samples each) in 20 of 20 entries, at the printed digits.
3. **Table 2 and the recipe.** The Bispectrum entry equals the lower bound of the 30-dot block in 4 of 4 panels (0.938, 0.943, 0.932, 0.938). Over all 20 cells, 9 equal the recipe's constant (a block bound or a mean); the largest difference is 0.008. The mean of the plotted dots is within 0.0005 of Table 2 in 5 of 20.
4. **Round constants.** Free fits of each block lie within 3.5e-05 (bounds), 2.2e-05 (means) and 5e-06 (sds) of round values, in axis units (1 pt is about 0.0013).
5. **Other seeds.** Of seeds 0 to 9,999, only 2, 8, 12 and 12 fit the three Bispectrum blocks of panels (a) to (d) within 0.04 pt; for panel (d) only seed 12 of 0 to 999 fits all four `randn` groups.
6. **Draws without a dot.** (a) STFT: 1 draw (z = 2.70); (b) SDP: 1 (z = 2.50); (c) STFT: 3 (z = 1.83, 2.26, 1.52). Each is above the group's largest plotted dot (z = 2.27, 1.89, 1.27).
7. **Shared stream.** Panels (c) and (d) both use seed 12; the dots of each Bispectrum block are exact linear transforms of one another (r = 0.999999, 0.999980, 0.999947).
8. **One run per dot?** If dot k of panels (b), (c), (d) came from one run, F1 would follow 2PR/(P+R) of the same dot. The F1 dots correlate with that harmonic mean at r = 0.74 (Bispectrum), 0.15, 0.05, 0.04 and -0.14 (the other four methods).
9. **Position quantisation.** Plotted minus generated y position over all 1,000 dots: -0.0020 to 0.0364 pt, mean 0.0169.
10. **Boxes.** The 20 drawn boxes are 1.21 to 2.30 times as tall as the interquartile range of their 50 dots (median 1.63); their edges differ from the dot quartiles by 0.36 to 3.76 pt. The boxes are not the quartiles of the plotted dots.

## Not explained

- **The 5 draws without a dot** (observation 6). All lie above their group's largest dot; the repository does not establish why they are missing (a rejection rule would have to differ between groups).
- **Why the constants differ from Table 2** in 11 of 20 cells (by up to 0.008), and why the Bispectrum dots (mean 0.949 in panel (b)) sit above its Table 2 value.
- **Figure 16** (page 15, five bispectrum integration methods, 1,000 dots read by `scan_pdf.py`). No run of 6 dots lies on the streams searched (`screen/scan_pdf_output.txt`: seeds 0 to 299 for `rand` and NumPy normals, seeds 0 to 24 for `randn`). The DBIB dots centre on 0.909 (accuracy), while Section 4 gives "recognition accuracy reaching 94.8%" and the Figure 17 matrix gives 0.948.
- **The box edges and whiskers, and the kernel curves** beside the dots, were not reproduced (observation 10).

## Open checks

- Whether the 100 tests mentioned in Section 4 and the 50 dots per group are the same runs, and what the authors' per-run scores hold.
- `replay.m` was run in GNU Octave only; that MATLAB's own `rng(seed)`, `rand` and `randn` give the same stream was not run here.
- No earlier version of the work was searched for. The figure's density curves, medians and whisker ends were not examined.

## Technical notes

- The streams are NumPy's `RandomState(seed)` words, which the recipe assumes equal MATLAB's `rng(seed)` (Mersenne Twister, `init_genrand(seed)`). `rand` takes two 32-bit words (`a >> 5`, `b >> 6`) per double; `randn` is the 256-layer ziggurat taking 2 words per try, more on rejection. `replay.py` and `ml_stream.m` implement both.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access article-PDF screen, 2026-11-20).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- The repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

This repository documents one paper. A short script reproduces values that the paper presents as data or results exactly from a standard random-number generator with a well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the authors probably used that language), so you do not need to trust any detection tool: run them and compare the output with the published values.

The match was replayed independently and reviewed against the paper's text. The scripts and this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every cell it reports as reproduced equals the published value, and any published cell that does not reproduce is listed under "Not explained".

**Reading it.** A reproduced column shows that the published numbers equal a generator's output. It does not show how they got there. There can be innocent explanations, such as a placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed anonymisation. The sections above state what the paper says about the values and what is still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12295265.1/PMC12295265.1.pdf [page 17], y 'p17-fam1' | `np.random.seed(8)`, then `134.49118495371187 + -23.339931476454627 * np.random.random_sample(10)` | `rng(8)`, then `134.49118495371187 + -23.339931476454627 * rand(10, 1)` | 0–9 | 0 of 8 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **MATLAB.** `rng(seed); rand` gives the same stream as NumPy's `RandomState(seed).random_sample`;
  `rng('default')` is seed 5489. `replay.m` runs in MATLAB and in GNU Octave (Octave loads the
  MT19937 state file).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `replay.py` | regenerates all 1,000 dots with NumPy only, compares them with `figure_points.csv`, writes `compare.csv` |
| `replay.m`, `ml_stream.m`, `mt19937_seed{2,8,12}_state.txt` | the same recipe in MATLAB / GNU Octave (state files for Octave) |
| `figure_points.csv`, `figure_boxes.csv` | the dots and boxes of Figure 20 read from the PDF by `extract_points.py` |
| `table2.csv` | Table 2 transcribed |
| `compare.csv` | published, generated and difference per dot |
| `checks.py` | the supporting observations |
| `scan_pdf.py`, `screen/scan_pdf_output.txt` | the Figure 16 search |
| `make_overlays.py`, `overlays/` | draws the figure overlays (PyMuPDF, matplotlib; reads `compare.csv`, `figure_points.csv` and the PDF in `sources/`) |
| `readme_tables.py` | builds the table above from `compare.csv` |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, `replay.m` (MATLAB/Octave), and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
python make_overlays.py
octave --no-gui --quiet replay.m
cd rngdetect_replay_kit && python replay.py && octave --no-gui --quiet replay.m
```

**Funding stated** (Funding). "This research was funded by The National Natural Science Foundation of China (NSFC) Joint Fund Project, grant number U2241201."
