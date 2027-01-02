# Rows 7 and 8: selector and selector with early stop

| Dataset | Questions | Single | Router | Selector (9) | Early stop | Calls |
|:--|:--|--:|--:|--:|--:|--:|
| hotpotqa | all | 74.46 | 75.25 | 75.41 | 74.92 | 1.07 |
| newsqa | all | 59.48 | 61.41 | 63.28 | 61.43 | 1.61 |
| vimqa | all | 75.03 | 75.9 | 78.65 | 76.67 | 2.29 |
| vimqa | yes_no | 90.37 | 89.78 | 92.93 | 90.24 | 2.29 |
| vimqa | not_yes_no | 68.19 | 69.71 | 72.28 | 70.62 | 2.29 |
| viquad | all | 71.79 | 72.79 | 77.78 | 75.66 | 2.11 |

| Dataset | Questions | Difference | F1 [95% interval] |
|:--|:--|:--|:--|
| hotpotqa | all | early_stop - single | +0.46 [+0.15; +0.78] |
| hotpotqa | all | early_stop - router | -0.33 [-0.91; +0.27] |
| hotpotqa | all | early_stop - always_3 | -0.19 [-0.53; +0.16] |
| hotpotqa | all | early_stop - selector | -0.50 [-1.10; +0.11] |
| hotpotqa | all | selector - single | +0.95 [+0.27; +1.60] |
| hotpotqa | all | selector - router | +0.17 [-0.42; +0.78] |
| newsqa | all | early_stop - single | +1.95 [+1.03; +2.95] |
| newsqa | all | early_stop - router | +0.02 [-0.96; +1.09] |
| newsqa | all | early_stop - always_3 | -1.92 [-2.91; -0.94] |
| newsqa | all | early_stop - selector | -1.85 [-2.99; -0.65] |
| newsqa | all | selector - single | +3.80 [+2.47; +5.14] |
| newsqa | all | selector - router | +1.87 [+0.54; +3.23] |
| vimqa | all | early_stop - single | +1.64 [+0.53; +2.75] |
| vimqa | all | early_stop - router | +0.77 [-0.35; +1.85] |
| vimqa | all | early_stop - always_3 | -0.71 [-1.39; -0.01] |
| vimqa | all | early_stop - selector | -1.97 [-2.90; -1.06] |
| vimqa | all | selector - single | +3.62 [+2.59; +4.67] |
| vimqa | all | selector - router | +2.75 [+1.76; +3.71] |
| vimqa | yes_no | early_stop - single | -0.13 [-1.51; +1.24] |
| vimqa | yes_no | early_stop - router | +0.46 [-1.18; +2.03] |
| vimqa | yes_no | early_stop - always_3 | -0.13 [-1.11; +0.85] |
| vimqa | yes_no | early_stop - selector | -2.69 [-4.26; -1.24] |
| vimqa | yes_no | selector - single | +2.55 [+0.98; +4.13] |
| vimqa | yes_no | selector - router | +3.14 [+1.38; +4.91] |
| vimqa | not_yes_no | early_stop - single | +2.43 [+0.96; +3.96] |
| vimqa | not_yes_no | early_stop - router | +0.91 [-0.49; +2.35] |
| vimqa | not_yes_no | early_stop - always_3 | -0.96 [-1.90; -0.07] |
| vimqa | not_yes_no | early_stop - selector | -1.66 [-2.81; -0.53] |
| vimqa | not_yes_no | selector - single | +4.09 [+2.80; +5.44] |
| vimqa | not_yes_no | selector - router | +2.57 [+1.42; +3.77] |
| viquad | all | early_stop - single | +3.87 [+2.83; +5.06] |
| viquad | all | early_stop - router | +2.87 [+1.74; +4.04] |
| viquad | all | early_stop - always_3 | -0.53 [-1.05; -0.00] |
| viquad | all | early_stop - selector | -2.12 [-3.01; -1.24] |
| viquad | all | selector - single | +5.99 [+4.66; +7.38] |
| viquad | all | selector - router | +4.99 [+3.79; +6.23] |
