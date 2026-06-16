# Numerical experiments for DIRH-PPA

This repository contains the MATLAB code, numerical result tables, and figures used in the numerical experiments of the manuscript on the double inertial relaxed proximal point algorithm with Halpern anchoring.

## Contents

- `experiment1_parameter_effects/`
  - Parameter influence experiment for the proposed algorithm.
  - Main script: `run_parameter_analysis_5_1.m`.
  - Reported table data: `parameter_analysis_5_1_results.csv`.

- `experiment2_algorithm_comparison/`
  - Algorithm comparison for the TV-regularized least squares problem.
  - Main script: `tv_ppa_compare_four_alg_formal_r2024a.m`.
  - Reported table data: `tv_comparison_results.csv`.

- `experiment3_image_restoration/`
  - Image restoration experiment on the standard MATLAB `peppers.png` image.
  - Main script: `image_restoration_peppers_compare2.m`.
  - Reported table data: `image_restoration_performance_table.csv`.

## Software

The experiments were run with MATLAB R2024a. The image restoration experiment uses `peppers.png` and the `ssim` function from MATLAB's image processing functionality.

## Reproducibility

Each experiment folder is self-contained. To reproduce an experiment, open MATLAB, change the working directory to the corresponding folder, and run the main script.

Example:

```matlab
cd experiment1_parameter_effects
run_parameter_analysis_5_1
```

The scripts set their own random seeds. Small differences in CPU time are expected across machines and MATLAB sessions. The reported numerical indicators in the manuscript are stored in the result CSV files included in each experiment folder.

## Notes on step sizes

For the TV-regularized least squares experiments, `D` denotes the first-order finite difference matrix. The proposed method chooses primal-dual step sizes by

```text
sigma = 1.25 / norm(D)
tau   = 0.9999 / (sigma * norm(D)^2)
```

so that `tau * sigma * norm(D)^2 = 0.9999 < 1`.

For the image restoration experiment, the model corresponds to the special case `D = I`. The proposed method uses `sigma = 0.50` and `tau = 1.60`, so that `tau * sigma * norm(I)^2 = 0.80 < 1`.
