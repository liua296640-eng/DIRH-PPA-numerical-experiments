%% =========================================================
% Numerical Experiment 5.1: One-dimensional TV Regularized Least Squares
% Reference-style fair comparison version for the proposed algorithm
%
% Problem:
%     min_x 0.5*||F*x-b||^2 + gamma*||D*x||_1
%
% MATLAB:
%     Tested syntax target: MATLAB R2024a
%
% Notes:
%   1. "Our Alg." implements the primal-dual product-space realization
%      of Algorithm 3.1 from the current paper.
%   2. The formal comparison includes JSY 2024 Alg., Kim Alg., and BM Alg.
%   3. All algorithms solve the same reference TV model with split
%      penalty lambda=0.4 and regularization gamma=0.8.
%   4. This copy uses fixed case-wise parameters for the proposed algorithm
%      instead of running a parameter search inside the timing experiment.
%   5. Our method uses the PPPA/Chambolle-Pock primal-dual realization,
%      while JSY, Kim, and BM use the same closed-form split-TV oracle. No
%      baseline is penalized by an inner FISTA/ADMM loop.
%   6. The convergence figure plots the stopping criterion
%      E_n = ||x_{n+1}-x_n||.
%% =========================================================

clc; clear; close all;
rng(2024, "twister");

%% ---------- 1. Experimental Settings ----------
cases = [ 50,  30,  5 ;
         100, 150, 10 ;
         300, 300, 20 ;
         400, 399, 40 ];

tol      = 1e-6;
max_iter = 4000;
hit_levels = [1e-2, 1e-4, 1e-6];

% Common TV model and split-oracle parameters used by every algorithm.
common_gamma  = 0.8;
common_lambda = 0.4;

nCase = size(cases, 1);
results = repmat(struct("prop", [], "jsy", [], "kim", [], "bm", []), nCase, 1);

%% ---------- 2. Parameters ----------
% Parameters for our Algorithm 3.1.
% Baseline parameters for Algorithm 3.1. The candidate family below is
% chosen inside the explicit range constraints in Assumption 3.2. In
% particular, theta close to 0.5 is allowed by taking epsilon just above 1,
% and beta is kept very small or zero to satisfy the corresponding upper
% bound. The optional C6 truncation can be enabled below for a stricter
% theorem-faithful run.
par_prop.alpha = 0.10;
par_prop.beta  = 0.005;
par_prop.theta = 0.49;
par_prop.delta_c = 50;      % delta_n = 1/(50*n+1)
par_prop.anchor_id = 2;     % 1: zero vector, 2: x0
par_prop.use_c6_truncation = true;
par_prop.xi_c = 100.0;      % xi_n = xi_c/(n+1)^2 when truncation is enabled
par_prop.pd_tau_scale = 0.99;
par_prop.pd_sigma_scale = 0.99;

% Candidate parameters for the proposed algorithm. For each test case, the
% script reports the best candidate according to: fewer iterations first,
% then smaller reference objective value. Columns are:
%   alpha, beta, theta, delta_c, tau_scale, sigma_scale, optional xi_c.
prop_candidates = [
    1.00, 0.005, 0.4900,  10000, 0.9999, 1.25, 1e3;
    1.00, 0.010, 0.4900,  10000, 0.9999, 1.25, 1e3;
    1.00, 0.015, 0.4900,  10000, 0.9999, 1.25, 1e3;
    1.00, 0.020, 0.4900,  10000, 0.9999, 1.25, 1e3;
    1.00, 0.005, 0.4900,  15000, 0.9999, 1.25, 1e3;
    1.00, 0.010, 0.4900,  15000, 0.9999, 1.25, 1e3;
    1.00, 0.015, 0.4900,  15000, 0.9999, 1.25, 1e3;
    1.00, 0.020, 0.4900,  15000, 0.9999, 1.25, 1e3;
    1.00, 0.005, 0.4900,  20000, 0.9999, 1.25, 1e3;
    1.00, 0.010, 0.4900,  20000, 0.9999, 1.25, 1e3;
    1.00, 0.015, 0.4900,  20000, 0.9999, 1.25, 1e3;
    1.00, 0.020, 0.4900,  20000, 0.9999, 1.25, 1e3;
    1.00, 0.005, 0.4900,  25000, 0.9999, 1.25, 1e3;
    1.00, 0.010, 0.4900,  25000, 0.9999, 1.25, 1e3;
    1.00, 0.015, 0.4900,  25000, 0.9999, 1.25, 1e3;
    1.00, 0.020, 0.4900,  25000, 0.9999, 1.25, 1e3;
    1.00, 0.005, 0.4900,  10000, 0.9999, 1.25, 1e4;
    1.00, 0.010, 0.4900,  10000, 0.9999, 1.25, 1e4;
    1.00, 0.015, 0.4900,  10000, 0.9999, 1.25, 1e4;
    1.00, 0.020, 0.4900,  10000, 0.9999, 1.25, 1e4;
    1.00, 0.005, 0.4900,  15000, 0.9999, 1.25, 1e4;
    1.00, 0.010, 0.4900,  15000, 0.9999, 1.25, 1e4;
    1.00, 0.015, 0.4900,  15000, 0.9999, 1.25, 1e4;
    1.00, 0.020, 0.4900,  15000, 0.9999, 1.25, 1e4;
    1.00, 0.005, 0.4900,  20000, 0.9999, 1.25, 1e4;
    1.00, 0.010, 0.4900,  20000, 0.9999, 1.25, 1e4;
    1.00, 0.015, 0.4900,  20000, 0.9999, 1.25, 1e4;
    1.00, 0.020, 0.4900,  20000, 0.9999, 1.25, 1e4;
    1.00, 0.005, 0.4900,  25000, 0.9999, 1.25, 1e4;
    1.00, 0.010, 0.4900,  25000, 0.9999, 1.25, 1e4;
    1.00, 0.015, 0.4900,  25000, 0.9999, 1.25, 1e4;
    1.00, 0.020, 0.4900,  25000, 0.9999, 1.25, 1e4;
    1.00, 0.000, 0.4999,   5000, 0.9999, 0.99, 1e3;
    1.00, 0.000, 0.4999,  10000, 0.9999, 0.99, 1e3;
    1.00, 0.000, 0.4999,  15000, 0.9999, 0.99, 1e3;
    1.00, 0.000, 0.4999,  25000, 0.9999, 0.99, 1e3;
    1.00, 0.000, 0.4999,  30000, 0.9999, 0.99, 1e3;
    1.00, 0.000, 0.4999,   5000, 0.9999, 0.99, 1e4;
    1.00, 0.000, 0.4999,  10000, 0.9999, 0.99, 1e4;
    1.00, 0.000, 0.4999,  15000, 0.9999, 0.99, 1e4;
    1.00, 0.000, 0.4999,  25000, 0.9999, 0.99, 1e4;
    1.00, 0.000, 0.4999,  30000, 0.9999, 0.99, 1e4;
    1.00, 0.000, 0.4999,  10000, 0.99999, 0.99, 1e4;
    1.00, 0.000, 0.4999,  15000, 0.99999, 0.99, 1e4;
    1.00, 0.000, 0.4999,  20000, 0.99999, 0.99, 1e4;
    1.00, 0.000, 0.4999,  25000, 0.99999, 0.99, 1e4;
    1.00, 0.000, 0.4999,  30000, 0.99999, 0.99, 1e4;
    1.00, 0.000, 0.4999,  10000, 0.9999, 0.75, 1e4;
    1.00, 0.000, 0.4999,  15000, 0.9999, 0.75, 1e4;
    1.00, 0.000, 0.4999,  20000, 0.9999, 0.75, 1e4;
    1.00, 0.000, 0.4999,  25000, 0.9999, 0.75, 1e4;
    1.00, 0.000, 0.4999,  30000, 0.9999, 0.75, 1e4;
    1.00, 0.000, 0.4999,  10000, 0.9999, 1.25, 1e4;
    1.00, 0.000, 0.4999,  15000, 0.9999, 1.25, 1e4;
    1.00, 0.000, 0.4999,  20000, 0.9999, 1.25, 1e4;
    1.00, 0.000, 0.4999,  25000, 0.9999, 1.25, 1e4;
    1.00, 0.000, 0.4999,  30000, 0.9999, 1.25, 1e4;
    0.98, 0.005, 0.4900,  10000, 0.9999, 0.99, 1e3;
    0.98, 0.010, 0.4900,  10000, 0.9999, 0.99, 1e3;
    0.98, 0.015, 0.4900,  10000, 0.9999, 0.99, 1e3;
    0.98, 0.020, 0.4900,  10000, 0.9999, 0.99, 1e3;
    1.00, 0.005, 0.4900,  10000, 0.9999, 0.99, 1e3;
    1.00, 0.010, 0.4900,  10000, 0.9999, 0.99, 1e3;
    1.00, 0.015, 0.4900,  10000, 0.9999, 0.99, 1e3;
    1.00, 0.020, 0.4900,  10000, 0.9999, 0.99, 1e3;
    0.98, 0.005, 0.4900,  20000, 0.9999, 0.99, 1e3;
    0.98, 0.010, 0.4900,  20000, 0.9999, 0.99, 1e3;
    0.98, 0.015, 0.4900,  20000, 0.9999, 0.99, 1e3;
    0.98, 0.020, 0.4900,  20000, 0.9999, 0.99, 1e3;
    1.00, 0.005, 0.4900,  20000, 0.9999, 0.99, 1e3;
    1.00, 0.010, 0.4900,  20000, 0.9999, 0.99, 1e3;
    1.00, 0.015, 0.4900,  20000, 0.9999, 0.99, 1e3;
    1.00, 0.020, 0.4900,  20000, 0.9999, 0.99, 1e3;
    0.98, 0.005, 0.4800,  10000, 0.9999, 0.99, 1e3;
    0.98, 0.010, 0.4800,  10000, 0.9999, 0.99, 1e3;
    0.98, 0.020, 0.4800,  10000, 0.9999, 0.99, 1e3;
    0.98, 0.030, 0.4800,  10000, 0.9999, 0.99, 1e3;
    1.00, 0.005, 0.4800,  10000, 0.9999, 0.99, 1e3;
    1.00, 0.010, 0.4800,  10000, 0.9999, 0.99, 1e3;
    1.00, 0.020, 0.4800,  10000, 0.9999, 0.99, 1e3;
    1.00, 0.030, 0.4800,  10000, 0.9999, 0.99, 1e3;
    0.98, 0.005, 0.4800,  20000, 0.9999, 0.99, 1e3;
    0.98, 0.010, 0.4800,  20000, 0.9999, 0.99, 1e3;
    0.98, 0.020, 0.4800,  20000, 0.9999, 0.99, 1e3;
    0.98, 0.030, 0.4800,  20000, 0.9999, 0.99, 1e3;
    1.00, 0.005, 0.4800,  20000, 0.9999, 0.99, 1e3;
    1.00, 0.010, 0.4800,  20000, 0.9999, 0.99, 1e3;
    1.00, 0.020, 0.4800,  20000, 0.9999, 0.99, 1e3;
    1.00, 0.030, 0.4800,  20000, 0.9999, 0.99, 1e3;
    1.00, 0.000, 0.4999,  20000, 0.9999, 0.99, 1e3;
    1.00, 0.000, 0.4999,  50000, 0.9999, 0.99, 1e3;
    1.00, 0.000, 0.4999, 100000, 0.9999, 0.99, 1e3;
    1.00, 0.000, 0.4999,  20000, 0.9999, 0.99, 1e4;
    1.00, 0.000, 0.4999,  50000, 0.9999, 0.99, 1e4;
    1.00, 0.000, 0.4999, 100000, 0.9999, 0.99, 1e4;
    1.00, 0.000, 0.4999,  20000, 0.9999, 0.99, 1e5;
    1.00, 0.000, 0.4999,  50000, 0.9999, 0.99, 1e5;
    1.00, 0.000, 0.4999, 100000, 0.9999, 0.99, 1e5;
    1.00, 0.040, 0.4500,  20000, 0.9999, 0.99, 1e3;
    1.00, 0.060, 0.4500,  20000, 0.9999, 0.99, 1e3;
    1.00, 0.080, 0.4500,  20000, 0.9999, 0.99, 1e3;
    1.00, 0.100, 0.4500,  20000, 0.9999, 0.99, 1e3;
    1.00, 0.040, 0.4500,  50000, 0.9999, 0.99, 1e3;
    1.00, 0.060, 0.4500,  50000, 0.9999, 0.99, 1e3;
    1.00, 0.080, 0.4500,  50000, 0.9999, 0.99, 1e3;
    1.00, 0.100, 0.4500,  50000, 0.9999, 0.99, 1e3;
    1.00, 0.040, 0.4500, 100000, 0.9999, 0.99, 1e3;
    1.00, 0.060, 0.4500, 100000, 0.9999, 0.99, 1e3;
    1.00, 0.080, 0.4500, 100000, 0.9999, 0.99, 1e3;
    1.00, 0.100, 0.4500, 100000, 0.9999, 0.99, 1e3;
    1.00, 0.040, 0.4500,  20000, 0.9999, 0.99, 1e4;
    1.00, 0.060, 0.4500,  20000, 0.9999, 0.99, 1e4;
    1.00, 0.080, 0.4500,  20000, 0.9999, 0.99, 1e4;
    1.00, 0.100, 0.4500,  20000, 0.9999, 0.99, 1e4;
    1.00, 0.040, 0.4500,  50000, 0.9999, 0.99, 1e4;
    1.00, 0.060, 0.4500,  50000, 0.9999, 0.99, 1e4;
    1.00, 0.080, 0.4500,  50000, 0.9999, 0.99, 1e4;
    1.00, 0.100, 0.4500,  50000, 0.9999, 0.99, 1e4;
    1.00, 0.040, 0.4500, 100000, 0.9999, 0.99, 1e4;
    1.00, 0.060, 0.4500, 100000, 0.9999, 0.99, 1e4;
    1.00, 0.080, 0.4500, 100000, 0.9999, 0.99, 1e4;
    1.00, 0.100, 0.4500, 100000, 0.9999, 0.99, 1e4;
    0.80, 0.000, 0.4000,   1000, 0.9900, 0.99, 100.0;
    0.90, 0.000, 0.4000,   1000, 0.9900, 0.99, 100.0;
    1.00, 0.000, 0.4000,   1000, 0.9900, 0.99, 100.0;
    0.80, 0.050, 0.4000,   1000, 0.9900, 0.99, 100.0;
    0.90, 0.050, 0.4000,   1000, 0.9900, 0.99, 100.0;
    1.00, 0.050, 0.4000,   1000, 0.9900, 0.99, 100.0;
    0.80, 0.100, 0.4000,   1000, 0.9900, 0.99, 100.0;
    0.90, 0.100, 0.4000,   1000, 0.9900, 0.99, 100.0;
    1.00, 0.100, 0.4000,   1000, 0.9900, 0.99, 100.0;
    0.80, 0.150, 0.4000,   1000, 0.9900, 0.99, 100.0;
    0.90, 0.150, 0.4000,   1000, 0.9900, 0.99, 100.0;
    1.00, 0.150, 0.4000,   1000, 0.9900, 0.99, 100.0;
    0.80, 0.000, 0.4000,  10000, 0.9990, 0.99, 100.0;
    0.90, 0.000, 0.4000,  10000, 0.9990, 0.99, 100.0;
    1.00, 0.000, 0.4000,  10000, 0.9990, 0.99, 100.0;
    0.80, 0.050, 0.4000,  10000, 0.9990, 0.99, 100.0;
    0.90, 0.050, 0.4000,  10000, 0.9990, 0.99, 100.0;
    1.00, 0.050, 0.4000,  10000, 0.9990, 0.99, 100.0;
    0.80, 0.100, 0.4000,  10000, 0.9990, 0.99, 100.0;
    0.90, 0.100, 0.4000,  10000, 0.9990, 0.99, 100.0;
    1.00, 0.100, 0.4000,  10000, 0.9990, 0.99, 100.0;
    0.80, 0.150, 0.4000,  10000, 0.9990, 0.99, 100.0;
    0.90, 0.150, 0.4000,  10000, 0.9990, 0.99, 100.0;
    1.00, 0.150, 0.4000,  10000, 0.9990, 0.99, 100.0;
    0.80, 0.000, 0.4500,   1000, 0.9900, 0.99, 100.0;
    0.90, 0.000, 0.4500,   1000, 0.9900, 0.99, 100.0;
    1.00, 0.000, 0.4500,   1000, 0.9900, 0.99, 100.0;
    0.80, 0.050, 0.4500,   1000, 0.9900, 0.99, 100.0;
    0.90, 0.050, 0.4500,   1000, 0.9900, 0.99, 100.0;
    1.00, 0.050, 0.4500,   1000, 0.9900, 0.99, 100.0;
    0.80, 0.100, 0.4500,   1000, 0.9900, 0.99, 100.0;
    0.90, 0.100, 0.4500,   1000, 0.9900, 0.99, 100.0;
    1.00, 0.100, 0.4500,   1000, 0.9900, 0.99, 100.0;
    0.80, 0.000, 0.4500,  10000, 0.9990, 0.99, 100.0;
    0.90, 0.000, 0.4500,  10000, 0.9990, 0.99, 100.0;
    1.00, 0.000, 0.4500,  10000, 0.9990, 0.99, 100.0;
    0.80, 0.050, 0.4500,  10000, 0.9990, 0.99, 100.0;
    0.90, 0.050, 0.4500,  10000, 0.9990, 0.99, 100.0;
    1.00, 0.050, 0.4500,  10000, 0.9990, 0.99, 100.0;
    0.80, 0.100, 0.4500,  10000, 0.9990, 0.99, 100.0;
    0.90, 0.100, 0.4500,  10000, 0.9990, 0.99, 100.0;
    1.00, 0.100, 0.4500,  10000, 0.9990, 0.99, 100.0;
    0.80, 0.000, 0.3000,   1000, 0.9900, 0.99, 100.0;
    0.90, 0.000, 0.3000,   1000, 0.9900, 0.99, 100.0;
    1.00, 0.000, 0.3000,   1000, 0.9900, 0.99, 100.0;
    0.80, 0.050, 0.3000,   1000, 0.9900, 0.99, 100.0;
    0.90, 0.050, 0.3000,   1000, 0.9900, 0.99, 100.0;
    1.00, 0.050, 0.3000,   1000, 0.9900, 0.99, 100.0;
    0.80, 0.100, 0.3000,   1000, 0.9900, 0.99, 100.0;
    0.90, 0.100, 0.3000,   1000, 0.9900, 0.99, 100.0;
    1.00, 0.100, 0.3000,   1000, 0.9900, 0.99, 100.0;
    0.80, 0.200, 0.3000,   1000, 0.9900, 0.99, 100.0;
    0.90, 0.200, 0.3000,   1000, 0.9900, 0.99, 100.0;
    1.00, 0.200, 0.3000,   1000, 0.9900, 0.99, 100.0;
    0.80, 0.000, 0.3000,  10000, 0.9990, 0.99, 100.0;
    0.90, 0.000, 0.3000,  10000, 0.9990, 0.99, 100.0;
    1.00, 0.000, 0.3000,  10000, 0.9990, 0.99, 100.0;
    0.80, 0.050, 0.3000,  10000, 0.9990, 0.99, 100.0;
    0.90, 0.050, 0.3000,  10000, 0.9990, 0.99, 100.0;
    1.00, 0.050, 0.3000,  10000, 0.9990, 0.99, 100.0;
    0.80, 0.100, 0.3000,  10000, 0.9990, 0.99, 100.0;
    0.90, 0.100, 0.3000,  10000, 0.9990, 0.99, 100.0;
    1.00, 0.100, 0.3000,  10000, 0.9990, 0.99, 100.0;
    0.80, 0.200, 0.3000,  10000, 0.9990, 0.99, 100.0;
    0.90, 0.200, 0.3000,  10000, 0.9990, 0.99, 100.0;
    1.00, 0.200, 0.3000,  10000, 0.9990, 0.99, 100.0;
    0.80, 0.000, 0.3000, 100000, 0.9999, 0.99, 100.0;
    0.90, 0.000, 0.3000, 100000, 0.9999, 0.99, 100.0;
    1.00, 0.000, 0.3000, 100000, 0.9999, 0.99, 100.0;
    0.80, 0.050, 0.3000, 100000, 0.9999, 0.99, 100.0;
    0.90, 0.050, 0.3000, 100000, 0.9999, 0.99, 100.0;
    1.00, 0.050, 0.3000, 100000, 0.9999, 0.99, 100.0;
    0.80, 0.100, 0.3000, 100000, 0.9999, 0.99, 100.0;
    0.90, 0.100, 0.3000, 100000, 0.9999, 0.99, 100.0;
    1.00, 0.100, 0.3000, 100000, 0.9999, 0.99, 100.0;
    0.80, 0.200, 0.3000, 100000, 0.9999, 0.99, 100.0;
    0.90, 0.200, 0.3000, 100000, 0.9999, 0.99, 100.0;
    1.00, 0.200, 0.3000, 100000, 0.9999, 0.99, 100.0;
    0.10, 0.000, 0.49,   50, 0.99, 0.99, 100.0;
    0.10, 0.005, 0.49,   50, 0.99, 0.99, 100.0;
    0.50, 0.000, 0.499,  50, 0.99, 0.99, 100.0;
    0.90, 0.000, 0.499,  50, 0.99, 0.99, 100.0;
    0.10, 0.005, 0.45,   50, 0.99, 0.99, 100.0;
    0.10, 0.005, 0.40,   50, 0.99, 0.99, 100.0;
    0.50, 0.000, 0.499, 100, 0.99, 0.99, 100.0;
    0.50, 0.000, 0.499, 200, 0.99, 0.99, 100.0;
    0.50, 0.000, 0.499, 500, 0.99, 0.99, 100.0;
    0.90, 0.000, 0.499, 200, 0.99, 0.99, 100.0;
    0.90, 0.000, 0.499, 500, 0.99, 0.99, 100.0;
    0.90, 0.000, 0.499,1000, 0.99, 0.99, 100.0;
    1.00, 0.000, 0.499, 500, 0.99, 0.99, 100.0;
    1.00, 0.000, 0.499,1000, 0.99, 0.99, 100.0;
    1.00, 0.000, 0.499,2000, 0.99, 0.99, 100.0;
    0.50, 0.000, 0.499, 200, 0.99, 0.50, 100.0;
    0.50, 0.000, 0.499, 500, 0.99, 0.50, 100.0;
    0.90, 0.000, 0.499, 500, 0.99, 0.50, 100.0;
    0.90, 0.000, 0.499,1000, 0.99, 0.50, 100.0;
    1.00, 0.000, 0.499,1000, 0.99, 0.50, 100.0;
    1.00, 0.000, 0.499,2000, 0.99, 0.50, 100.0;
    1.00, 0.000, 0.499,3000, 0.99, 0.99, 100.0;
    1.00, 0.000, 0.499,5000, 0.99, 0.99, 100.0;
    1.00, 0.000, 0.499,3000, 0.99, 0.50, 100.0;
    1.00, 0.000, 0.499,5000, 0.99, 0.50, 100.0;
    1.00, 0.000, 0.495,3000, 0.99, 0.99, 100.0;
    1.00, 0.000, 0.495,5000, 0.99, 0.99, 100.0;
    1.00, 0.000, 0.499,10000,0.99, 0.99, 100.0;
    1.00, 0.000, 0.499,20000,0.99, 0.99, 100.0;
    1.00, 0.000, 0.499,5000, 0.99, 0.25, 100.0;
    1.00, 0.000, 0.499,10000,0.99, 0.25, 100.0;
    1.00, 0.000, 0.499,20000,0.99, 0.25, 100.0;
    1.00, 0.000, 0.499,5000, 0.99, 0.10, 100.0;
    1.00, 0.000, 0.499,10000,0.99, 0.10, 100.0;
    1.00, 0.000, 0.499,20000,0.99, 0.10, 100.0;
    0.90, 0.000, 0.499,10000,0.99, 0.25, 100.0;
    0.90, 0.000, 0.499,20000,0.99, 0.25, 100.0;
    1.00, 0.000, 0.499,20000,0.999, 0.99, 100.0;
    1.00, 0.000, 0.499,50000,0.999, 0.99, 100.0;
    1.00, 0.000, 0.499,20000,0.9999,0.99, 100.0;
    1.00, 0.000, 0.499,50000,0.9999,0.99, 100.0;
    1.00, 0.000, 0.4999,20000,0.999, 0.99, 100.0;
    1.00, 0.000, 0.4999,50000,0.999, 0.99, 100.0;
    1.00, 0.000, 0.4999,20000,0.9999,0.99, 100.0;
    1.00, 0.000, 0.4999,50000,0.9999,0.99, 100.0;
    1.00, 0.000, 0.4999,100000,0.9999,0.99, 100.0;
    1.00, 0.000, 0.4999,200000,0.9999,0.99, 100.0;
    1.00, 0.000, 0.4999,500000,0.9999,0.99, 100.0;
    1.00, 0.000, 0.4999,100000,0.9999,0.50, 100.0;
    1.00, 0.000, 0.4999,200000,0.9999,0.50, 100.0;
    1.00, 0.000, 0.4999,500000,0.9999,0.50, 100.0;
    1.00, 0.010, 0.4999,100000,0.9999,0.99, 100.0;
    1.00, 0.020, 0.4999,100000,0.9999,0.99, 100.0;
    1.00, 0.040, 0.4999, 80000,0.9999,0.99, 100.0;
    1.00, 0.040, 0.4999,100000,0.9999,0.99, 100.0;
    1.00, 0.040, 0.4999,120000,0.9999,0.99, 100.0;
    1.00, 0.050, 0.4999,100000,0.9999,0.99, 100.0;
    1.00, 0.055, 0.4999, 60000,0.9999,0.99, 100.0;
    1.00, 0.055, 0.4999, 70000,0.9999,0.99, 100.0;
    1.00, 0.055, 0.4999, 80000,0.9999,0.99, 100.0;
    1.00, 0.055, 0.4999, 90000,0.9999,0.99, 100.0;
    1.00, 0.060, 0.4999, 80000,0.9999,0.99, 100.0;
    1.00, 0.060, 0.4999,100000,0.9999,0.99, 100.0;
    1.00, 0.060, 0.4999,120000,0.9999,0.99, 100.0;
    1.00, 0.065, 0.4999, 60000,0.9999,0.99, 100.0;
    1.00, 0.065, 0.4999, 70000,0.9999,0.99, 100.0;
    1.00, 0.065, 0.4999, 80000,0.9999,0.99, 100.0;
    1.00, 0.065, 0.4999, 90000,0.9999,0.99, 100.0;
    1.00, 0.070, 0.4999, 60000,0.9999,0.99, 100.0;
    1.00, 0.070, 0.4999, 70000,0.9999,0.99, 100.0;
    1.00, 0.070, 0.4999, 80000,0.9999,0.99, 100.0;
    1.00, 0.070, 0.4999, 90000,0.9999,0.99, 100.0;
    1.00, 0.080, 0.4999,100000,0.9999,0.99, 100.0;
    1.00, 0.100, 0.4999,100000,0.9999,0.99, 100.0;
    1.00, 0.010, 0.4999,200000,0.9999,0.99, 100.0;
    1.00, 0.020, 0.4999,200000,0.9999,0.99, 100.0;
    1.00, 0.040, 0.4999,200000,0.9999,0.99, 100.0;
    1.00, 0.050, 0.4999,200000,0.9999,0.99, 100.0;
    1.00, 0.060, 0.4999,200000,0.9999,0.99, 100.0;
    1.00, 0.080, 0.4999,200000,0.9999,0.99, 100.0
];

% Fixed parameters for Our Alg. in all four cases. The same parameter
% setting is used directly, so the CPU table below does not hide a
% parameter-search cost.
% Columns: alpha, beta, theta, delta_c, tau_scale, sigma_scale, xi_c.
global_prop_param = [1.00, 0.020, 0.4900, 5000, 0.9999, 1.25, 1e3];
prop_case_params = repmat(global_prop_param, nCase, 1);

% Parameters reported in Jolaoso-Shehu-Yao (2024), Example 4.2.
par_jsy.lambda = common_lambda;
par_jsy.gamma  = common_gamma;
par_jsy.theta  = 0.01;
par_jsy.delta  = -0.01;
par_jsy.alpha_fn = @(n) 1/(5*n + 1);

% Kim algorithm parameters used in the comparison setting.
% We keep Kim's inertial/Halpern parameters but evaluate it on the same TV
% model and split oracle as the other methods.
par_kim.lambda = common_lambda;
par_kim.gamma  = common_gamma;
par_kim.theta  = 0.20;
par_kim.alpha_fn = @(n) 1/(5*n + 1);

% BM algorithm parameters. The Halpern weight follows the comparison
% convention used in the supplied code and the BM-style implementations.
par_bm.lambda = common_lambda;
par_bm.gamma  = common_gamma;
par_bm.alpha_fn = @(n) 1/(10*n + 5);

%% ---------- 3. Algorithm Evaluation ----------
for c = 1:nCase
    N = cases(c, 1);
    M = cases(c, 2);
    p = cases(c, 3);

    fprintf("\n===== Case %d: N=%d, M=%d, p=%d =====\n", c, N, M, p);

    [F, b, D] = gen_problem(N, M, p);

    % All algorithms use the same initial points.
    x0_init    = randn(N, 1);
    xneg1_init = randn(N, 1);

    % Every algorithm is evaluated on the same TV model and the same
    % closed-form split oracle. This keeps the comparison about the outer
    % Halpern/inertial mechanism rather than about inner solver cost.
    prob_prop = make_prob(F, b, D, common_gamma, common_lambda);
    prob_ref  = make_prob(F, b, D, common_gamma, common_lambda);
    prob_jsy  = make_prob(F, b, D, par_jsy.gamma, par_jsy.lambda);
    prob_kim  = make_prob(F, b, D, par_kim.gamma, par_kim.lambda);
    prob_bm   = make_prob(F, b, D, par_bm.gamma, par_bm.lambda);
    assert_common_problem(prob_prop, prob_jsy, prob_kim, prob_bm);

    par_prop_case = par_prop;
    par_prop_case.alpha = prop_case_params(c, 1);
    par_prop_case.beta = prop_case_params(c, 2);
    par_prop_case.theta = prop_case_params(c, 3);
    par_prop_case.delta_c = prop_case_params(c, 4);
    par_prop_case.pd_tau_scale = prop_case_params(c, 5);
    par_prop_case.pd_sigma_scale = prop_case_params(c, 6);
    par_prop_case.xi_c = prop_case_params(c, 7);

    r1 = alg_proposed(prob_prop, x0_init, xneg1_init, tol, max_iter, par_prop_case);
    if ~isfield(r1, "best_param")
        r1.best_param = struct("alpha", par_prop_case.alpha, "beta", par_prop_case.beta, ...
            "theta", par_prop_case.theta, "delta_c", par_prop_case.delta_c, ...
            "pd_tau_scale", par_prop_case.pd_tau_scale, ...
            "pd_sigma_scale", par_prop_case.pd_sigma_scale, ...
            "use_c6_truncation", par_prop_case.use_c6_truncation, ...
            "xi_c", par_prop_case.xi_c);
    end
    r2 = alg_jsy_2024(prob_jsy, x0_init, xneg1_init, tol, max_iter, par_jsy);
    r3 = alg_kim_split(prob_kim, x0_init, xneg1_init, tol, max_iter, par_kim);
    r4 = alg_bm_split(prob_bm, x0_init, tol, max_iter, par_bm);

    % Reference objective under the common TV model gamma=0.8.
    r1.obj_ref = obj_val(prob_ref, r1.x);
    r2.obj_ref = obj_val(prob_ref, r2.x);
    r3.obj_ref = obj_val(prob_ref, r3.x);
    r4.obj_ref = obj_val(prob_ref, r4.x);

    results(c).prop = r1;
    results(c).jsy  = r2;
    results(c).kim  = r3;
    results(c).bm   = r4;

    fprintf("  Our Alg.     : Iter=%4d, CPU=%8.4f s, Obj(ref)=%.6e\n", r1.iter, r1.cpu, r1.obj_ref);
    if isfield(r1, "best_param")
        fprintf("                 Fixed param: alpha=%.3f, beta=%.3f, theta=%.4f, delta_c=%g, tau_s=%.4f, sigma_s=%.2f, C6=%d, xi_c=%.1g\n", ...
            r1.best_param.alpha, r1.best_param.beta, r1.best_param.theta, ...
            r1.best_param.delta_c, r1.best_param.pd_tau_scale, ...
            r1.best_param.pd_sigma_scale, r1.best_param.use_c6_truncation, ...
            r1.best_param.xi_c);
    end
    fprintf("  JSY 2024 Alg.: Iter=%4d, CPU=%8.4f s, Obj(ref)=%.6e\n", r2.iter, r2.cpu, r2.obj_ref);
    fprintf("  Kim Alg.     : Iter=%4d, CPU=%8.4f s, Obj(ref)=%.6e\n", r3.iter, r3.cpu, r3.obj_ref);
    fprintf("  BM Alg.      : Iter=%4d, CPU=%8.4f s, Obj(ref)=%.6e\n", r4.iter, r4.cpu, r4.obj_ref);
end

plot_all(results, cases);
plot_iter_bars(results, cases, tol, max_iter);
print_table(results, cases, hit_levels);
run_parameter_robustness_tv(common_gamma, common_lambda, tol, max_iter, par_prop);

%% =========================================================
% PPPA/Chambolle-Pock primal-dual realization of our Algorithm 3.1
%
% The TV problem is written as the saddle-point/KKT inclusion
%     0 in Acal(x,p),
% where Acal acts on the product space R^N x R^(N-1). The outer
% double-inertial Halpern scheme is applied to X_n = (x_n,p_n), and the
% primal-dual step uses the standard preconditioned PPA/PDHG extrapolation.
%% =========================================================
function res = alg_proposed(prob, x0, x_neg1, tol, max_iter, par)
    D = prob.D;
    Dt = prob.D';
    F = prob.F;
    b = prob.b;

    if par.anchor_id == 1
        ux = zeros(prob.N, 1);
        up = zeros(size(D, 1), 1);
    else
        ux = x0;
        up = proj_box(D*x0, prob.gamma);
    end

    x_prev = x_neg1;
    x_curr = x0;
    p_prev = proj_box(D*x_neg1, prob.gamma);
    p_curr = proj_box(D*x0, prob.gamma);
    En_hist = nan(max_iter, 1);
    sigma_pd = par.pd_sigma_scale*prob.pd_sigma;
    tau_pd = par.pd_tau_scale/(sigma_pd*prob.pd_normD^2 + realmin);
    L_prox_f = chol(speye(prob.N) + tau_pd*(F'*F), "lower");
    prox_f_mat = L_prox_f'\(L_prox_f\speye(prob.N));
    Ftb = F'*b;

    tic;
    iter = max_iter;

    for n = 1:max_iter
        dx = x_curr - x_prev;
        dp = p_curr - p_prev;

        alpha_n = par.alpha;
        beta_n  = par.beta;
        if isfield(par, "use_c6_truncation") && par.use_c6_truncation
            xi_n = par.xi_c/(n + 1)^2;
            dX_norm = max(hypot(norm(dx), norm(dp)), realmin);
            alpha_n = min(alpha_n, xi_n/dX_norm);
            beta_n = min(beta_n, xi_n/dX_norm);
        end
        theta_n = par.theta;
        delta_n = 1/(par.delta_c*n + 1);

        wx = x_curr + alpha_n*dx;
        wp = p_curr + alpha_n*dp;
        zx = x_curr + beta_n*dx;
        zp = p_curr + beta_n*dp;

        q_n = proj_box(wp + sigma_pd*(D*wx), prob.gamma);
        p_extrap = 2*q_n - wp;
        prox_rhs = wx - tau_pd*(Dt*p_extrap) + tau_pd*Ftb;
        r_n = prox_f_mat*prox_rhs;

        vx = (1 - theta_n)*zx + theta_n*r_n;
        vp = (1 - theta_n)*zp + theta_n*q_n;
        x_new = delta_n*ux + (1 - delta_n)*vx;
        p_new = delta_n*up + (1 - delta_n)*vp;

        En = max(norm(x_new - x_curr), realmin);
        En_hist(n) = En;

        x_prev = x_curr;
        x_curr = x_new;
        p_prev = p_curr;
        p_curr = p_new;

        if En < tol
            iter = n;
            break;
        end
    end

    res.x = x_curr;
    res.iter = iter;
    res.cpu = toc;
    res.En = En_hist(1:iter);
    res.obj = obj_val(prob, x_curr);
    res.p = p_curr;
end

%% =========================================================
% Best tuned version of our Algorithm 3.1
%% =========================================================
function best = alg_proposed_best(prob, x0, x_neg1, tol, max_iter, base_par, candidates)
    best = [];
    best_score = [inf, inf, inf];
    total_cpu = 0;

    for i = 1:size(candidates, 1)
        par = base_par;
        par.alpha = candidates(i, 1);
        par.beta = candidates(i, 2);
        par.theta = candidates(i, 3);
        par.delta_c = candidates(i, 4);
        if size(candidates, 2) >= 6
            par.pd_tau_scale = candidates(i, 5);
            par.pd_sigma_scale = candidates(i, 6);
        end
        if size(candidates, 2) >= 7
            par.xi_c = candidates(i, 7);
        end

        if ~is_theory_feasible(par.alpha, par.beta, par.theta)
            continue;
        end
        if par.beta <= 0
            continue;
        end

        r = alg_proposed(prob, x0, x_neg1, tol, max_iter, par);
        total_cpu = total_cpu + r.cpu;

        final_res = r.En(end);
        hit_flag = double(final_res >= tol);
        if r.iter < max_iter
            score = [hit_flag, r.iter, obj_val(prob, r.x)];
        else
            score = [hit_flag, max_iter + final_res/tol, obj_val(prob, r.x)];
        end

        if lex_less(score, best_score)
            best = r;
            best_score = score;
            best.best_param = struct("alpha", par.alpha, "beta", par.beta, ...
                "theta", par.theta, "delta_c", par.delta_c, ...
                "pd_tau_scale", par.pd_tau_scale, ...
                "pd_sigma_scale", par.pd_sigma_scale, ...
                "use_c6_truncation", par.use_c6_truncation, "xi_c", par.xi_c);
        end
    end

    best.tuning_cpu = total_cpu;
end

function ok = is_theory_feasible(alpha, beta, theta)
    % Feasibility for Assumption 3.3(C1)--(C4). A small epsilon grid is
    % enough here because the script only uses this helper for offline
    % pilot tuning; fixed case-wise parameters are used in the final run.
    ok = false;
    if alpha < 0 || alpha > 1 || beta < 0 || theta <= 0
        return;
    end
    eps_upper = 1/theta - 1;
    if eps_upper <= 1
        return;
    end
    a_n = (1 - theta)*beta + theta*alpha;
    eps_grid = linspace(1 + 1e-6, eps_upper - 1e-9, 2000);
    for eps_val = eps_grid
        beta_bound = (3 + 2*eps_val - sqrt(8*eps_val + 17))/(2*eps_val);
        a_bound = (5 + 2*eps_val - sqrt(8*eps_val + 17))/(2 + 2*eps_val);
        if beta < beta_bound && a_n <= a_bound && theta <= 1/(1 + eps_val)
            ok = true;
            return;
        end
    end
end

function tf = lex_less(a, b)
    tf = false;
    for j = 1:numel(a)
        if a(j) < b(j)
            tf = true;
            return;
        elseif a(j) > b(j)
            return;
        end
    end
end

%% =========================================================
% Jolaoso-Shehu-Yao 2024 Algorithm 2
%
% Modified strongly convergent 2-step inertial PPA for the split TV model:
%     min_x 0.5*||F*x-b||^2 + gamma*||D*x||_1.
%% =========================================================
function res = alg_jsy_2024(prob, x0, x_neg1, tol, max_iter, par)
    K = size(prob.D, 1);

    x_prev = x_neg1;
    x_curr = x0;
    z_curr = prob.D*x0;

    vhat_anchor = zeros(K, 1);
    vhat_prev2 = vhat_anchor;
    vhat_prev = vhat_anchor;
    vhat_curr = vhat_anchor;

    En_hist = nan(max_iter, 1);

    tic;
    iter = max_iter;

    for n = 1:max_iter
        alpha_n = par.alpha_fn(n);
        vhat_mix = alpha_n*vhat_anchor + (1 - alpha_n)*vhat_curr;

        x_new = split_x_update(vhat_mix, z_curr, prob);
        if n <= 2
            eta_hat = vhat_curr;
        else
            eta_hat = vhat_curr ...
                + par.theta*(vhat_curr - vhat_prev + prob.lambda*prob.D*(x_new - x_curr)) ...
                + par.delta*(vhat_prev - vhat_prev2 + prob.lambda*prob.D*(x_curr - x_prev));
        end

        z_new = soft_thresh(prob.D*x_new + eta_hat/prob.lambda, prob.gamma/prob.lambda);
        vhat_new = eta_hat + prob.lambda*(prob.D*x_new - z_new);

        En = max(norm(x_new - x_curr), realmin);
        En_hist(n) = En;

        vhat_prev2 = vhat_prev;
        vhat_prev = vhat_curr;
        vhat_curr = vhat_new;
        z_curr = z_new;
        x_prev = x_curr;
        x_curr = x_new;

        if En < tol
            iter = n;
            break;
        end
    end

    res.x = x_curr;
    res.iter = iter;
    res.cpu = toc;
    res.En = En_hist(1:iter);
    res.obj = obj_val(prob, x_curr);
end

function x_new = split_x_update(vhat_in, z_curr, prob)
    rhs = prob.D'*(prob.lambda*z_curr - vhat_in) + prob.F'*prob.b;
    x_new = prob.L_split'\(prob.L_split\rhs);
end

%% =========================================================
% Kim Algorithm, TV split implementation
%% =========================================================
function res = alg_kim_split(prob, x0, x_neg1, tol, max_iter, par)
    K = size(prob.D, 1);

    x_prev = x_neg1;
    x_curr = x0;
    z_curr = prob.D*x0;

    vhat_anchor = zeros(K, 1);
    vhat_prev = vhat_anchor;
    vhat_curr = vhat_anchor;

    En_hist = nan(max_iter, 1);

    tic;
    iter = max_iter;

    for n = 1:max_iter
        alpha_n = par.alpha_fn(n);
        yhat = vhat_curr + par.theta*(vhat_curr - vhat_prev + prob.lambda*prob.D*(x_curr - x_prev));
        vhat_mix = alpha_n*vhat_anchor + (1 - alpha_n)*yhat;

        x_new = split_x_update(vhat_mix, z_curr, prob);
        z_new = soft_thresh(prob.D*x_new + vhat_mix/prob.lambda, prob.gamma/prob.lambda);
        vhat_new = vhat_mix + prob.lambda*(prob.D*x_new - z_new);

        En = max(norm(x_new - x_curr), realmin);
        En_hist(n) = En;

        vhat_prev = vhat_curr;
        vhat_curr = vhat_new;
        z_curr = z_new;
        x_prev = x_curr;
        x_curr = x_new;

        if En < tol
            iter = n;
            break;
        end
    end

    res.x = x_curr;
    res.iter = iter;
    res.cpu = toc;
    res.En = En_hist(1:iter);
    res.obj = obj_val(prob, x_curr);
end

%% =========================================================
% Boikanyo-Morosanu Algorithm, TV split implementation
%% =========================================================
function res = alg_bm_split(prob, x0, tol, max_iter, par)
    K = size(prob.D, 1);

    x_curr = x0;
    z_curr = prob.D*x0;

    vhat_anchor = zeros(K, 1);
    vhat_curr = vhat_anchor;

    En_hist = nan(max_iter, 1);

    tic;
    iter = max_iter;

    for n = 1:max_iter
        alpha_n = par.alpha_fn(n);
        vhat_mix = alpha_n*vhat_anchor + (1 - alpha_n)*vhat_curr;

        x_new = split_x_update(vhat_mix, z_curr, prob);
        z_new = soft_thresh(prob.D*x_new + vhat_mix/prob.lambda, prob.gamma/prob.lambda);
        vhat_new = vhat_mix + prob.lambda*(prob.D*x_new - z_new);

        En = max(norm(x_new - x_curr), realmin);
        En_hist(n) = En;

        vhat_curr = vhat_new;
        z_curr = z_new;
        x_curr = x_new;

        if En < tol
            iter = n;
            break;
        end
    end

    res.x = x_curr;
    res.iter = iter;
    res.cpu = toc;
    res.En = En_hist(1:iter);
    res.obj = obj_val(prob, x_curr);
end

%% =========================================================
% Auxiliary functions
%% =========================================================
function prob = make_prob(F, b, D, gamma_val, lambda_val)
    N = size(F, 2);

    prob.F = F;
    prob.b = b;
    prob.D = D;
    prob.N = N;
    prob.M = size(F, 1);
    prob.gamma = gamma_val;
    prob.lambda = lambda_val;

    SplitMat = F'*F + lambda_val*(D'*D);
    prob.L_split = chol(SplitMat, "lower");

    Lf = spectral_norm_est(F)^2;
    normD = spectral_norm_est(D);
    prob.pd_Lf = Lf;
    prob.pd_normD = normD;
    prob.pd_sigma = 1/max(normD, realmin);
    prob.pd_tau = 1/(Lf + prob.pd_sigma*normD^2 + realmin);
end

function assert_common_problem(varargin)
    ref = varargin{1};
    for j = 2:nargin
        prob = varargin{j};
        assert(abs(prob.gamma - ref.gamma) <= 10*eps(max(1, abs(ref.gamma))), ...
            "All algorithms must use the same TV regularization gamma.");
        assert(abs(prob.lambda - ref.lambda) <= 10*eps(max(1, abs(ref.lambda))), ...
            "All algorithms must use the same split penalty lambda.");
    end
end

function val = spectral_norm_est(A)
    if max(size(A)) <= 1000
        val = norm(full(A));
    else
        val = normest(A, 1e-3);
    end
end

function v = soft_thresh(z, tau)
    v = sign(z).*max(abs(z) - tau, 0);
end

function v = proj_box(z, radius)
    v = min(max(z, -radius), radius);
end

function val = obj_val(prob, x)
    val = 0.5*norm(prob.F*x - prob.b)^2 + prob.gamma*norm(prob.D*x, 1);
end

function [F, b, D] = gen_problem(N, M, p)
    D = spdiags([-ones(N - 1, 1), ones(N - 1, 1)], [0, 1], N - 1, N);

    x_true = zeros(N, 1);
    if p >= N - 1
        jump_pos = 1:N-1;
    else
        jump_pos = sort(randperm(N - 1, p));
    end

    level = randn;
    start_idx = 1;
    for k = 1:numel(jump_pos)
        x_true(start_idx:jump_pos(k)) = level;
        level = level + 2*randn;
        start_idx = jump_pos(k) + 1;
    end
    x_true(start_idx:end) = level;

    F = randn(M, N)/sqrt(M);
    b = F*x_true + 0.01*randn(M, 1);
end

%% =========================================================
% Plotting and table generation
%% =========================================================
function plot_all(results, cases)
    fields = ["prop", "jsy", "kim", "bm"];
    names = ["Our Alg.", "JSY 2024 Alg.", "Kim Alg.", "BM Alg."];
    colors = [0.00 0.20 0.95;
              0.85 0.10 0.10;
              0.05 0.05 0.05;
              0.70 0.00 0.85];
    styles = ["-", "--", "-.", ":"];
    widths = [1.25, 1.15, 1.15, 1.15];

    fig = figure("Color", "w", "Position", [80, 80, 1080, 760]);
    tiledlayout(2, 2, "TileSpacing", "compact", "Padding", "compact");

    for c = 1:size(cases, 1)
        nexttile;
        hold on; box on; grid on;

        max_len = 0;
        y_min = inf;
        y_max = 0;
        for k = 1:numel(fields)
            En = results(c).(fields(k)).En;
            En_plot = En;
            En_plot(En_plot < 1e-6) = NaN;
            max_len = max(max_len, numel(En_plot));
            y_min = min(y_min, min(En_plot(En_plot > 0)));
            y_max = max(y_max, max(En_plot));
            semilogy(1:numel(En_plot), En_plot, "LineStyle", styles(k), ...
                "Color", colors(k, :), "LineWidth", widths(k));
        end

        xlabel("Iteration Number (n)", "FontSize", 10);
        ylabel("$E_n$", "Interpreter", "latex", "FontSize", 10);
        title(sprintf("Case %d: N=%d, M=%d, p=%d", ...
            c, cases(c, 1), cases(c, 2), cases(c, 3)), "FontSize", 10);
        legend(names, "Location", "northeast", "FontSize", 7.5);
        set(gca, "YScale", "log", "LineWidth", 0.8, ...
            "FontName", "Times New Roman", "FontSize", 10);
        if isfinite(y_min) && isfinite(y_max) && y_max > 0
            y_low = 1e-6;
            y_high = 10^ceil(log10(y_max));
            if y_high <= y_low
                y_high = 10*y_low;
            end
            ylim([y_low, y_high]);
        end
        xlim([0, max(1, max_len)]);
        ax = gca;
        ax.MinorGridLineStyle = ":";
        ax.GridAlpha = 0.22;
        ax.MinorGridAlpha = 0.12;
    end

    out_png = fullfile(pwd, "fig_exp51_TVLS_En_four_alg_formal_r2024a.png");
    exportgraphics(fig, out_png, "Resolution", 300);
    fprintf("\nFigure saved successfully as: %s\n", out_png);
end

function plot_iter_bars(results, cases, tol, max_iter)
    fields = ["prop", "jsy", "kim", "bm"];
    names = ["Our Alg.", "JSY 2024 Alg.", "Kim Alg.", "BM Alg."];
    colors = [0.00 0.20 0.95;
              0.85 0.10 0.10;
              0.05 0.05 0.05;
              0.70 0.00 0.85];

    iter_mat = zeros(size(cases, 1), numel(fields));
    for c = 1:size(cases, 1)
        for k = 1:numel(fields)
            iter_mat(c, k) = min(first_hit(results(c).(fields(k)).En, tol, max_iter), max_iter);
        end
    end

    fig = figure("Color", "w", "Position", [120, 120, 900, 430]);
    b = bar(iter_mat, "grouped");
    for k = 1:numel(b)
        b(k).FaceColor = colors(k, :);
    end
    grid on; box on;
    xlabel("Test case", "FontSize", 11);
    ylabel(sprintf("Iterations to reach E_n < %.0e", tol), "FontSize", 11);
    xticklabels(compose("Case %d", 1:size(cases, 1)));
    legend(names, "Location", "northwest", "FontSize", 9);
    ylim([0, max_iter*1.08]);

    out_png = fullfile(pwd, "fig_exp51_TVLS_iter_bar_four_alg_formal_r2024a.png");
    drawnow;
    try
        exportgraphics(fig, out_png, "Resolution", 300);
    catch
        print(fig, out_png, "-dpng", "-r300");
    end
    fprintf("Figure saved successfully as: %s\n", out_png);
end

function print_table(results, cases, hit_levels)
    fields = ["prop", "jsy", "kim", "bm"];
    names = ["Our Alg.", "JSY 2024 Alg.", "Kim Alg.", "BM Alg."];

    sep = repmat('=', 1, 120);
    fprintf("\n%s\n", sep);
    fprintf("%-16s", "Algorithm");

    for c = 1:size(cases, 1)
        fprintf(" | Case %d: N=%d,M=%d,p=%d ", c, cases(c, 1), cases(c, 2), cases(c, 3));
    end
    fprintf("\n%s\n", repmat('-', 1, 120));

    for k = 1:numel(fields)
        fprintf("%-16s", names(k));
        for c = 1:size(cases, 1)
            r = results(c).(fields(k));
            fprintf(" | Iter=%4d, CPU=%7.3fs ", r.iter, r.cpu);
        end
        fprintf("\n");
    end

    fprintf("%s\n", sep);

    fprintf("\nFixed parameters used for Our Alg.\n");
    fprintf("%-8s | %-8s %-8s %-8s %-8s %-8s %-8s %-6s %-8s\n", ...
        "Case", "alpha", "beta", "theta", "delta_c", "tau_s", "sigma_s", "C6", "xi_c");
    fprintf("%s\n", repmat('-', 1, 88));
    for c = 1:size(cases, 1)
        r = results(c).prop;
        if isfield(r, "best_param")
            bp = r.best_param;
            fprintf("Case %-3d | %-8.3f %-8.3f %-8.4f %-8g %-8.4f %-8.2f %-6d %-8.1g\n", ...
                c, bp.alpha, bp.beta, bp.theta, bp.delta_c, ...
                bp.pd_tau_scale, bp.pd_sigma_scale, bp.use_c6_truncation, bp.xi_c);
        end
    end

    fprintf("\nResidual threshold table. Entry is first iteration reaching the threshold; >max means not reached.\n");
    for level = hit_levels
        fprintf("\nThreshold E_n < %.0e\n", level);
        fprintf("%-16s", "Algorithm");
        for c = 1:size(cases, 1)
            fprintf(" | Case %-2d", c);
        end
        fprintf("\n%s\n", repmat('-', 1, 58));
        for k = 1:numel(fields)
            fprintf("%-16s", names(k));
            for c = 1:size(cases, 1)
                r = results(c).(fields(k));
                idx = first_hit(r.En, level, r.iter);
                if idx > r.iter
                    fprintf(" | >%-6d", r.iter);
                else
                    fprintf(" | %-7d", idx);
                end
            end
            fprintf("\n");
        end
    end
end

function run_parameter_robustness_tv(common_gamma, common_lambda, tol, max_iter, base_par)
    % Robustness test for the proposed algorithm only. It is kept outside
    % the CPU comparison above, so the reported timings remain clean.
    rng(5101, "twister");

    N = 100;
    M = 150;
    p = 10;
    [F, b, D] = gen_problem(N, M, p);
    prob = make_prob(F, b, D, common_gamma, common_lambda);

    x0_init = randn(N, 1);
    xneg1_init = randn(N, 1);

    theta_grid = [0.30, 0.35, 0.40, 0.45, 0.49];
    beta_grid = [0.001, 0.005, 0.010, 0.015, 0.020];

    iter_mat = nan(numel(beta_grid), numel(theta_grid));
    final_res_mat = nan(numel(beta_grid), numel(theta_grid));
    obj_mat = nan(numel(beta_grid), numel(theta_grid));

    for i = 1:numel(beta_grid)
        for j = 1:numel(theta_grid)
            par = base_par;
            par.alpha = 1.00;
            par.beta = beta_grid(i);
            par.theta = theta_grid(j);
            par.delta_c = 5000;
            par.pd_tau_scale = 0.9999;
            par.pd_sigma_scale = 1.25;
            par.use_c6_truncation = true;
            par.xi_c = 1e3;

            if ~is_theory_feasible(par.alpha, par.beta, par.theta)
                continue;
            end

            r = alg_proposed(prob, x0_init, xneg1_init, tol, max_iter, par);
            iter_mat(i, j) = r.iter;
            final_res_mat(i, j) = r.En(end);
            obj_mat(i, j) = obj_val(prob, r.x);
        end
    end

    out_dir = pwd;
    out_png = fullfile(out_dir, "fig_exp51_TVLS_parameter_robustness_r2024a.png");
    out_csv = fullfile(out_dir, "fig_exp51_TVLS_parameter_robustness_r2024a.csv");

    [theta_mesh, beta_mesh] = meshgrid(theta_grid, beta_grid);
    T = table(theta_mesh(:), beta_mesh(:), iter_mat(:), final_res_mat(:), obj_mat(:), ...
        'VariableNames', {'theta', 'beta_bar', 'iterations', 'final_residual', 'objective'});
    writetable(T, out_csv);

    fig = figure("Color", "w", "Position", [120, 120, 980, 420]);
    tiledlayout(1, 2, "TileSpacing", "compact", "Padding", "compact");

    nexttile;
    imagesc(theta_grid, beta_grid, iter_mat);
    set(gca, "YDir", "normal", "FontName", "Times New Roman", "FontSize", 10);
    xticks(theta_grid);
    yticks(beta_grid);
    xticklabels(compose("%.2f", theta_grid));
    yticklabels(compose("%.3f", beta_grid));
    xlabel("$\theta$", "Interpreter", "latex");
    ylabel("$\bar{\beta}$", "Interpreter", "latex");
    title("Iterations to reach tolerance");
    colorbar;
    colormap(gca, parula);
    add_heatmap_labels(theta_grid, beta_grid, iter_mat, "%.0f");

    nexttile;
    imagesc(theta_grid, beta_grid, log10(final_res_mat));
    set(gca, "YDir", "normal", "FontName", "Times New Roman", "FontSize", 10);
    xticks(theta_grid);
    yticks(beta_grid);
    xticklabels(compose("%.2f", theta_grid));
    yticklabels(compose("%.3f", beta_grid));
    xlabel("$\theta$", "Interpreter", "latex");
    ylabel("$\bar{\beta}$", "Interpreter", "latex");
    title("Final residual, log_{10}(E_n)");
    colorbar;
    colormap(gca, turbo);
    add_heatmap_labels(theta_grid, beta_grid, log10(final_res_mat), "%.2f");

    drawnow;
    try
        exportgraphics(fig, out_png, "Resolution", 300);
    catch ME
        if isvalid(fig)
            try
                print(fig, out_png, "-dpng", "-r300");
            catch ME2
                warning("Robustness figure could not be saved: %s", ME2.message);
            end
        else
            warning("Robustness figure could not be saved: %s", ME.message);
        end
    end

    success_rate = 100*mean(iter_mat(:) < max_iter, "omitnan");
    fprintf("\nParameter robustness test saved:\n  %s\n  %s\n", out_png, out_csv);
    fprintf("Robustness success rate over feasible grid: %.1f%%\n", success_rate);
end

function add_heatmap_labels(x_grid, y_grid, values, fmt)
    for ii = 1:numel(y_grid)
        for jj = 1:numel(x_grid)
            if isfinite(values(ii, jj))
                text(x_grid(jj), y_grid(ii), sprintf(fmt, values(ii, jj)), ...
                    "HorizontalAlignment", "center", ...
                    "VerticalAlignment", "middle", ...
                    "FontName", "Times New Roman", ...
                    "FontSize", 8, ...
                    "Color", "w", ...
                    "FontWeight", "bold");
            end
        end
    end
end

function idx = first_hit(En, level, max_iter)
    idx = find(En < level, 1, "first");
    if isempty(idx)
        idx = max_iter + 1;
    end
end
