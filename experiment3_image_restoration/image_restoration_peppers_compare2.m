function image_restoration_peppers_compare2()
%% =========================================================
% Experiment 5.2: Peppers Image Restoration
%
% Model:
%   min_x 0.5*||H*x-b||_2^2 + mu*||x||_1
%
% Paper alignment:
%   The proposed method is the Algorithm 2 product-space primal-dual
%   implementation specialized to D = I for this l1 image restoration model.
%   The dual step is a projection onto [-mu, mu], and the primal proximal
%   step is solved exactly in the Fourier domain.
%   Comparison methods use the same objective and literature-style
%   parameters for Kim, BM, and Chen et al. Algorithm 1.
%
% MATLAB R2024a single-file script.
%% =========================================================

clc; close all;
rng(42, "twister");

%% ---------- 1. Image and degradation model ----------
img_rgb = imread("peppers.png");
x_orig = im2double(rgb2gray(img_rgb));
[rows, cols] = size(x_orig);

psf = fspecial("gaussian", [9 9], 4);
Hotf = psf2otf(psf, [rows cols]);
HtHotf = abs(Hotf).^2;
L_H = max(HtHotf(:));

H_apply = @(x) real(ifft2(Hotf .* fft2(x)));
HT_apply = @(x) real(ifft2(conj(Hotf) .* fft2(x)));

b_clean = H_apply(x_orig);
noise_sigma = norm(b_clean(:)) / (10^(40/20) * sqrt(numel(b_clean)));
b = b_clean + noise_sigma*randn(rows, cols);
b = project_box(b);
Htb = HT_apply(b);

%% ---------- 2. Shared model parameters and primal-dual oracle ----------
mu = 0.002;

% Chen et al. Algorithm 1 is the one-step inertial PPA:
%   xbar_n = x_n + alpha*(x_n - x_{n-1}),
%   x_{n+1} = T(xbar_n), where T is the common PPPA/FFT oracle below.
% The two-step inertia paper uses theta=0.1 and delta=0 for this comparison.
chen_alpha = 0.10;

%% ---------- 3. Metrics and common settings ----------
calc_psnr = @(x, ref) 10*log10(1/mean((project_box(x(:)) - ref(:)).^2));
calc_ssim = @(x, ref) ssim(project_box(x), ref);
calc_snr = @(x, ref) 20*log10(norm(ref(:))/max(norm(project_box(x(:)) - ref(:)), eps));

psnr_blur = calc_psnr(b, x_orig);
ssim_blur = calc_ssim(b, x_orig);
snr_blur = calc_snr(b, x_orig);

max_iter = 130;
u = b;
algos = ["Proposed", "Kim", "BM", "Chen"];
n_algos = numel(algos);
colors = [0.00 0.20 0.95;
          0.80 0.10 0.10;
          0.70 0.00 0.85;
          0.05 0.45 0.05];
styles = ["-", "--", ":", "-."];

metrics_psnr = cell(1, n_algos);
metrics_ssim = cell(1, n_algos);
metrics_snr = cell(1, n_algos);
metrics_relerr = cell(1, n_algos);
res_img = cell(1, n_algos);
cpu_time = zeros(1, n_algos);

%% ---------- 4. Proposed Algorithm 2 ----------
% Product-space primal-dual realization for
% min_x 0.5||H*x-b||^2 + mu||x||_1.
% The parameters are fixed before the formal comparison. This avoids tuning
% the proposed method on the reported image while leaving comparison
% algorithms at reference values.
par.alpha_bar = 0.70;
par.beta_bar = 0.002;
par.theta = 0.30;
par.delta_c = 100;
par.tau_scale = 0.80;
par.sigma_scale = 0.50;
par.xi_c = 0.50;

t0 = tic;
r = run_proposed_alg2(HtHotf, Htb, mu, x_orig, b, max_iter, par, ...
    calc_psnr, calc_ssim, calc_snr);
cpu_time(1) = toc(t0);
r.param = par;

metrics_psnr{1} = r.psnr;
metrics_ssim{1} = r.ssim;
metrics_snr{1} = r.snr;
metrics_relerr{1} = r.relerr;
res_img{1} = r.x;

%% ---------- 5. Kim-type comparison ----------
t0 = tic;
r = run_kim_pd(HtHotf, Htb, mu, x_orig, b, u, max_iter, par, ...
    calc_psnr, calc_ssim, calc_snr);
cpu_time(2) = toc(t0);
metrics_psnr{2} = r.psnr; metrics_ssim{2} = r.ssim;
metrics_snr{2} = r.snr; metrics_relerr{2} = r.relerr; res_img{2} = r.x;

%% ---------- 6. BM comparison ----------
t0 = tic;
r = run_bm_pd(HtHotf, Htb, mu, x_orig, b, u, max_iter, par, ...
    calc_psnr, calc_ssim, calc_snr, rows, cols);
cpu_time(3) = toc(t0);
metrics_psnr{3} = r.psnr; metrics_ssim{3} = r.ssim;
metrics_snr{3} = r.snr; metrics_relerr{3} = r.relerr; res_img{3} = r.x;

%% ---------- 7. Chen et al. Algorithm 1 comparison ----------
t0 = tic;
r = run_chen_pd(HtHotf, Htb, mu, x_orig, b, max_iter, par, chen_alpha, ...
    calc_psnr, calc_ssim, calc_snr);
cpu_time(4) = toc(t0);
metrics_psnr{4} = r.psnr; metrics_ssim{4} = r.ssim;
metrics_snr{4} = r.snr; metrics_relerr{4} = r.relerr; res_img{4} = r.x;

%% ---------- 8. Figures ----------
figure("Color", "w", "Position", [80, 80, 920, 420]);

subplot(1,2,1); hold on; box on; grid on;
yline(psnr_blur, "k--", "Blurred", "LineWidth", 1.1);
for i = 1:n_algos
    plot(metrics_psnr{i}, "LineStyle", styles(i), "Color", colors(i, :), ...
        "LineWidth", line_width(i));
end
xlabel("Iteration Number (n)"); ylabel("PSNR (dB)");
title("PSNR Convergence");
legend(["Blurred", algos], "Location", "southeast", "FontSize", 8);

subplot(1,2,2); hold on; box on; grid on;
yline(ssim_blur, "k--", "Blurred", "LineWidth", 1.1);
for i = 1:n_algos
    plot(metrics_ssim{i}, "LineStyle", styles(i), "Color", colors(i, :), ...
        "LineWidth", line_width(i));
end
xlabel("Iteration Number (n)"); ylabel("SSIM");
title("SSIM Convergence");
legend(["Blurred", algos], "Location", "southeast", "FontSize", 8);

out_metrics = fullfile(pwd, "fig_exp52_peppers_metrics.png");
drawnow;
try
    exportgraphics(gcf, out_metrics, "Resolution", 300);
catch
    print(gcf, out_metrics, "-dpng", "-r300");
end

fig_visual = figure("Color", "w", "Position", [80, 80, 1220, 760]);
panel_imgs = [{x_orig}, {b}, cellfun(@project_box, res_img, "UniformOutput", false)];
panel_labels = strings(1, 6);
display_psnr = cellfun(@(v) v(end), metrics_psnr);
display_ssim = cellfun(@(v) v(end), metrics_ssim);
panel_labels(1) = "Original";
panel_labels(2) = sprintf("Blurred + noisy\nPSNR %.2f | SSIM %.3f", psnr_blur, ssim_blur);
for i = 1:n_algos
    panel_labels(i + 2) = sprintf("%s\nPSNR %.2f | SSIM %.3f", ...
        algos(i), display_psnr(i), display_ssim(i));
end

panel_w = 0.29;
panel_h = 0.35;
left_pos = [0.055, 0.355, 0.655];
img_bottom = [0.585, 0.135];
label_bottom = [0.485, 0.035];
label_h = 0.08;

for k = 1:6
    row = 1 + floor((k - 1) / 3);
    col = 1 + mod(k - 1, 3);
    axes("Position", [left_pos(col), img_bottom(row), panel_w, panel_h]);
    imshow(panel_imgs{k});
    annotation(fig_visual, "textbox", ...
        [left_pos(col), label_bottom(row), panel_w, label_h], ...
        "String", panel_labels(k), ...
        "HorizontalAlignment", "center", ...
        "VerticalAlignment", "top", ...
        "FontSize", 12, ...
        "LineStyle", "none", ...
        "Interpreter", "none", ...
        "FitBoxToText", "off");
end
out_visual = fullfile(pwd, "fig_exp52_peppers_visual.png");
drawnow;
try
    exportgraphics(gcf, out_visual, "Resolution", 300);
catch
    print(gcf, out_visual, "-dpng", "-r300");
end

%% ---------- 9. Console table ----------
fprintf("\n=== Experiment 5.2: Peppers Image Restoration ===\n");
fprintf("Model: min 0.5||H*x-b||^2 + mu||x||_1, mu=%.4g\n", mu);
fprintf("Proposed Algorithm 2 uses product-space primal-dual updates and exact FFT x-solve.\n");
fprintf("Kim/BM/Chen use the same PPPA/FFT oracle; only outer update rules differ. Chen alpha=%.2f.\n", ...
    chen_alpha);
fprintf("Blurred baseline: PSNR=%.4f, SSIM=%.4f, SNR=%.4f\n\n", ...
    psnr_blur, ssim_blur, snr_blur);

fprintf("%-12s %10s %10s %10s %10s %12s\n", ...
    "Algorithm", "CPU(s)", "PSNR", "SSIM", "SNR", "Rel.Err");
for i = 1:n_algos
    fprintf("%-12s %10.4f %10.4f %10.4f %10.4f %12.4e\n", ...
        algos(i), cpu_time(i), metrics_psnr{i}(end), metrics_ssim{i}(end), ...
        metrics_snr{i}(end), metrics_relerr{i}(end));
end

bp = par;
fprintf("\nSelected Proposed parameters:\n");
fprintf("alpha_bar=%.3f, beta_bar=%.3f, theta=%.3f, delta_c=%.0f, tau_s=%.3f, sigma_s=%.3f, xi_c=%.3f\n", ...
    bp.alpha_bar, bp.beta_bar, bp.theta, bp.delta_c, bp.tau_scale, bp.sigma_scale, bp.xi_c);
fprintf("No automatic parameter tuning is performed in this formal run.\n");
fprintf("Figures saved in: %s\n", pwd);

end

%% =========================================================
% Algorithm runners
%% =========================================================
function r = run_proposed_alg2(HtHotf, Htb, mu, ref, b, max_iter, par, calc_psnr, calc_ssim, calc_snr)
    x_prev = b;
    x = b;
    p_prev = project_box_radius(b, mu);
    p = p_prev;
    ux = b;
    up = zeros(size(p));
    sigma = par.sigma_scale;
    tau = par.tau_scale/max(sigma, realmin);
    prox_den = 1 + tau*HtHotf;
    r = init_history(max_iter);

    for n = 1:max_iter
        dx = x - x_prev;
        dp = p - p_prev;
        xi_n = par.xi_c/(n + 1)^2;
        alpha_n = bounded_inertia(par.alpha_bar, dx, dp, xi_n);
        beta_n = bounded_inertia(par.beta_bar, dx, dp, xi_n);
        wx = x + alpha_n*dx;
        wp = p + alpha_n*dp;
        zx = x + beta_n*dx;
        zp = p + beta_n*dp;

        q = project_box_radius(wp + sigma*wx, mu);
        rhs = wx - tau*q + tau*Htb;
        y = real(ifft2(fft2(rhs)./prox_den));

        vx = (1 - par.theta)*zx + par.theta*y;
        vp = (1 - par.theta)*zp + par.theta*q;
        delta_n = 1/(par.delta_c*n + 1);
        x_next = delta_n*ux + (1 - delta_n)*vx;
        p_next = delta_n*up + (1 - delta_n)*vp;

        r = update_history(r, n, x_next, x, ref, calc_psnr, calc_ssim, calc_snr);
        x_prev = x;
        p_prev = p;
        x = x_next;
        p = p_next;
    end
    r.x = x;
end

function r = run_kim_pd(HtHotf, Htb, mu, ref, b, u, max_iter, par, calc_psnr, calc_ssim, calc_snr)
    x = b; xp = b;
    p = project_box_radius(b, mu); pp = p;
    up = zeros(size(p));
    r = init_history(max_iter);
    theta_k = 0.20;

    for n = 1:max_iter
        a_n = 1/(100*n + 5);
        yx = x + theta_k*(x - xp);
        yp = p + theta_k*(p - pp);
        wx = a_n*u + (1 - a_n)*yx;
        wp = a_n*up + (1 - a_n)*yp;
        [x_next, p_next] = pd_step(wx, wp, HtHotf, Htb, mu, par);

        r = update_history(r, n, x_next, x, ref, calc_psnr, calc_ssim, calc_snr);
        xp = x;
        pp = p;
        x = x_next;
        p = p_next;
    end
    r.x = x;
end

function r = run_bm_pd(HtHotf, Htb, mu, ref, b, u, max_iter, par, calc_psnr, calc_ssim, calc_snr, rows, cols)
    x = b;
    p = project_box_radius(b, mu);
    up = zeros(size(p));
    r = init_history(max_iter);
    beta_bm = 0.02;

    for n = 1:max_iter
        a_n = 1/(100*n + 5);
        e_n = (1/(5*n + 7)^2)*randn(rows, cols)/sqrt(rows*cols);
        [tx, tp] = pd_step(x, p, HtHotf, Htb, mu, par);
        x_next = a_n*u + beta_bm*x + (1 - a_n - beta_bm)*tx + e_n;
        p_next = a_n*up + beta_bm*p + (1 - a_n - beta_bm)*tp;

        r = update_history(r, n, x_next, x, ref, calc_psnr, calc_ssim, calc_snr);
        x = x_next;
        p = p_next;
    end
    r.x = x;
end

function r = run_chen_pd(HtHotf, Htb, mu, ref, b, max_iter, par, alpha_chen, calc_psnr, calc_ssim, calc_snr)
    x = b; xp = b;
    p = project_box_radius(b, mu); pp = p;
    r = init_history(max_iter);

    for n = 1:max_iter
        wx = x + alpha_chen*(x - xp);
        wp = p + alpha_chen*(p - pp);
        [x_next, p_next] = pd_step(wx, wp, HtHotf, Htb, mu, par);

        r = update_history(r, n, x_next, x, ref, calc_psnr, calc_ssim, calc_snr);
        xp = x;
        pp = p;
        x = x_next;
        p = p_next;
    end
    r.x = x;
end

function [x_next, p_next] = pd_step(wx, wp, HtHotf, Htb, mu, par)
% Common PPPA/Chambolle-Pock oracle for D = I:
%   q = proj_{[-mu,mu]}(pbar + sigma*xbar),
%   x+ = (I + tau H^T H)^{-1}(xbar - tau*(2q-pbar) + tau H^T b).
    sigma = par.sigma_scale;
    tau = par.tau_scale/max(sigma, realmin);
    q = project_box_radius(wp + sigma*wx, mu);
    p_extrap = 2*q - wp;
    rhs = wx - tau*p_extrap + tau*Htb;
    prox_den = 1 + tau*HtHotf;
    x_next = real(ifft2(fft2(rhs)./prox_den));
    p_next = q;
end

%% =========================================================
% Utilities
%% =========================================================
function r = init_history(max_iter)
    r.psnr = zeros(1, max_iter);
    r.ssim = zeros(1, max_iter);
    r.snr = zeros(1, max_iter);
    r.relerr = zeros(1, max_iter);
    r.x = [];
end

function r = update_history(r, n, x_next, x, ref, calc_psnr, calc_ssim, calc_snr)
    r.psnr(n) = calc_psnr(x_next, ref);
    r.ssim(n) = calc_ssim(x_next, ref);
    r.snr(n) = calc_snr(x_next, ref);
    x_eval = project_box(x);
    x_next_eval = project_box(x_next);
    r.relerr(n) = norm(x_next_eval(:) - x_eval(:))/max(norm(x_eval(:)), realmin);
end

function out = soft_thresh(x, thresh)
    out = sign(x).*max(abs(x) - thresh, 0);
end

function x = project_box(x)
    x = min(1, max(0, x));
end

function x = project_box_radius(x, radius)
    x = min(radius, max(-radius, x));
end

function c = bounded_inertia(c_bar, dx, dp, xi_n)
    dnorm = max(sqrt(norm(dx(:))^2 + norm(dp(:))^2), realmin);
    c = min(c_bar, xi_n/dnorm);
end

function w = line_width(i)
    if i == 1
        w = 2.8;
    else
        w = 1.8;
    end
end
