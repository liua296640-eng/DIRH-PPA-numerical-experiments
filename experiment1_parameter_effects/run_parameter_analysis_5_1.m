% Parameter analysis for Section 5.1
% Double-inertial Halpern primal-dual PPPA realization for the 1D-TV model
%
% Model:
%   min_x 0.5*||F*x-b||^2 + gamma*||D*x||_1.
%
% The script produces paper-style data for the parameter-effect subsection:
%   Case 1: influence of theta
%   Case 2: influence of the inertial bounds (alpha_bar,beta_bar)
%   Case 3: influence of the Halpern anchor scale delta_c
%
% It follows the layout of the parameter experiments in the JOTA strong
% convergence paper: one table with Iter/CPU/Err/RelErr/Obj and three
% separate residual figures, one for each parameter case.
%
% The parameter checker enforces the practical counterparts of Assumption 3.3:
%   C1: 0 <= alpha_n <= 1 through adaptive truncation
%   C2: 0 <= beta_n <= beta_bar < beta_bound
%   C3: 0 < theta <= 1/(1+eps0)
%   C4: a_n=(1-theta)*beta_n+theta*alpha_n <= a_bound, checked by worst case
%   C5: delta_n in (0,1), delta_n -> 0, sum delta_n = infinity
%   C6: xi_n summable and xi_n/delta_n -> 0, enforced by xi_n=xi_c/(n+1)^2

clear; clc; close all;
rng(20260518, 'twister');

%% Common test problem
prob.N = 100;
prob.m = 150;
prob.s = 10;
prob.gamma = 0.8;
prob.noiseLevel = 1e-3;
prob = make_tv_problem(prob);

opts.maxIter = 4000;
opts.tol = 1e-6;
opts.eps0 = 1.04;       % gives theta <= 1/(1+eps0) = 0.490196...
opts.verbose = false;

base.alphaBar = 1.000;
base.betaBar = 0.020;
base.theta = 0.4900;
base.deltaC = 5000;
base.deltaPower = false;
base.deltaQ = 1;
base.tauSafety = 0.9999; % tau*sigma*||D||^2 = tauSafety < 1
base.sigmaScale = 1.25;
base.xiC = 1e3;

%% Case 1: influence of theta
case1 = repmat(base, 1, 4);
thetaVals = [0.20, 0.35, 0.43, 0.49];
for k = 1:numel(thetaVals)
    case1(k).theta = thetaVals(k);
    case1(k).label = sprintf('$\\theta=%.2f$', thetaVals(k));
end

%% Case 2: influence of the inertial bounds
case2 = repmat(base, 1, 4);
inertiaVals = [0.30 0.003; 0.55 0.009; 0.80 0.015; 1.00 0.020];
for k = 1:size(inertiaVals, 1)
    case2(k).alphaBar = inertiaVals(k, 1);
    case2(k).betaBar = inertiaVals(k, 2);
    case2(k).label = sprintf('$(\\bar{\\alpha},\\bar{\\beta})=(%.2f,%.3f)$', ...
        inertiaVals(k, 1), inertiaVals(k, 2));
end

%% Case 3: influence of the Halpern anchor scale
case3 = repmat(base, 1, 4);
deltaCVals = [5, 10, 100, 1000];
for k = 1:numel(deltaCVals)
    case3(k).deltaC = deltaCVals(k);
    case3(k).label = sprintf('$\\delta_c=%d$', deltaCVals(k));
end

%% Run experiments
allCases = {case1, case2, case3};
caseNames = {'Case 1: theta', 'Case 2: inertial bounds', 'Case 3: delta_c'};
results = cell(1, numel(allCases));

for c = 1:numel(allCases)
    fprintf('\n%s\n', caseNames{c});
    fprintf('%-45s %8s %10s %12s %12s %12s\n', ...
        'Parameters', 'Iter', 'CPU(s)', 'Err', 'RelErr', 'Obj');
    fprintf('%s\n', repmat('-', 1, 105));

    paramsList = allCases{c};
    resList = [];
    for k = 1:numel(paramsList)
        check_assumption_33(paramsList(k), opts);
        out = run_pd_pppa_tv(prob, paramsList(k), opts);
        out.label = paramsList(k).label;
        resList = [resList, out]; %#ok<AGROW>
        fprintf('%-45s %8d %10.4g %12.4e %12.4e %12.4e\n', ...
            out.label, out.iter, out.cpu, out.err, out.relErr, out.obj);
    end
    results{c} = resList;
end

%% Export tables
write_parameter_table(results, 'parameter_analysis_5_1_results.csv');
fprintf('\nSaved table: parameter_analysis_5_1_results.csv\n');

%% Plot paper-style residual curves: one figure for each case
plot_parameter_case(results{1}, ...
    'parameter_case1_theta.pdf', 'parameter_case1_theta.png');
plot_parameter_case(results{2}, ...
    'parameter_case2_inertia.pdf', 'parameter_case2_inertia.png');
plot_parameter_case(results{3}, ...
    'parameter_case3_delta_c.pdf', 'parameter_case3_delta_c.png');
fprintf('Saved figures: parameter_case1_theta.*, parameter_case2_inertia.*, parameter_case3_delta_c.*\n');

%% Local functions
function prob = make_tv_problem(prob)
    N = prob.N;
    m = prob.m;
    s = prob.s;

    jumps = sort(randperm(N-2, s) + 1);
    levels = 2*rand(s+1, 1) - 1;
    xStar = zeros(N, 1);
    idx0 = 1;
    for j = 1:s
        xStar(idx0:jumps(j)) = levels(j);
        idx0 = jumps(j) + 1;
    end
    xStar(idx0:end) = levels(end);

    F = randn(m, N) / sqrt(m);
    clean = F * xStar;
    noise = prob.noiseLevel * norm(clean) / sqrt(m) * randn(m, 1);
    b = clean + noise;

    D = spdiags([-ones(N-1, 1), ones(N-1, 1)], [0, 1], N-1, N);
    normD = norm(full(D), 2);

    prob.F = F;
    prob.b = b;
    prob.D = D;
    prob.K = N - 1;
    prob.normD = normD;
    prob.xStar = xStar;
    prob.xMinus1 = randn(N, 1);
    prob.x0 = randn(N, 1);
    prob.pMinus1 = zeros(N - 1, 1);
    prob.p0 = zeros(N - 1, 1);
end

function check_assumption_33(par, opts)
    eps0 = opts.eps0;
    betaBound = (3 + 2*eps0 - sqrt(8*eps0 + 17)) / (2*eps0);
    thetaBound = 1 / (1 + eps0);
    aBound = (5 + 2*eps0 - sqrt(8*eps0 + 17)) / (2 + 2*eps0);

    if ~(par.alphaBar >= 0 && par.alphaBar <= 1)
        error('C1 failed: alphaBar must lie in [0,1].');
    end
    if ~(par.betaBar >= 0 && par.betaBar < betaBound)
        error('C2 failed: betaBar=%.6g must be < %.6g.', par.betaBar, betaBound);
    end
    if ~(par.theta > 0 && par.theta <= thetaBound)
        error('C3 failed: theta=%.6g must lie in (0, %.6g].', par.theta, thetaBound);
    end

    worstA = (1 - par.theta)*par.betaBar + par.theta*par.alphaBar;
    if ~(worstA < aBound)
        error('C4 failed: worst a_n=%.6g must be < %.6g.', worstA, aBound);
    end
    if par.deltaPower
        if ~(par.deltaQ >= 1)
            error('C5 failed: deltaQ must be >= 1 so that sum delta_n diverges.');
        end
    else
        if ~(par.deltaC > 0)
            error('C5 failed: deltaC must be positive.');
        end
    end
    if ~(par.xiC > 0)
        error('C6 failed: xiC must be positive.');
    end
    if ~(par.tauSafety > 0 && par.tauSafety < 1)
        error('Step-size condition failed: tauSafety must be in (0,1).');
    end
    if ~(par.sigmaScale > 0)
        error('sigmaScale must be positive.');
    end
end

function out = run_pd_pppa_tv(prob, par, opts)
    N = prob.N;
    K = prob.K;
    F = prob.F;
    b = prob.b;
    D = prob.D;
    gamma = prob.gamma;

    % tau and sigma are selected so that tau*sigma*||D||^2 = tauSafety < 1.
    sigma = par.sigmaScale / prob.normD;
    tau = par.tauSafety / (sigma * prob.normD^2);

    A = speye(N) + tau * (F' * F);
    useChol = true;
    try
        R = chol(A);
    catch
        useChol = false;
    end

    xPrev = prob.xMinus1;
    x = prob.x0;
    pPrev = prob.pMinus1;
    p = prob.p0;
    ux = zeros(N, 1);
    up = zeros(K, 1);

    residuals = zeros(opts.maxIter, 1);
    alphaHist = zeros(opts.maxIter, 1);
    betaHist = zeros(opts.maxIter, 1);
    deltaHist = zeros(opts.maxIter, 1);
    aHist = zeros(opts.maxIter, 1);

    tic;
    for n = 0:opts.maxIter-1
        Xdiff = norm([x - xPrev; p - pPrev]);
        xi = par.xiC / (n + 1)^2;
        if Xdiff > 0
            alpha = min(par.alphaBar, xi / Xdiff);
            beta = min(par.betaBar, xi / Xdiff);
        else
            alpha = par.alphaBar;
            beta = par.betaBar;
        end

        if par.deltaPower
            delta = 1 / (n + 2)^(1 / par.deltaQ);
        else
            delta = 1 / (par.deltaC * (n + 1) + 1);
        end
        theta = par.theta;

        xBar = x + alpha * (x - xPrev);
        xTilde = x + beta * (x - xPrev);
        pBar = p + alpha * (p - pPrev);
        pTilde = p + beta * (p - pPrev);

        q = min(max(pBar + sigma * (D * xBar), -gamma), gamma);
        rhs = xBar - tau * (D' * (2*q - pBar)) + tau * (F' * b);
        if useChol
            r = R \ (R' \ rhs);
        else
            r = A \ rhs;
        end

        vx = (1 - theta) * xTilde + theta * r;
        vp = (1 - theta) * pTilde + theta * q;

        xNext = delta * ux + (1 - delta) * vx;
        pNext = delta * up + (1 - delta) * vp;

        En = norm(xNext - x);
        residuals(n + 1) = En;
        alphaHist(n + 1) = alpha;
        betaHist(n + 1) = beta;
        deltaHist(n + 1) = delta;
        aHist(n + 1) = (1 - theta) * beta + theta * alpha;

        if En < opts.tol
            iter = n + 1;
            x = xNext;
            p = pNext;
            break;
        end

        xPrev = x;
        x = xNext;
        pPrev = p;
        p = pNext;
        iter = n + 1;
    end
    cpu = toc;

    residuals = residuals(1:iter);
    alphaHist = alphaHist(1:iter);
    betaHist = betaHist(1:iter);
    deltaHist = deltaHist(1:iter);
    aHist = aHist(1:iter);

    out.iter = iter;
    out.cpu = cpu;
    out.err = residuals(end);
    out.residuals = residuals;
    out.alphaHist = alphaHist;
    out.betaHist = betaHist;
    out.deltaHist = deltaHist;
    out.aHist = aHist;
    out.x = x;
    out.p = p;
    out.relErr = norm(x - prob.xStar) / max(1, norm(prob.xStar));
    out.obj = 0.5 * norm(F*x - b)^2 + gamma * norm(D*x, 1);
end

function write_parameter_table(results, fileName)
    fid = fopen(fileName, 'w');
    if fid < 0
        error('Cannot open %s for writing.', fileName);
    end
    cleaner = onCleanup(@() fclose(fid));
    fprintf(fid, 'Case,Parameters,Iter,CPU,Err,RelErr,Obj\n');
    for c = 1:numel(results)
        for k = 1:numel(results{c})
            fprintf(fid, '%d,"%s",%d,%.10g,%.10g,%.10g,%.10g\n', ...
                c, results{c}(k).label, results{c}(k).iter, ...
                results{c}(k).cpu, results{c}(k).err, ...
                results{c}(k).relErr, results{c}(k).obj);
        end
    end
end

function plot_parameter_case(resList, pdfName, pngName)
    figure('Color', 'w', 'Units', 'inches', 'Position', [1, 1, 5.2, 3.8]);
    hold on; box on;

    colors = lines(numel(resList));
    styles = {'-', '--', '-.', ':'};
    for k = 1:numel(resList)
        semilogy(0:numel(resList(k).residuals)-1, resList(k).residuals, ...
            'LineWidth', 1.9, 'LineStyle', styles{1 + mod(k - 1, numel(styles))}, ...
            'Color', colors(k, :));
    end

    xlabel('Number of iterations', 'FontSize', 11);
    ylabel('Err', 'FontSize', 11);
    legend({resList.label}, 'Interpreter', 'latex', 'Location', 'northeast', ...
        'FontSize', 9);
    set(gca, 'YScale', 'log', 'FontSize', 10, 'LineWidth', 0.8, ...
        'TickDir', 'in', 'XMinorTick', 'on', 'YMinorTick', 'on');
    xlim([0, max(arrayfun(@(r) numel(r.residuals)-1, resList))]);
    ylim([1e-6, max(1e1, max(cellfun(@(x) max(x), {resList.residuals})))]);

    exportgraphics(gcf, pdfName, 'ContentType', 'vector');
    exportgraphics(gcf, pngName, 'Resolution', 300);
end
