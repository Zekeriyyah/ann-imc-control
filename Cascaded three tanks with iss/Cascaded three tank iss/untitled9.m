%% mega_tank_analysis.m
% Mega Multi-Tank Control Analysis for Three-Tank System
% Optimized for your specific data structure

clear; close all; clc;

%% ---------- Load and Prepare Data ----------
% Load the data file
load('normalmodcont.mat');

% Extract data for all three tanks
time = out.Normalall.time(:, 1);

% Tank 1 data
setpoint1 = out.Normalall.signals(1).values(:, 1); % tank1heightset
process_variable1 = out.Normalall.signals(1).values(:, 2); % tank1height

% Tank 2 data
setpoint2 = out.Normalall.signals(3).values(:, 1); % tank2heightset
process_variable2 = out.Normalall.signals(3).values(:, 2); % tank2height

% Tank 3 data
setpoint3 = out.Normalall.signals(5).values(:, 1); % tank3heightset
process_variable3 = out.Normalall.signals(5).values(:, 2); % tank3height

% Try to extract MV (manipulated variable) signals if available
try
    mv1 = out.Normalall.signals(2).values(:, 1); % tank1inflow
catch
    mv1 = [];
end

try
    mv2 = out.Normalall.signals(4).values(:, 1); % tank2inflow
catch
    mv2 = [];
end

try
    mv3 = out.Normalall.signals(6).values(:, 1); % tank3inflow
catch
    mv3 = [];
end

% Organize data into cell arrays for easier processing
sp = {setpoint1, setpoint2, setpoint3};
pv = {process_variable1, process_variable2, process_variable3};
mv = {mv1, mv2, mv3};
tank_names = {'Tank 1', 'Tank 2', 'Tank 3'};
nTanks = 3;

dt = mean(diff(time));
fprintf('Data loaded successfully. Time vector has %d points.\n', length(time));

%% ---------- Preallocate Results ----------
% Create a results table
metricNames = {'IAE', 'ISE', 'ITAE', 'Overshoot_pct', 'SettlingTime_s', ...
               'VariancePV', 'EntropyPV', 'KL_PV_SP', 'FractalDim', 'HinfErr', ...
               'LyapExp', 'ResilienceIndex', 'RecoveryTime_s', 'DisturbanceMag', ...
               'SyncIndex', 'MaxCrossCorr', 'CoherenceMean', 'MV_Energy'};

% Initialize with NaN values
for i = 1:length(metricNames)
    Results.(metricNames{i}) = NaN(nTanks, 1);
end
Results.Tank = tank_names';

%% ---------- Compute per-tank metrics ----------
for k = 1:nTanks
    fprintf('Processing %s...\n', tank_names{k});
    
    y = pv{k}; 
    s = sp{k}; 
    e = s - y;
    
    % Basic integrals
    Results.IAE(k) = trapz(time, abs(e));
    Results.ISE(k) = trapz(time, e.^2);
    Results.ITAE(k) = trapz(time, time .* abs(e));
    
    % Overshoot (relative to step change)
    sp_before = median(s(1:max(1,round(0.05*numel(s)))));
    sp_after = median(s(max(1,end-round(0.05*numel(s))+1):end));
    peakVal = max(y);
    
    if sp_after > sp_before && sp_after ~= 0
        Results.Overshoot_pct(k) = max(0, (peakVal - sp_after)/abs(sp_after) * 100);
    else
        Results.Overshoot_pct(k) = 0;
    end
    
    % Settling time (2% sustained)
    band = 0.02 * max(abs(sp_after), 1e-6);
    inband = abs(e) <= band;
    consecNeeded = max(3, round(0.02*length(time)));
    consec = conv(double(inband), ones(consecNeeded,1), 'same') >= consecNeeded;
    idx = find(consec, 1, 'first');
    
    if isempty(idx)
        Results.SettlingTime_s(k) = time(end);
    else
        Results.SettlingTime_s(k) = time(idx);
    end
    
    % Variance of PV
    Results.VariancePV(k) = var(y);
    
    % Shannon entropy of PV via histogram
    nbins = min(50, length(y));
    ph = histcounts(y, nbins, 'Normalization', 'probability');
    ph(ph == 0) = [];
    Results.EntropyPV(k) = -sum(ph .* log2(ph));
    
    % KL divergence between PV and SP distributions
    p = histcounts(y, nbins, 'Normalization', 'probability') + eps;
    q = histcounts(s, nbins, 'Normalization', 'probability') + eps;
    Results.KL_PV_SP(k) = sum(p .* log2(p ./ q));
    
    % Fractal dimension (Higuchi approximation)
    Results.FractalDim(k) = higuchi_fd(e, 5);
    
    % H-inf proxy: peak magnitude in frequency domain of error
    Efft = abs(fft(e));
    Results.HinfErr(k) = max(Efft)/length(Efft);
    
    % Lyapunov exponent estimate
    Results.LyapExp(k) = estimate_lyapunov(e, dt);
    
    % Resilience: detect steps and compute recovery time
    [recovery_time, dist_mag] = compute_recovery_and_disturbance(s, y, time, band);
    if isempty(recovery_time)
        Results.RecoveryTime_s(k) = NaN;
        Results.ResilienceIndex(k) = NaN;
        Results.DisturbanceMag(k) = NaN;
    else
        Results.RecoveryTime_s(k) = mean(recovery_time);
        Results.DisturbanceMag(k) = mean(dist_mag);
        Results.ResilienceIndex(k) = Results.RecoveryTime_s(k) / (Results.DisturbanceMag(k) + eps);
    end
    
    % MV energy (if MV present)
    if ~isempty(mv{k})
        Results.MV_Energy(k) = trapz(time, mv{k}.^2);
    else
        Results.MV_Energy(k) = NaN;
    end
end

%% ---------- Cross-tank interaction metrics ----------
% Cross-correlation matrix (max absolute coeff)
XcorrMat = zeros(nTanks);
for i = 1:nTanks
    for j = 1:nTanks
        xc = xcorr(pv{i}-mean(pv{i}), pv{j}-mean(pv{j}), 'coeff');
        XcorrMat(i,j) = max(abs(xc));
    end
end

% Fill MaxCrossCorr and SyncIndex in Results
for k = 1:nTanks
    other_tanks = setdiff(1:nTanks, k);
    Results.MaxCrossCorr(k) = max(XcorrMat(k, other_tanks));
    Results.SyncIndex(k) = mean(XcorrMat(k, other_tanks));
end

% Mean pairwise coherence between tanks
CoherMat = zeros(nTanks);
for i = 1:nTanks
    for j = 1:nTanks
        if i == j
            CoherMat(i,j) = 1;
        else
            [Cxy, ~] = mscohere(pv{i}, pv{j}, [], [], [], 1/dt);
            CoherMat(i,j) = mean(Cxy);
        end
    end
end

for k = 1:nTanks
    other_tanks = setdiff(1:nTanks, k);
    Results.CoherenceMean(k) = mean(CoherMat(k, other_tanks));
end

% Final SyncIndex override: use spectral-phase synchronization proxy
for k = 1:nTanks
    Results.SyncIndex(k) = Results.CoherenceMean(k);
end

%% ---------- Create Results Table ----------
% Convert to table for better display
ResultsTable = struct2table(Results);
disp(ResultsTable);

%% ---------- Individual Plots ----------

% 1) Closed-loop responses per tank (individual figures)
for k = 1:nTanks
    fig = figure('Position', [100, 100, 800, 500], 'Name', sprintf('%s Response', tank_names{k}));
    plot(time, sp{k}, '--k', 'LineWidth', 1.5); 
    hold on;
    plot(time, pv{k}, 'b', 'LineWidth', 1.5);
    
    title(sprintf('%s: Setpoint vs Process Variable', tank_names{k}), 'FontSize', 14, 'FontWeight', 'bold'); 
    xlabel('Time (s)', 'FontSize', 12); 
    ylabel('Height', 'FontSize', 12); 
    grid on;
    legend('Setpoint', 'Process Variable', 'Location', 'best', 'FontSize', 10);
    set(gca, 'FontSize', 10);
    
    saveas(fig, sprintf('tank%d_response.png', k));
end

% 2) Error heatmap
fig = figure('Position', [100, 100, 800, 500], 'Name', 'Error Heatmap');
ErrMat = [sp{1}-pv{1}, sp{2}-pv{2}, sp{3}-pv{3}];
imagesc(time, 1:nTanks, ErrMat'); 
colormap(flipud(jet)); 
colorbar;
yticks(1:nTanks); 
yticklabels(tank_names); 
xlabel('Time (s)', 'FontSize', 12); 
ylabel('Tank', 'FontSize', 12);
title('Error Heatmap (SP-PV)', 'FontSize', 14, 'FontWeight', 'bold');
set(gca, 'FontSize', 10);
saveas(fig, 'error_heatmap.png');

% 3) Error distributions
fig = figure('Position', [100, 100, 800, 500], 'Name', 'Error Distributions');
hold on;
colors = {'r', 'g', 'b'};
for k = 1:nTanks
    histogram(sp{k}-pv{k}, 50, 'Normalization', 'pdf', 'DisplayName', tank_names{k}, ...
        'DisplayStyle', 'stairs', 'EdgeColor', colors{k}, 'LineWidth', 1.5);
end
title('Error Distribution', 'FontSize', 14, 'FontWeight', 'bold');
xlabel('Error (SP-PV)', 'FontSize', 12);
ylabel('Probability Density', 'FontSize', 12);
legend('FontSize', 10); 
grid on;
set(gca, 'FontSize', 10);
saveas(fig, 'error_distributions.png');

% 4) Phase portraits
fig = figure('Position', [100, 100, 800, 500], 'Name', 'Phase Portraits');
hold on;
colors = {'r', 'g', 'b'};
for k = 1:nTanks
    plot(pv{k}, sp{k}-pv{k}, '.', 'DisplayName', tank_names{k}, 'Color', colors{k}, 'MarkerSize', 8);
end
title('Phase Portrait (PV vs Error)', 'FontSize', 14, 'FontWeight', 'bold'); 
xlabel('Process Variable', 'FontSize', 12); 
ylabel('Error (SP-PV)', 'FontSize', 12); 
legend('FontSize', 10); 
grid on;
set(gca, 'FontSize', 10);
saveas(fig, 'phase_portraits.png');

% 5) Cross-correlation heatmap
fig = figure('Position', [100, 100, 700, 600], 'Name', 'Cross-correlation Matrix');
imagesc(XcorrMat); 
colorbar; 
xticks(1:nTanks); 
yticks(1:nTanks); 
xticklabels(tank_names); 
yticklabels(tank_names);
title('Max Cross-correlation Between Tanks', 'FontSize', 14, 'FontWeight', 'bold');
xlabel('Tank', 'FontSize', 12);
ylabel('Tank', 'FontSize', 12);
axis square;
set(gca, 'FontSize', 10);
saveas(fig, 'cross_correlation.png');

% 6) Coherence matrix heatmap
fig = figure('Position', [100, 100, 700, 600], 'Name', 'Coherence Matrix');
imagesc(CoherMat); 
colorbar; 
xticks(1:nTanks); 
yticks(1:nTanks); 
xticklabels(tank_names); 
yticklabels(tank_names);
title('Mean Coherence Between Tanks', 'FontSize', 14, 'FontWeight', 'bold');
xlabel('Tank', 'FontSize', 12);
ylabel('Tank', 'FontSize', 12);
axis square;
set(gca, 'FontSize', 10);
saveas(fig, 'coherence_matrix.png');

% 7) 3D surface error
fig = figure('Position', [100, 100, 900, 700], 'Name', '3D Error Surface');
[Xt, Yt] = meshgrid(time, 1:nTanks);
surf(Xt, Yt, ErrMat', 'EdgeColor', 'none'); 
view(45, 30); 
colorbar;
yticks(1:nTanks); 
yticklabels(tank_names); 
title('Error Surface (SP-PV)', 'FontSize', 14, 'FontWeight', 'bold'); 
xlabel('Time (s)', 'FontSize', 12); 
ylabel('Tank', 'FontSize', 12);
zlabel('Error (SP-PV)', 'FontSize', 12);
set(gca, 'FontSize', 10);
saveas(fig, '3d_error_surface.png');

% 8) Resilience metrics
fig = figure('Position', [100, 100, 1200, 400], 'Name', 'Resilience Metrics');

subplot(1, 3, 1);
bar([Results.RecoveryTime_s]); 
set(gca, 'XTickLabel', tank_names, 'FontSize', 10); 
title('Average Recovery Time', 'FontSize', 12, 'FontWeight', 'bold'); 
ylabel('Time (s)', 'FontSize', 10); 
grid on;

subplot(1, 3, 2);
bar([Results.DisturbanceMag]); 
set(gca, 'XTickLabel', tank_names, 'FontSize', 10); 
title('Disturbance Magnitude', 'FontSize', 12, 'FontWeight', 'bold'); 
ylabel('Magnitude', 'FontSize', 10); 
grid on;

subplot(1, 3, 3);
bar([Results.ResilienceIndex]); 
set(gca, 'XTickLabel', tank_names, 'FontSize', 10); 
title('Resilience Index', 'FontSize', 12, 'FontWeight', 'bold'); 
ylabel('Index', 'FontSize', 10); 
grid on;

saveas(fig, 'resilience_metrics.png');

% 9) Error time series overlay
fig = figure('Position', [100, 100, 900, 500], 'Name', 'Error Time Series');
hold on;
colors = {'r', 'g', 'b'};
for k = 1:nTanks
    plot(time, sp{k}-pv{k}, 'LineWidth', 1.5, 'DisplayName', tank_names{k}, 'Color', colors{k});
end
legend('FontSize', 10, 'Location', 'best'); 
title('Error Time Series (SP-PV)', 'FontSize', 14, 'FontWeight', 'bold'); 
xlabel('Time (s)', 'FontSize', 12); 
ylabel('Error (SP-PV)', 'FontSize', 12); 
grid on;
set(gca, 'FontSize', 10);
saveas(fig, 'error_timeseries.png');

% 10) Network graph
fig = figure('Position', [100, 100, 700, 600], 'Name', 'Interaction Network');
% Create a symmetric adjacency matrix for the graph
adjMatrix = (XcorrMat + XcorrMat')/2; % Ensure symmetry
adjMatrix = adjMatrix - diag(diag(adjMatrix)); % Remove self-connections
G = graph(adjMatrix, tank_names);
p = plot(G, 'Layout', 'force', 'NodeLabel', tank_names, 'MarkerSize', 10, 'LineWidth', 2);
p.NodeColor = [0.8, 0.2, 0.2];
p.EdgeColor = [0.2, 0.2, 0.8];
p.MarkerSize = 15;
p.EdgeLabel = arrayfun(@(x) sprintf('%.3f', x), G.Edges.Weight, 'UniformOutput', false);
title('Three-Tank Interaction Network', 'FontSize', 14, 'FontWeight', 'bold');
set(gca, 'FontSize', 10);
saveas(fig, 'interaction_network.png');

% 11) Performance metrics comparison
fig = figure('Position', [100, 100, 1200, 800], 'Name', 'Performance Metrics Comparison');

metrics_to_plot = {'IAE', 'Overshoot_pct', 'SettlingTime_s', 'EntropyPV', 'ResilienceIndex', 'MV_Energy'};
metric_titles = {'IAE', 'Overshoot (%)', 'Settling Time (s)', 'Entropy', 'Resilience Index', 'MV Energy'};

for i = 1:length(metrics_to_plot)
    subplot(2, 3, i);
    bar([Results.(metrics_to_plot{i})]); 
    set(gca, 'XTickLabel', tank_names, 'FontSize', 10); 
    title(metric_titles{i}, 'FontSize', 12, 'FontWeight', 'bold'); 
    grid on;
end

saveas(fig, 'performance_metrics.png');

%% ---------- Export CSV summary ----------
writetable(ResultsTable, 'mega_tank_summary.csv');
fprintf('Summary CSV saved: mega_tank_summary.csv\n');

fprintf('Analysis complete! All plots saved as individual PNG files.\n');

%% ---------- Helper functions ----------

function fd = higuchi_fd(x, kmax)
    % Higuchi fractal dimension calculation
    x = x(:);
    N = length(x);
    kmax = min(kmax, N-1);
    
    Lk = zeros(kmax, 1);
    for k = 1:kmax
        Lm_sum = 0;
        for m = 1:k
            idx = m:k:N;
            if numel(idx) < 2
                Lm = 0;
            else
                Lm = sum(abs(diff(x(idx)))) * (N-1) / (floor((N-m)/k)*k);
            end
            Lm_sum = Lm_sum + Lm;
        end
        Lk(k) = Lm_sum / k;
    end
    
    % Linear fit of log(Lk) vs log(1/k)
    kvec = 1:kmax;
    p = polyfit(log(1./kvec(:)), log(Lk(:) + eps), 1);
    fd = p(1);
end

function Lexp = estimate_lyapunov(x, dt)
    % Simplified Rosenstein algorithm for Lyapunov exponent
    x = x(:);
    N = length(x);
    
    if N < 100
        Lexp = NaN;
        return;
    end
    
    % Simple approach: use difference of logs of consecutive distances
    dists = abs(diff(x));
    valid_dists = dists > 0;
    
    if sum(valid_dists) < 10
        Lexp = NaN;
        return;
    end
    
    log_dists = log(dists(valid_dists));
    time_vec = (1:length(log_dists))' * dt;
    
    % Fit a line to the log distances
    p = polyfit(time_vec, log_dists, 1);
    Lexp = p(1);
end

function [recoveryTimes, distMags] = compute_recovery_and_disturbance(sp, pv, time, settleBand)
    % Detect setpoint changes and compute recovery metrics
    recoveryTimes = [];
    distMags = [];
    
    % Find significant changes in setpoint
    dsp = diff(sp);
    threshold = 0.1 * max(abs(dsp));
    changePoints = find(abs(dsp) > threshold) + 1;
    
    for i = 1:min(5, length(changePoints))  % Limit to first 5 changes
        cp = changePoints(i);
        if cp >= length(time)
            continue;
        end
        
        % Disturbance magnitude
        distMags(end+1) = abs(sp(cp) - sp(cp-1));
        
        % Find when system returns to within settling band
        error = abs(pv(cp:end) - sp(cp:end));
        inSettle = error < settleBand;
        
        settledPoint = find(inSettle, 1, 'first');
        if ~isempty(settledPoint)
            recoveryTimes(end+1) = time(cp + settledPoint - 1) - time(cp);
        end
    end
end