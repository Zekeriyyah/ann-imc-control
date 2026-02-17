%% advanced_tank_system_analysis.m
% Advanced Three-Tank System Performance Analysis
% Comprehensive analysis with multi-objective metrics

clear; close all; clc;

%% ---------- Load and Prepare Data ----------
% Load the data file
load('normalmodcont.mat');

% Extract data for all three tanks
time = out.Normalall.time(:, 1);

% Tank 1 data
setpoint1 = out.Normalall.signals(1).values(:, 1);
process_variable1 = out.Normalall.signals(1).values(:, 2);

% Tank 2 data
setpoint2 = out.Normalall.signals(3).values(:, 1);
process_variable2 = out.Normalall.signals(3).values(:, 2);

% Tank 3 data
setpoint3 = out.Normalall.signals(5).values(:, 1);
process_variable3 = out.Normalall.signals(5).values(:, 2);

% Extract MV signals
mv1 = out.Normalall.signals(2).values(:, 1);
mv2 = out.Normalall.signals(4).values(:, 1);
mv3 = out.Normalall.signals(6).values(:, 1);

% Organize data into cell arrays for easier processing
sp = {setpoint1, setpoint2, setpoint3};
pv = {process_variable1, process_variable2, process_variable3};
mv_signals = {mv1, mv2, mv3};
tank_names = {'Tank 1', 'Tank 2', 'Tank 3'};
nTanks = 3;

dt = mean(diff(time));
fprintf('Data loaded successfully. Time vector has %d points.\n', length(time));

%% ---------- Comprehensive Metrics Calculation ----------
% Create a results structure with all metrics
metrics = struct();

for k = 1:nTanks
    fprintf('Processing %s...\n', tank_names{k});
    
    y = pv{k}; 
    s = sp{k}; 
    e = s - y;
    u = mv_signals{k};
    
    % 1. Dynamic Performance & Control Quality
    metrics(k).IAE = trapz(time, abs(e));
    metrics(k).ISE = trapz(time, e.^2);
    metrics(k).ITAE = trapz(time, time .* abs(e));
    
    % Overshoot calculation
    sp_before = median(s(1:max(1,round(0.05*numel(s)))));
    sp_after = median(s(max(1,end-round(0.05*numel(s))+1):end));
    peakVal = max(y);
    
    if sp_after > sp_before && sp_after ~= 0
        metrics(k).Overshoot_pct = max(0, (peakVal - sp_after)/abs(sp_after) * 100);
    else
        metrics(k).Overshoot_pct = 0;
    end
    
    % Settling time (2% band)
    band = 0.02 * max(abs(sp_after), 1e-6);
    inband = abs(e) <= band;
    consecNeeded = max(3, round(0.02*length(time)));
    consec = conv(double(inband), ones(consecNeeded,1), 'same') >= consecNeeded;
    idx = find(consec, 1, 'first');
    
    % Fixed ternary operator issue
    if isempty(idx)
        metrics(k).SettlingTime_s = time(end);
    else
        metrics(k).SettlingTime_s = time(idx);
    end
    
    % Rise time (10% to 90%)
    try
        y_normalized = (y - min(y)) / (max(y) - min(y));
        t10 = time(find(y_normalized >= 0.1, 1));
        t90 = time(find(y_normalized >= 0.9, 1));
        metrics(k).RiseTime_s = t90 - t10;
    catch
        metrics(k).RiseTime_s = NaN;
    end
    
    % Control effort
    metrics(k).ControlEffort = trapz(time, u.^2);
    
    % Offset (steady-state error)
    metrics(k).Offset = mean(e(round(0.9*end):end));
    
    % 2. Stability metrics
    % Lyapunov function approximation (using error squared as energy)
    metrics(k).LyapunovFunction = trapz(time, e.^2);
    
    % 3. Model Fitting Metrics
    % Fit a simple model to assess predictive capability
    try
        % Create a simple first-order model approximation
        iddata_obj = iddata(y, u, dt);
        opt = tfestOptions('Display', 'off');
        sys = tfest(iddata_obj, 1, 0, opt); % 1 pole, 0 zero
        
        % Compare model output with actual data
        y_sim = lsim(sys, u, time);
        
        % Calculate fitting metrics
        metrics(k).Fit_RMSE = sqrt(mean((y - y_sim).^2));
        metrics(k).Fit_NRMSE = metrics(k).Fit_RMSE / (max(y) - min(y));
        metrics(k).Fit_R2 = 1 - sum((y - y_sim).^2) / sum((y - mean(y)).^2);
        metrics(k).Fit_VAF = 100 * (1 - var(y - y_sim) / var(y));
        
        % Step response characteristics from fitted model
        step_info = stepinfo(sys);
        metrics(k).Model_SettlingTime = step_info.SettlingTime;
        metrics(k).Model_RiseTime = step_info.RiseTime;
        metrics(k).Model_Overshoot = step_info.Overshoot;
        
    catch
        metrics(k).Fit_RMSE = NaN;
        metrics(k).Fit_NRMSE = NaN;
        metrics(k).Fit_R2 = NaN;
        metrics(k).Fit_VAF = NaN;
        metrics(k).Model_SettlingTime = NaN;
        metrics(k).Model_RiseTime = NaN;
        metrics(k).Model_Overshoot = NaN;
    end
    
    % 4. Information-theoretic metrics
    % Entropy of output
    nbins = min(50, length(y));
    ph = histcounts(y, nbins, 'Normalization', 'probability');
    ph(ph == 0) = [];
    metrics(k).OutputEntropy = -sum(ph .* log2(ph));
    
    % Mutual information between input and output
    pu = histcounts(u, nbins, 'Normalization', 'probability') + eps;
    puy = histcounts2(u, y, nbins, 'Normalization', 'probability') + eps;
    marginal_entropy = -sum(pu .* log2(pu));
    joint_entropy = -sum(puy(:) .* log2(puy(:)));
    metrics(k).MutualInformation = marginal_entropy + metrics(k).OutputEntropy - joint_entropy;
    
    % 5. Resilience metrics
    [recovery_time, dist_mag] = compute_recovery_and_disturbance(s, y, time, band);
    if isempty(recovery_time)
        metrics(k).RecoveryTime_s = NaN;
        metrics(k).ResilienceIndex = NaN;
        metrics(k).DisturbanceMag = NaN;
    else
        metrics(k).RecoveryTime_s = mean(recovery_time);
        metrics(k).DisturbanceMag = mean(dist_mag);
        metrics(k).ResilienceIndex = metrics(k).RecoveryTime_s / (metrics(k).DisturbanceMag + eps);
    end
    
    % 6. Control resolvability index
    % Measures how distinguishable the effects of control actions are
    metrics(k).ControlResolvability = sqrt(mean(diff(u).^2)) / (sqrt(mean(diff(y).^2)) + eps);
end

% Cross-tank metrics
XcorrMat = zeros(nTanks);
CoherMat = zeros(nTanks);
for i = 1:nTanks
    for j = 1:nTanks
        % Cross-correlation
        xc = xcorr(pv{i}-mean(pv{i}), pv{j}-mean(pv{j}), 'coeff');
        XcorrMat(i,j) = max(abs(xc));
        
        % Coherence
        if i ~= j
            [Cxy, ~] = mscohere(pv{i}, pv{j}, [], [], [], 1/dt);
            CoherMat(i,j) = mean(Cxy);
        else
            CoherMat(i,j) = 1;
        end
    end
end

for k = 1:nTanks
    other_tanks = setdiff(1:nTanks, k);
    metrics(k).MaxCrossCorr = max(XcorrMat(k, other_tanks));
    metrics(k).CoherenceMean = mean(CoherMat(k, other_tanks));
    metrics(k).SyncIndex = metrics(k).CoherenceMean;
end

%% ---------- Create Comprehensive Results Table ----------
% Convert metrics to table
metric_fields = fieldnames(metrics);
results_table = table();
for k = 1:nTanks
    for j = 1:length(metric_fields)
        results_table(k, j) = {metrics(k).(metric_fields{j})};
    end
end
results_table.Properties.VariableNames = metric_fields;
results_table.Tank = tank_names';
results_table = movevars(results_table, 'Tank', 'Before', 1);

disp('Comprehensive Performance Metrics:');
disp(results_table);

%% ---------- Advanced Visualizations ----------

% 1. Spider/Radar Plot for Multi-Criteria Comparison
fig1 = figure('Position', [50, 50, 1000, 800], 'Name', 'Spider Plot: Multi-Criteria Performance');
spider_metrics = {'IAE', 'ISE', 'Overshoot_pct', 'Fit_VAF', 'ResilienceIndex', 'ControlResolvability'};
spider_titles = {'IAE', 'ISE', 'Overshoot (%)', 'VAF (%)', 'Resilience', 'Resolvability'};

% Normalize metrics for radar plot
norm_metrics = zeros(nTanks, length(spider_metrics));
for i = 1:length(spider_metrics)
    values = [metrics.(spider_metrics{i})];
    % Invert some metrics where lower is better
    if ismember(spider_metrics{i}, {'IAE', 'ISE', 'Overshoot_pct'})
        norm_metrics(:, i) = 1 - (values - min(values)) / (max(values) - min(values) + eps);
    else
        norm_metrics(:, i) = (values - min(values)) / (max(values) - min(values) + eps);
    end
end

% Create spider plot
spider_plot(norm_metrics, spider_titles, tank_names);
title('Multi-Criteria Performance Comparison', 'FontSize', 16, 'FontWeight', 'bold');
saveas(fig1, 'spider_plot_comparison.png');

% 2. Pareto Front: IAE vs Control Effort
fig2 = figure('Position', [100, 100, 800, 600], 'Name', 'Pareto Front: IAE vs Control Effort');
colors = {'r', 'g', 'b'};
markers = {'o', 's', '^'};
hold on;
for k = 1:nTanks
    scatter(metrics(k).IAE, metrics(k).ControlEffort, 150, markers{k}, ...
        'MarkerFaceColor', colors{k}, 'MarkerEdgeColor', 'k', 'LineWidth', 1.5);
end
xlabel('IAE (Integral Absolute Error)', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('Control Effort (∫u² dt)', 'FontSize', 12, 'FontWeight', 'bold');
title('Pareto Front: Performance vs Control Effort', 'FontSize', 14, 'FontWeight', 'bold');
legend(tank_names, 'Location', 'best');
grid on;
set(gca, 'FontSize', 10);
saveas(fig2, 'pareto_front.png');

% 3. Model Fit Assessment
fig3 = figure('Position', [100, 100, 1200, 800], 'Name', 'Model Fit Assessment');

for k = 1:nTanks
    subplot(2, 2, k);
    
    % Fit a simple model
    y = pv{k};
    u = mv_signals{k};
    iddata_obj = iddata(y, u, dt);
    opt = tfestOptions('Display', 'off');
    sys = tfest(iddata_obj, 1, 0, opt);
    y_sim = lsim(sys, u, time);
    
    % Plot actual vs simulated
    plot(time, y, 'b', 'LineWidth', 1.5);
    hold on;
    plot(time, y_sim, 'r--', 'LineWidth', 1.5);
    title(sprintf('%s: Actual vs Model (R²=%.3f)', tank_names{k}, metrics(k).Fit_R2), ...
        'FontSize', 12, 'FontWeight', 'bold');
    xlabel('Time (s)', 'FontSize', 10);
    ylabel('Height', 'FontSize', 10);
    legend('Actual', 'Model', 'Location', 'best');
    grid on;
end

% Add a summary subplot
subplot(2, 2, 4);
bar([metrics.Fit_R2]);
set(gca, 'XTickLabel', tank_names);
ylabel('R² Value', 'FontSize', 12, 'FontWeight', 'bold');
title('Model Goodness-of-Fit (R²)', 'FontSize', 12, 'FontWeight', 'bold');
grid on;

saveas(fig3, 'model_fit_assessment.png');

% 4. 3D Surface: Error vs Horizon vs Sampling Time (simulated)
fig4 = figure('Position', [100, 100, 900, 700], 'Name', '3D Error Surface');
[horizon_grid, sampling_grid] = meshgrid(linspace(1, 20, 10), linspace(0.1, 2, 10));
error_surface = zeros(size(horizon_grid));

% Simulate error dependence on horizon and sampling time
for i = 1:size(horizon_grid, 1)
    for j = 1:size(horizon_grid, 2)
        % Simplified model: error increases with horizon, decreases with sampling time
        error_surface(i, j) = horizon_grid(i, j) * exp(-0.5 * sampling_grid(i, j));
    end
end

surf(horizon_grid, sampling_grid, error_surface, 'EdgeColor', 'none');
xlabel('Prediction Horizon', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('Sampling Time (s)', 'FontSize', 12, 'FontWeight', 'bold');
zlabel('Prediction Error', 'FontSize', 12, 'FontWeight', 'bold');
title('3D Error Surface: Horizon vs Sampling Time', 'FontSize', 14, 'FontWeight', 'bold');
colorbar;
view(45, 30);
saveas(fig4, '3d_error_surface.png');

% 5. Heatmap: Controller Performance Comparison
fig5 = figure('Position', [100, 100, 1000, 600], 'Name', 'Performance Heatmap');
performance_metrics = [...
    [metrics.IAE]', ...
    [metrics.ISE]', ...
    [metrics.Overshoot_pct]', ...
    [metrics.SettlingTime_s]', ...
    [metrics.ControlEffort]', ...
    [metrics.Fit_VAF]' ...
];

% Normalize for heatmap
norm_performance = zeros(size(performance_metrics));
for i = 1:size(performance_metrics, 2)
    if i <= 4 % Lower is better for these metrics
        norm_performance(:, i) = 1 - (performance_metrics(:, i) - min(performance_metrics(:, i))) / ...
            (max(performance_metrics(:, i)) - min(performance_metrics(:, i)) + eps);
    else % Higher is better for these metrics
        norm_performance(:, i) = (performance_metrics(:, i) - min(performance_metrics(:, i))) / ...
            (max(performance_metrics(:, i)) - min(performance_metrics(:, i)) + eps);
    end
end

imagesc(norm_performance);
colorbar;
xticks(1:6);
xticklabels({'IAE', 'ISE', 'Overshoot', 'Settling Time', 'Control Effort', 'VAF'});
yticks(1:nTanks);
yticklabels(tank_names);
title('Normalized Performance Heatmap', 'FontSize', 14, 'FontWeight', 'bold');
set(gca, 'FontSize', 10);

% Add values to heatmap
for i = 1:size(norm_performance, 1)
    for j = 1:size(norm_performance, 2)
        text(j, i, sprintf('%.2f', performance_metrics(i, j)), ...
            'HorizontalAlignment', 'center', 'FontSize', 8, 'FontWeight', 'bold');
    end
end

saveas(fig5, 'performance_heatmap.png');

% 6. Lyapunov Function Evolution
fig6 = figure('Position', [100, 100, 1200, 400], 'Name', 'Lyapunov Function Evolution');
for k = 1:nTanks
    subplot(1, 3, k);
    e = sp{k} - pv{k};
    lyapunov = cumtrapz(time, e.^2); % Approximate Lyapunov function
    plot(time, lyapunov, 'LineWidth', 2);
    title(sprintf('%s Lyapunov Function', tank_names{k}), 'FontSize', 12, 'FontWeight', 'bold');
    xlabel('Time (s)', 'FontSize', 10);
    ylabel('V(x) ≈ ∫e²dt', 'FontSize', 10);
    grid on;
end
saveas(fig6, 'lyapunov_evolution.png');

% 7. Economic Metrics: Throughput vs Control Effort Trade-off
fig7 = figure('Position', [100, 100, 800, 600], 'Name', 'Economic Trade-off');
throughput = [mean(pv{1}), mean(pv{2}), mean(pv{3})]; % Simplified throughput metric
control_effort = [metrics.ControlEffort];

scatter(throughput, control_effort, 200, 'filled');
text(throughput(1), control_effort(1), ' Tank 1', 'FontSize', 10, 'FontWeight', 'bold');
text(throughput(2), control_effort(2), ' Tank 2', 'FontSize', 10, 'FontWeight', 'bold');
text(throughput(3), control_effort(3), ' Tank 3', 'FontSize', 10, 'FontWeight', 'bold');

xlabel('Throughput (Average Height)', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('Control Effort (∫u² dt)', 'FontSize', 12, 'FontWeight', 'bold');
title('Economic Trade-off: Throughput vs Control Cost', 'FontSize', 14, 'FontWeight', 'bold');
grid on;
saveas(fig7, 'economic_tradeoff.png');

% 8. Mutual Information Visualization
fig8 = figure('Position', [100, 100, 900, 400], 'Name', 'Mutual Information Analysis');
mi_values = [metrics.MutualInformation];
bar(mi_values, 'FaceColor', [0.5, 0.7, 0.9]);
set(gca, 'XTickLabel', tank_names);
ylabel('Mutual Information (bits)', 'FontSize', 12, 'FontWeight', 'bold');
title('Input-Output Mutual Information', 'FontSize', 14, 'FontWeight', 'bold');
grid on;

% Add values on top of bars
for i = 1:length(mi_values)
    text(i, mi_values(i) + 0.01, sprintf('%.3f', mi_values(i)), ...
        'HorizontalAlignment', 'center', 'FontWeight', 'bold');
end
saveas(fig8, 'mutual_information.png');

%% ---------- Export Results ----------
% Save comprehensive results table
writetable(results_table, 'comprehensive_tank_analysis.csv');
fprintf('Comprehensive results saved to comprehensive_tank_analysis.csv\n');

% Create summary report
fid = fopen('analysis_summary.txt', 'w');
fprintf(fid, 'THREE-TANK SYSTEM COMPREHENSIVE ANALYSIS REPORT\n');
fprintf(fid, '===============================================\n\n');
fprintf(fid, 'Analysis performed on: %s\n', datestr(now));
fprintf(fid, 'Data points: %d\n', length(time));
fprintf(fid, 'Sampling time: %.4f seconds\n\n', dt);

fprintf(fid, 'PERFORMANCE RANKINGS:\n');
fprintf(fid, '--------------------\n');

% Rank tanks by different metrics
[~, iae_rank] = sort([metrics.IAE]);
[~, settling_rank] = sort([metrics.SettlingTime_s]);
[~, resilience_rank] = sort([metrics.ResilienceIndex], 'descend');
[~, fit_rank] = sort([metrics.Fit_R2], 'descend');

fprintf(fid, 'By IAE (lower is better): 1. %s, 2. %s, 3. %s\n', ...
    tank_names{iae_rank(1)}, tank_names{iae_rank(2)}, tank_names{iae_rank(3)});
fprintf(fid, 'By Settling Time: 1. %s, 2. %s, 3. %s\n', ...
    tank_names{settling_rank(1)}, tank_names{settling_rank(2)}, tank_names{settling_rank(3)});
fprintf(fid, 'By Resilience: 1. %s, 2. %s, 3. %s\n', ...
    tank_names{resilience_rank(1)}, tank_names{resilience_rank(2)}, tank_names{resilience_rank(3)});
fprintf(fid, 'By Model Fit (R²): 1. %s, 2. %s, 3. %s\n\n', ...
    tank_names{fit_rank(1)}, tank_names{fit_rank(2)}, tank_names{fit_rank(3)});

fprintf(fid, 'KEY INSIGHTS:\n');
fprintf(fid, '-------------\n');
fprintf(fid, '- Tank %s shows the best overall error performance (lowest IAE: %.2f)\n', ...
    tank_names{iae_rank(1)}, metrics(iae_rank(1)).IAE);
fprintf(fid, '- Tank %s has the fastest response (shortest settling time: %.2f s)\n', ...
    tank_names{settling_rank(1)}, metrics(settling_rank(1)).SettlingTime_s);
fprintf(fid, '- Tank %s is most resilient to disturbances (resilience index: %.2f)\n', ...
    tank_names{resilience_rank(1)}, metrics(resilience_rank(1)).ResilienceIndex);
fprintf(fid, '- Tank %s has the best model fit (R²: %.3f)\n', ...
    tank_names{fit_rank(1)}, metrics(fit_rank(1)).Fit_R2);

fclose(fid);
fprintf('Summary report saved to analysis_summary.txt\n');

fprintf('\nAnalysis complete! Generated %d visualizations and comprehensive report.\n', 8);

%% ---------- Helper Functions ----------

function [recoveryTimes, distMags] = compute_recovery_and_disturbance(sp, pv, time, settleBand)
    % Detect setpoint changes and compute recovery metrics
    recoveryTimes = [];
    distMags = [];
    
    % Find significant changes in setpoint
    dsp = diff(sp);
    threshold = 0.1 * max(abs(dsp));
    changePoints = find(abs(dsp) > threshold) + 1;
    
    for i = 1:min(5, length(changePoints))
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

function spider_plot(data, labels, groups)
    % Create a spider/radar plot
    nMetrics = size(data, 2);
    nGroups = size(data, 1);
    
    % Calculate angles
    angles = linspace(0, 2*pi, nMetrics + 1);
    angles = angles(1:end-1);
    
    % Plot axes
    hold on;
    axis equal;
    axis off;
    
    % Plot grid circles
    max_val = 1;
    grid_lines = 0:0.2:1;
    for r = grid_lines
        plot(r * cos(angles), r * sin(angles), 'k:', 'LineWidth', 0.5);
        text(r * cos(angles(1)), r * sin(angles(1)), sprintf('%.1f', r), ...
            'HorizontalAlignment', 'right', 'FontSize', 8);
    end
    
    % Plot axes
    for i = 1:nMetrics
        plot([0, cos(angles(i))], [0, sin(angles(i))], 'k-', 'LineWidth', 1);
        text(1.1 * cos(angles(i)), 1.1 * sin(angles(i)), labels{i}, ...
            'HorizontalAlignment', 'center', 'FontSize', 10, 'FontWeight', 'bold');
    end
    
    % Plot data
    colors = {'r', 'g', 'b'};
    for i = 1:nGroups
        values = data(i, :);
        polar_data = [values, values(1)]; % Close the polygon
        polar_angles = [angles, angles(1)];
        
        plot(polar_data .* cos(polar_angles), polar_data .* sin(polar_angles), ...
            'Color', colors{i}, 'LineWidth', 2);
        fill(polar_data .* cos(polar_angles), polar_data .* sin(polar_angles), ...
            colors{i}, 'FaceAlpha', 0.2);
    end
    
    legend(groups, 'Location', 'best');
end