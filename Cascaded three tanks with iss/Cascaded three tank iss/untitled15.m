%% Robust Multi-Controller Performance Analysis for Cascaded Three-Tank System
% Comprehensive comparison of Normal LSTM, ISS LSTM, and Improved ISS LSTM
% Professor of Chemical Engineering - Process System Engineering Analysis

clear; close all; clc;

%% Controller and System Configuration
Controllers = {'Normal LSTM', 'ISS LSTM', 'Improved ISS LSTM'};
TankNames = {'Tank 1', 'Tank 2', 'Tank 3'};
nControllers = length(Controllers);
nTanks = length(TankNames);

%% Load and Process Data for All Controllers
controllerData = cell(nControllers, 1);

for c = 1:nControllers
    fprintf('Loading data for %s...\n', Controllers{c});
    
    try
        switch Controllers{c}
            case 'Normal LSTM'
                load('normalmodcont.mat');
                dataStruct = out.Normalall;
            case 'ISS LSTM'
                load('iiss.mat');
                dataStruct = out.iisslstm;
            case 'Improved ISS LSTM'
                load('improved.mat');
                dataStruct = out.impiisslstm;
        end
        
        % Extract time and signals
        time = dataStruct.time(:, 1);
        dt = mean(diff(time));
        
        % Initialize storage
        SP = cell(nTanks, 1);
        PV = cell(nTanks, 1);
        MV = cell(nTanks, 1);
        
        for k = 1:nTanks
            SP{k} = dataStruct.signals(2*(k-1)+1).values(:, 1);
            PV{k} = dataStruct.signals(2*(k-1)+1).values(:, 2);
            
            % Try to extract MV if available
            if length(dataStruct.signals) >= 2*k
                MV{k} = dataStruct.signals(2*k).values(:, 1);
            else
                MV{k} = [];
            end
        end
        
        controllerData{c} = struct('time', time, 'SP', {SP}, 'PV', {PV}, 'MV', {MV}, 'dt', dt);
        
    catch ME
        fprintf('Error loading data for %s: %s\n', Controllers{c}, ME.message);
        % Create empty structure to prevent further errors
        controllerData{c} = struct('time', [], 'SP', {{}}, 'PV', {{}}, 'MV', {{}}, 'dt', NaN);
    end
end

%% Comprehensive Performance Metrics Calculation
metricsList = {
    'IAE', 'ISE', 'ITAE', 'Overshoot_pct', 'SettlingTime_s', ...
    'RiseTime_s', 'SteadyStateError', 'VariancePV', ...
    'EntropyPV', 'FractalDim', 'HinfErr', 'ResilienceIndex', ...
    'RecoveryTime_s', 'MV_Energy', 'MV_Variation', 'FIT', ...
    'SkewnessPV', 'KurtosisPV', 'SNR_PV', 'ExpFitTimeConst', ...
    'OscillationIndex', 'RobustnessIndex'
};

% Initialize results structure
Results = struct();
for m = 1:length(metricsList)
    Results.(metricsList{m}) = NaN(nControllers, nTanks);
end

% Additional metrics storage
CrossMetrics = struct();
CrossMetrics.CrossCorrelation = NaN(nControllers, nTanks, nTanks);
CrossMetrics.Coherence = NaN(nControllers, nTanks, nTanks);
CrossMetrics.InteractionIndex = NaN(nControllers, 1);

% Calculate metrics for each controller
for c = 1:nControllers
    data = controllerData{c};
    time = data.time;
    SP = data.SP;
    PV = data.PV;
    MV = data.MV;
    dt = data.dt;
    
    % Skip if no data
    if isempty(time) || isempty(SP) || isempty(PV)
        fprintf('Skipping %s due to missing data\n', Controllers{c});
        continue;
    end
    
    % Calculate per-tank metrics
    for k = 1:nTanks
        if length(SP{k}) == length(time) && length(PV{k}) == length(time)
            metrics = calculateComprehensiveMetrics(time, SP{k}, PV{k}, MV{k}, dt);
            
            for m = 1:length(metricsList)
                if isfield(metrics, metricsList{m})
                    Results.(metricsList{m})(c, k) = metrics.(metricsList{m});
                end
            end
        else
            fprintf('Data length mismatch for %s, %s\n', Controllers{c}, TankNames{k});
        end
    end
    
    % Calculate cross-tank interaction metrics
    try
        [crossCorr, coherence] = calculateInteractionMetrics(PV, data.dt);
        CrossMetrics.CrossCorrelation(c, :, :) = crossCorr;
        CrossMetrics.Coherence(c, :, :) = coherence;
        
        % Overall interaction index (average off-diagonal coherence)
        cohMatrix = squeeze(CrossMetrics.Coherence(c, :, :));
        CrossMetrics.InteractionIndex(c) = mean(cohMatrix(~eye(nTanks)), 'omitnan');
    catch
        fprintf('Error calculating interaction metrics for %s\n', Controllers{c});
    end
end

%% FIT Calculation (Normalized)
FIT = NaN(nControllers, nTanks);
epsilon = 1e-6;

for c = 1:nControllers
    data = controllerData{c};
    SP = data.SP;
    PV = data.PV;
    
    for k = 1:nTanks
        if ~isempty(SP{k}) && ~isempty(PV{k}) && length(SP{k}) == length(PV{k})
            FIT(c, k) = (1 - norm(SP{k} - PV{k}) / (norm(SP{k}) + epsilon)) * 100;
        end
    end
end
Results.FIT = FIT;

%% Create Comprehensive Results Table
fprintf('\n=== COMPREHENSIVE CONTROLLER PERFORMANCE ANALYSIS ===\n');
fprintf('Cascaded Three-Tank System - Process Control Evaluation\n\n');

% Display key metrics table
keyMetrics = {'IAE', 'Overshoot_pct', 'SettlingTime_s', 'FIT', 'MV_Energy', 'ResilienceIndex'};
fprintf('Key Performance Metrics:\n');
fprintf('Controller\t\tTank\tIAE\t\tOvershoot(%%)\tSettlingTime(s)\tFIT(%%)\t\tMV Energy\tResilience\n');
fprintf('---------------------------------------------------------------------------------------------\n');

for c = 1:nControllers
    for k = 1:nTanks
        fprintf('%-15s\t%-8s\t%.2f\t\t%.1f\t\t%.1f\t\t%.1f\t\t%.1f\t\t%.3f\n', ...
            Controllers{c}, TankNames{k}, ...
            Results.IAE(c,k), Results.Overshoot_pct(c,k), ...
            Results.SettlingTime_s(c,k), Results.FIT(c,k), ...
            Results.MV_Energy(c,k), Results.ResilienceIndex(c,k));
    end
    fprintf('---------------------------------------------------------------------------------------------\n');
end

%% Statistical Significance Testing
fprintf('\n=== STATISTICAL SIGNIFICANCE ANALYSIS ===\n');

for k = 1:nTanks
    fprintf('\nTank %d - Performance Comparison:\n', k);
    
    % Compare IAE values
    normal_iae = Results.IAE(1,k);
    iss_iae = Results.IAE(2,k);
    improved_iae = Results.IAE(3,k);
    
    if ~isnan(normal_iae) && ~isnan(iss_iae)
        improvement_iss = ((normal_iae - iss_iae) / normal_iae) * 100;
        fprintf('  IAE Improvement ISS vs Normal: %.1f%%\n', improvement_iss);
    end
    
    if ~isnan(normal_iae) && ~isnan(improved_iae)
        improvement_improved = ((normal_iae - improved_iae) / normal_iae) * 100;
        fprintf('  IAE Improvement Improved vs Normal: %.1f%%\n', improvement_improved);
    end
    
    if ~isnan(iss_iae) && ~isnan(improved_iae)
        improvement_iss_vs_improved = ((iss_iae - improved_iae) / iss_iae) * 100;
        fprintf('  IAE Improvement Improved vs ISS: %.1f%%\n', improvement_iss_vs_improved);
    end
end

%% Create Comprehensive Visualization
createComprehensivePlots(controllerData, Results, CrossMetrics, Controllers, TankNames);

%% Save Results
save('ThreeTank_ControllerAnalysis_Results.mat', 'Results', 'CrossMetrics', 'Controllers', 'TankNames');

% Create results table for CSV export
resultsTable = table();
for c = 1:nControllers
    for k = 1:nTanks
        row = table();
        row.Controller = Controllers(c);
        row.Tank = TankNames(k);
        
        for m = 1:length(metricsList)
            row.(metricsList{m}) = Results.(metricsList{m})(c, k);
        end
        
        resultsTable = [resultsTable; row];
    end
end

writetable(resultsTable, 'ControllerPerformanceMetrics.csv');
fprintf('\nAnalysis complete. Results saved to files.\n');

%% Helper Functions
function metrics = calculateComprehensiveMetrics(time, sp, pv, mv, dt)
    % Calculate comprehensive performance metrics
    
    metrics = struct();
    
    % Check data validity
    if isempty(time) || isempty(sp) || isempty(pv) || length(sp) ~= length(pv) || length(sp) ~= length(time)
        return;
    end
    
    e = sp - pv;
    n = length(time);
    
    % Basic error integrals
    metrics.IAE = trapz(time, abs(e));
    metrics.ISE = trapz(time, e.^2);
    metrics.ITAE = trapz(time, time .* abs(e));
    
    % Step response characteristics
    sp_init = median(sp(1:max(1,round(0.05*n))));
    sp_final = median(sp(max(1,end-round(0.05*n)+1:end)));
    
    % Overshoot
    peak_val = max(pv);
    if sp_final > sp_init
        metrics.Overshoot_pct = max(0, (peak_val - sp_final) / abs(sp_final - sp_init) * 100);
    else
        metrics.Overshoot_pct = 0;
    end
    
    % Settling time (2% criterion)
    tol = 0.02 * abs(sp_final - sp_init);
    if tol < 1e-6
        tol = 0.02 * max(abs(pv));
    end
    
    settled_idx = find(abs(pv - sp_final) <= tol, 1, 'first');
    if isempty(settled_idx)
        metrics.SettlingTime_s = time(end);
    else
        metrics.SettlingTime_s = time(settled_idx);
    end
    
    % Rise time (10% to 90%)
    if sp_final > sp_init
        rise_10 = find(pv >= sp_init + 0.1*(sp_final-sp_init), 1, 'first');
        rise_90 = find(pv >= sp_init + 0.9*(sp_final-sp_init), 1, 'first');
        if ~isempty(rise_10) && ~isempty(rise_90)
            metrics.RiseTime_s = time(rise_90) - time(rise_10);
        else
            metrics.RiseTime_s = NaN;
        end
    else
        metrics.RiseTime_s = NaN;
    end
    
    % Steady-state error
    metrics.SteadyStateError = mean(e(round(0.8*n):end), 'omitnan');
    
    % Variability metrics
    metrics.VariancePV = var(pv, 'omitnan');
    
    % Entropy (measure of randomness)
    try
        nbins = min(50, n);
        ph = histcounts(pv, nbins, 'Normalization', 'probability');
        ph(ph == 0) = [];
        metrics.EntropyPV = -sum(ph .* log2(ph));
    catch
        metrics.EntropyPV = NaN;
    end
    
    % Fractal dimension (complexity measure)
    try
        metrics.FractalDim = higuchi_fd(e, 5);
    catch
        metrics.FractalDim = NaN;
    end
    
    % H-infinity norm proxy
    try
        Efft = abs(fft(e));
        metrics.HinfErr = max(Efft)/length(Efft);
    catch
        metrics.HinfErr = NaN;
    end
    
    % Resilience metrics
    band = tol;
    [recovery_times, dist_mags] = compute_recovery_and_disturbance(sp, pv, time, band);
    if ~isempty(recovery_times)
        metrics.RecoveryTime_s = mean(recovery_times, 'omitnan');
        metrics.ResilienceIndex = metrics.RecoveryTime_s / (mean(dist_mags, 'omitnan') + eps);
    else
        metrics.RecoveryTime_s = NaN;
        metrics.ResilienceIndex = NaN;
    end
    
    % Control effort metrics
    if ~isempty(mv) && length(mv) == length(time)
        metrics.MV_Energy = trapz(time, mv.^2);
        
        % MV Variation - handle different length issue
        mv_diff = diff(mv);
        if length(mv_diff) == length(time) - 1
            metrics.MV_Variation = trapz(time(2:end), mv_diff.^2);
        else
            metrics.MV_Variation = NaN;
        end
    else
        metrics.MV_Energy = NaN;
        metrics.MV_Variation = NaN;
    end
    
    % Statistical properties
    metrics.SkewnessPV = skewness(pv);
    metrics.KurtosisPV = kurtosis(pv);
    
    % Signal-to-noise ratio
    signal_power = var(pv, 'omitnan');
    noise_power = var(e, 'omitnan');
    metrics.SNR_PV = 10*log10(signal_power / (noise_power + eps));
    
    % Exponential fit time constant
    metrics.ExpFitTimeConst = estimateExpFitTimeConst(time, pv, sp_init, sp_final);
    
    % Oscillation index (based on zero-crossings)
    zero_crossings = sum(diff(sign(e)) ~= 0);
    metrics.OscillationIndex = zero_crossings / n;
    
    % Robustness index (inverse of sensitivity to disturbances)
    metrics.RobustnessIndex = 1 / (metrics.HinfErr + eps);
end

function [crossCorr, coherence] = calculateInteractionMetrics(PV, dt)
    % Calculate cross-tank interaction metrics
    
    nTanks = length(PV);
    crossCorr = zeros(nTanks);
    coherence = zeros(nTanks);
    
    for i = 1:nTanks
        for j = 1:nTanks
            if i == j
                crossCorr(i,j) = 1;
                coherence(i,j) = 1;
            else
                % Cross-correlation
                try
                    [xc, ~] = xcorr(PV{i}-mean(PV{i}, 'omitnan'), PV{j}-mean(PV{j}, 'omitnan'), 'coeff');
                    crossCorr(i,j) = max(abs(xc), [], 'omitnan');
                catch
                    crossCorr(i,j) = NaN;
                end
                
                % Coherence
                try
                    if dt > 0
                        [Cxy, ~] = mscohere(PV{i}, PV{j}, [], [], [], 1/dt);
                        coherence(i,j) = mean(Cxy, 'omitnan');
                    else
                        coherence(i,j) = NaN;
                    end
                catch
                    coherence(i,j) = NaN;
                end
            end
        end
    end
end

function createComprehensivePlots(controllerData, Results, CrossMetrics, Controllers, TankNames)
    % Create comprehensive visualization of results
    
    nControllers = length(Controllers);
    nTanks = length(TankNames);
    
    fig = figure('Position', [50, 50, 1800, 1200], 'Name', 'Comprehensive Controller Analysis', 'NumberTitle', 'off');
    
    % 1. Time Response Comparison
    for k = 1:min(3, nTanks)  % Plot first 3 tanks only
        subplot(4, 4, k);
        hold on;
        colors = lines(nControllers);
        has_data = false;
        
        for c = 1:nControllers
            data = controllerData{c};
            if ~isempty(data.time) && ~isempty(data.PV) && length(data.PV) >= k
                plot(data.time, data.PV{k}, 'LineWidth', 1.5, 'Color', colors(c,:), 'DisplayName', Controllers{c});
                has_data = true;
            end
        end
        
        if has_data
            plot(data.time, data.SP{k}, '--k', 'LineWidth', 1.5, 'DisplayName', 'Setpoint');
            title(sprintf('%s Response', TankNames{k}));
            xlabel('Time (s)');
            ylabel('Level');
            legend('Location', 'best');
            grid on;
        else
            title(sprintf('No data for %s', TankNames{k}));
        end
    end
    
    % 2. Performance Metrics Comparison
    subplot(4, 4, 4);
    bar(Results.FIT');
    set(gca, 'XTickLabel', TankNames);
    ylabel('FIT (%)');
    title('Controller FIT Performance');
    legend(Controllers, 'Location', 'best');
    grid on;
    
    % 3. IAE Comparison
    subplot(4, 4, 5);
    bar(Results.IAE');
    set(gca, 'XTickLabel', TankNames);
    ylabel('IAE');
    title('Integral Absolute Error');
    legend(Controllers, 'Location', 'best');
    grid on;
    
    % 4. Control Effort Comparison
    subplot(4, 4, 6);
    bar(Results.MV_Energy');
    set(gca, 'XTickLabel', TankNames);
    ylabel('Control Energy');
    title('Control Effort (MV Energy)');
    legend(Controllers, 'Location', 'best');
    grid on;
    
    % 5. Overshoot Comparison
    subplot(4, 4, 7);
    bar(Results.Overshoot_pct');
    set(gca, 'XTickLabel', TankNames);
    ylabel('Overshoot (%)');
    title('Maximum Overshoot');
    legend(Controllers, 'Location', 'best');
    grid on;
    
    % 6. Settling Time Comparison
    subplot(4, 4, 8);
    bar(Results.SettlingTime_s');
    set(gca, 'XTickLabel', TankNames);
    ylabel('Settling Time (s)');
    title('Settling Time');
    legend(Controllers, 'Location', 'best');
    grid on;
    
    % 7. Resilience Index
    subplot(4, 4, 9);
    bar(Results.ResilienceIndex');
    set(gca, 'XTickLabel', TankNames);
    ylabel('Resilience Index');
    title('System Resilience');
    legend(Controllers, 'Location', 'best');
    grid on;
    
    % 8. Coherence Comparison
    subplot(4, 4, 10);
    try
        coherence_data = squeeze(mean(CrossMetrics.Coherence, 1, 'omitnan'));
        imagesc(coherence_data);
        colorbar;
        set(gca, 'XTick', 1:nTanks, 'YTick', 1:nTanks, ...
            'XTickLabel', TankNames, 'YTickLabel', TankNames);
        title('Average Coherence Between Tanks');
        axis square;
    catch
        title('Coherence data not available');
    end
    
    % 9. Performance Summary
    subplot(4, 4, [11, 12, 13, 14, 15, 16]);
    axis off;
    
    text(0, 1, 'PERFORMANCE SUMMARY', 'FontWeight', 'bold', 'FontSize', 12);
    ypos = 0.9;
    
    for c = 1:nControllers
        text(0, ypos, sprintf('%s:', Controllers{c}), 'FontWeight', 'bold', 'FontSize', 10);
        ypos = ypos - 0.05;
        
        for k = 1:nTanks
            if ~isnan(Results.FIT(c,k))
                text(0.1, ypos, sprintf('%s: FIT=%.1f%%, IAE=%.2f, OS=%.1f%%, Settling=%.1fs', ...
                    TankNames{k}, Results.FIT(c,k), Results.IAE(c,k), ...
                    Results.Overshoot_pct(c,k), Results.SettlingTime_s(c,k)), ...
                    'FontSize', 9);
                ypos = ypos - 0.04;
            end
        end
        ypos = ypos - 0.02;
    end
    
    sgtitle('Comprehensive Three-Tank Controller Performance Analysis', 'FontSize', 16, 'FontWeight', 'bold');
    
    % Save figure
    try
        saveas(fig, 'Comprehensive_Controller_Analysis.png');
        savefig(fig, 'Comprehensive_Controller_Analysis.fig');
    catch
        fprintf('Could not save figures\n');
    end
end

% Include your existing helper functions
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

function [recoveryTimes, distMags] = compute_recovery_and_disturbance(sp, pv, time, settleBand)
    % Detect setpoint changes and compute recovery metrics
    recoveryTimes = [];
    distMags = [];
    
    % Find significant changes in setpoint
    dsp = diff(sp);
    threshold = 0.1 * max(abs(dsp), [], 'omitnan');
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

function tau = estimateExpFitTimeConst(time, pv, y0, yfinal)
    % Fit pv to exponential step response
    if yfinal == y0
        tau = NaN;
        return;
    end
    
    y = pv(:);
    t = time(:) - time(1);
    
    try
        y_norm = (y - yfinal) / (y0 - yfinal);
        y_norm(y_norm<=0) = 1e-6;
        
        p = polyfit(t, log(y_norm), 1);
        tau = -1 / p(1);
        
        if tau < 0 || isnan(tau) || isinf(tau)
            tau = NaN;
        end
    catch
        tau = NaN;
    end
end