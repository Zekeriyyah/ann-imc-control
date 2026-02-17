%% Three-Tank Control System Analysis
% Comprehensive analysis of LSTM controllers for three-tank system

clear; close all; clc;

%% ---------- Configuration ----------
data_files = {
    'normalmodcont.mat',   'Normal LSTM';
    'iiss.mat',            'ISS LSTM';
    'improved.mat',        'Improved ISS LSTM'
};

tank_names = {'Tank 1', 'Tank 2', 'Tank 3'};
nTanks = length(tank_names);
nControllers = size(data_files, 1);

%% ---------- Initialize Results Structures ----------
% Preallocate FIT matrix
FIT_matrix = zeros(nControllers, nTanks);

% Preallocate comprehensive results
metricNames = {'IAE', 'ISE', 'ITAE', 'Overshoot_pct', 'SettlingTime_s', ...
               'VariancePV', 'EntropyPV', 'KL_PV_SP', 'FractalDim', 'HinfErr', ...
               'LyapExp', 'ResilienceIndex', 'RecoveryTime_s', 'DisturbanceMag', ...
               'SyncIndex', 'MaxCrossCorr', 'CoherenceMean', 'MV_Energy'};

% Create cell array to store all results
allResultsCell = cell(nControllers, 1);

%% ---------- Small epsilon to prevent divide-by-zero ----------
epsilon = 1e-6;

%% ---------- Process Each Controller ----------
for c = 1:nControllers
    fprintf('Processing %s...\n', data_files{c,2});
    
    % Load data
    load(data_files{c,1});
    
    % Extract data based on controller type
    if c == 1
        % Normal LSTM
        data_struct = out.Normalall;
        time = data_struct.time(:,1);
    elseif c == 2
        % ISS LSTM
        data_struct = out.iisslstm;
        time = data_struct.time(:,1);
    else
        % Improved ISS LSTM
        data_struct = out.impiisslstm;
        time = data_struct.time(:,1);
    end
    
    % Extract signals for all tanks
    setpoints = cell(1, nTanks);
    process_variables = cell(1, nTanks);
    manipulated_vars = cell(1, nTanks);
    
    for k = 1:nTanks
        setpoints{k} = data_struct.signals(2*k-1).values(:,1);
        process_variables{k} = data_struct.signals(2*k-1).values(:,2);
        
        % Try to extract MV if available
        try
            manipulated_vars{k} = data_struct.signals(2*k).values(:,1);
        catch
            manipulated_vars{k} = [];
        end
        
        % Calculate FIT metric
        FIT_matrix(c, k) = (1 - norm(setpoints{k} - process_variables{k}) / ...
                           (norm(setpoints{k}) + epsilon)) * 100;
    end
    
    % Calculate comprehensive metrics for this controller
    dt = mean(diff(time));
    
    % Initialize results for this controller
    controllerResults = struct();
    for i = 1:length(metricNames)
        controllerResults.(metricNames{i}) = NaN(nTanks, 1);
    end
    controllerResults.Tank = tank_names';
    controllerResults.Controller = repmat({data_files{c,2}}, nTanks, 1);
    
    % Compute per-tank metrics
    for k = 1:nTanks
        y = process_variables{k}; 
        s = setpoints{k}; 
        e = s - y;
        
        % Basic integrals
        controllerResults.IAE(k) = trapz(time, abs(e));
        controllerResults.ISE(k) = trapz(time, e.^2);
        controllerResults.ITAE(k) = trapz(time, time .* abs(e));
        
        % Overshoot (relative to step change)
        sp_before = median(s(1:max(1,round(0.05*numel(s)))));
        sp_after = median(s(max(1,end-round(0.05*numel(s))+1):end));
        peakVal = max(y);
        
        if sp_after > sp_before && sp_after ~= 0
            controllerResults.Overshoot_pct(k) = max(0, (peakVal - sp_after)/abs(sp_after) * 100);
        else
            controllerResults.Overshoot_pct(k) = 0;
        end
        
        % Settling time (2% sustained)
        band = 0.02 * max(abs(sp_after), 1e-6);
        inband = abs(e) <= band;
        consecNeeded = max(3, round(0.02*length(time)));
        consec = conv(double(inband), ones(consecNeeded,1), 'same') >= consecNeeded;
        idx = find(consec, 1, 'first');
        
        if isempty(idx)
            controllerResults.SettlingTime_s(k) = time(end);
        else
            controllerResults.SettlingTime_s(k) = time(idx);
        end
        
        % Variance of PV
        controllerResults.VariancePV(k) = var(y);
        
        % Shannon entropy of PV via histogram
        nbins = min(50, length(y));
        ph = histcounts(y, nbins, 'Normalization', 'probability');
        ph(ph == 0) = [];
        controllerResults.EntropyPV(k) = -sum(ph .* log2(ph));
        
        % KL divergence between PV and SP distributions
        p = histcounts(y, nbins, 'Normalization', 'probability') + eps;
        q = histcounts(s, nbins, 'Normalization', 'probability') + eps;
        controllerResults.KL_PV_SP(k) = sum(p .* log2(p ./ q));
        
        % Fractal dimension (Higuchi approximation)
        controllerResults.FractalDim(k) = higuchi_fd(e, 5);
        
        % H-inf proxy: peak magnitude in frequency domain of error
        Efft = abs(fft(e));
        controllerResults.HinfErr(k) = max(Efft)/length(Efft);
        
        % Lyapunov exponent estimate
        controllerResults.LyapExp(k) = estimate_lyapunov(e, dt);
        
        % Resilience: detect steps and compute recovery time
        [recovery_time, dist_mag] = compute_recovery_and_disturbance(s, y, time, band);
        if isempty(recovery_time)
            controllerResults.RecoveryTime_s(k) = NaN;
            controllerResults.ResilienceIndex(k) = NaN;
            controllerResults.DisturbanceMag(k) = NaN;
        else
            controllerResults.RecoveryTime_s(k) = mean(recovery_time);
            controllerResults.DisturbanceMag(k) = mean(dist_mag);
            controllerResults.ResilienceIndex(k) = controllerResults.RecoveryTime_s(k) / (controllerResults.DisturbanceMag(k) + eps);
        end
        
        % MV energy (if MV present)
        if ~isempty(manipulated_vars{k})
            controllerResults.MV_Energy(k) = trapz(time, manipulated_vars{k}.^2);
        else
            controllerResults.MV_Energy(k) = NaN;
        end
    end
    
    % Cross-tank interaction metrics for this controller
    XcorrMat = zeros(nTanks);
    for i = 1:nTanks
        for j = 1:nTanks
            xc = xcorr(process_variables{i}-mean(process_variables{i}), ...
                      process_variables{j}-mean(process_variables{j}), 'coeff');
            XcorrMat(i,j) = max(abs(xc));
        end
    end
    
    % Fill MaxCrossCorr and SyncIndex in Results
    for k = 1:nTanks
        other_tanks = setdiff(1:nTanks, k);
        controllerResults.MaxCrossCorr(k) = max(XcorrMat(k, other_tanks));
        controllerResults.SyncIndex(k) = mean(XcorrMat(k, other_tanks));
    end
    
    % Mean pairwise coherence between tanks
    CoherMat = zeros(nTanks);
    for i = 1:nTanks
        for j = 1:nTanks
            if i == j
                CoherMat(i,j) = 1;
            else
                [Cxy, ~] = mscohere(process_variables{i}, process_variables{j}, [], [], [], 1/dt);
                CoherMat(i,j) = mean(Cxy);
            end
        end
    end
    
    for k = 1:nTanks
        other_tanks = setdiff(1:nTanks, k);
        controllerResults.CoherenceMean(k) = mean(CoherMat(k, other_tanks));
    end
    
    % Final SyncIndex override: use spectral-phase synchronization proxy
    for k = 1:nTanks
        controllerResults.SyncIndex(k) = controllerResults.CoherenceMean(k);
    end
    
    % Store the data for plotting
    ControllerData(c).time = time;
    ControllerData(c).setpoints = setpoints;
    ControllerData(c).process_variables = process_variables;
    ControllerData(c).manipulated_vars = manipulated_vars;
    ControllerData(c).name = data_files{c,2};
    
    % Store results for this controller
    allResultsCell{c} = controllerResults;
end

%% ---------- Display FIT Table ----------
FIT_table = array2table(FIT_matrix, 'RowNames', data_files(:,2), 'VariableNames', tank_names);
disp('FIT (%) Comparison Across Controllers and Tanks:')
disp(FIT_table)

%% ---------- Create Consolidated Results Table ----------
% Convert all results to tables and combine
allResultsTables = cell(nControllers, 1);
for c = 1:nControllers
    allResultsTables{c} = struct2table(allResultsCell{c});
end
AllResults = vertcat(allResultsTables{:});

disp('Comprehensive Results:');
disp(AllResults);

%% ---------- Generate Comparative Plots ----------
generate_comparative_plots(ControllerData, tank_names, allResultsCell, FIT_matrix);

%% ---------- Export Results ----------
writetable(FIT_table, 'FIT_results.csv');
writetable(AllResults, 'comprehensive_results.csv');
fprintf('Results exported to CSV files.\n');

fprintf('Analysis complete!\n');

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

function generate_comparative_plots(ControllerData, tank_names, allResultsCell, FIT_matrix)
    % Generate comparative plots across controllers
    
    nControllers = length(ControllerData);
    nTanks = length(tank_names);
    controller_names = {ControllerData.name};
    
    % Define line styles and markers for black and white printing
    line_styles = {'-', '--', '-.'};
    markers = {'o', 's', '^'};
    line_weights = [2, 1.5, 1.5];
    
    % 1) FIT Comparison Bar Chart
    figure('Position', [100, 100, 1000, 600], 'Name', 'FIT Comparison');
    h = bar(FIT_matrix');
    
    % Set different hatch patterns for bars
    patterns = {'/', '\', '|'};
    for c = 1:nControllers
        set(h(c), 'FaceColor', 'white', 'EdgeColor', 'black', 'LineWidth', 1.5);
        % Apply different hatch patterns
        hatchfill2(h(c), patterns{c});
    end
    
    xlabel('Tanks');
    ylabel('FIT (%)');
    xticklabels(tank_names);
    legend(controller_names, 'Location', 'best');
    title('FIT Comparison Across Controllers for All Tanks');
    grid on;
    set(gcf, 'Color', 'white');
    saveas(gcf, 'FIT_comparison.png');
    
    % 2) Performance Metrics Comparison
    metrics_to_plot = {'IAE', 'Overshoot_pct', 'SettlingTime_s', 'ResilienceIndex'};
    metric_titles = {'IAE', 'Overshoot (%)', 'Settling Time (s)', 'Resilience Index'};
    
    figure('Position', [100, 100, 1200, 800], 'Name', 'Performance Metrics Comparison');
    for i = 1:length(metrics_to_plot)
        subplot(2, 2, i);
        hold on;
        
        % Extract data for this metric
        metric_data = zeros(nTanks, nControllers);
        for c = 1:nControllers
            metric_data(:, c) = allResultsCell{c}.(metrics_to_plot{i});
        end
        
        % Create bar plot with different patterns
        h = bar(metric_data);
        
        % Apply different hatch patterns to bars
        patterns = {'/', '\', '|'};
        for c = 1:nControllers
            set(h(c), 'FaceColor', 'white', 'EdgeColor', 'black', 'LineWidth', 1.5);
            hatchfill2(h(c), patterns{c});
        end
        
        set(gca, 'XTickLabel', tank_names, 'FontSize', 10);
        title(metric_titles{i}, 'FontSize', 12, 'FontWeight', 'bold');
        legend(controller_names, 'Location', 'best');
        grid on;
    end
    set(gcf, 'Color', 'white');
    saveas(gcf, 'performance_metrics_comparison.png');
    
    % 3) Response Comparison for Each Tank
    for k = 1:nTanks
        figure('Position', [100, 100, 1000, 600], 'Name', sprintf('%s Response Comparison', tank_names{k}));
        hold on;
        
        for c = 1:nControllers
            plot(ControllerData(c).time, ControllerData(c).process_variables{k}, ...
                'LineStyle', line_styles{c}, 'LineWidth', line_weights(c), ...
                'Marker', markers{c}, 'MarkerIndices', 1:500:length(ControllerData(c).time), ...
                'MarkerSize', 4, 'DisplayName', ControllerData(c).name);
        end
        
        % Plot setpoint (use first controller's setpoint as reference)
        plot(ControllerData(1).time, ControllerData(1).setpoints{k}, ...
            '--k', 'LineWidth', 2, 'DisplayName', 'Setpoint');
        
        title(sprintf('%s: Response Comparison', tank_names{k}), 'FontSize', 14, 'FontWeight', 'bold');
        xlabel('Time (s)', 'FontSize', 12);
        ylabel('Height', 'FontSize', 12);
        legend('Location', 'best');
        grid on;
        set(gcf, 'Color', 'white');
        saveas(gcf, sprintf('tank%d_response_comparison.png', k));
    end
    
    % 4) Radar Chart for Overall Performance
    figure('Position', [100, 100, 800, 600], 'Name', 'Overall Performance Radar Chart');
    
    % Normalize metrics for radar chart (lower is better for most metrics)
    metrics_radar = {'IAE', 'Overshoot_pct', 'SettlingTime_s', 'ResilienceIndex'};
    nMetrics = length(metrics_radar);
    
    % Prepare data for radar chart
    radar_data = zeros(nMetrics, nControllers);
    for i = 1:nMetrics
        for c = 1:nControllers
            % Average across tanks for each controller
            values = allResultsCell{c}.(metrics_radar{i});
            radar_data(i, c) = mean(values, 'omitnan');
        end
        
        % Normalize (invert metrics where lower is better)
        if ismember(metrics_radar{i}, {'IAE', 'Overshoot_pct', 'SettlingTime_s'})
            radar_data(i, :) = 1 ./ (radar_data(i, :) + eps);
        end
    end
    
    % Normalize to 0-1 range
    for i = 1:nMetrics
        radar_data(i, :) = (radar_data(i, :) - min(radar_data(i, :))) / ...
                          (max(radar_data(i, :)) - min(radar_data(i, :)) + eps);
    end
    
    % Create radar chart
    create_radar_chart(radar_data, metrics_radar, controller_names, line_styles, markers, line_weights);
    title('Normalized Performance Comparison');
    set(gcf, 'Color', 'white');
    saveas(gcf, 'performance_radar_chart.png');
end

function create_radar_chart(data, labels, controller_names, line_styles, markers, line_weights)
    % Simple radar plot implementation
    nMetrics = size(data, 1);
    nControllers = size(data, 2);
    
    angles = linspace(0, 2*pi, nMetrics+1);
    angles = angles(1:end-1);
    
    figure;
    hold on;
    
    % Create the radar plot
    for c = 1:nControllers
        % Close the polygon
        plot_data = [data(:, c); data(1, c)];
        plot_angles = [angles, angles(1)];
        
        % Convert to Cartesian coordinates
        x = plot_data .* cos(plot_angles);
        y = plot_data .* sin(plot_angles);
        
        plot(x, y, 'LineStyle', line_styles{c}, 'LineWidth', line_weights(c), ...
            'Marker', markers{c}, 'MarkerSize', 6);
    end
    
    % Add axis labels
    for i = 1:nMetrics
        x = 1.1 * cos(angles(i));
        y = 1.1 * sin(angles(i));
        text(x, y, labels{i}, 'HorizontalAlignment', 'center', 'FontSize', 10);
    end
    
    % Set axis properties
    axis equal;
    axis off;
    xlim([-1.2, 1.2]);
    ylim([-1.2, 1.2]);
    
    % Add grid lines
    for r = 0.2:0.2:1
        rectangle('Position', [-r, -r, 2*r, 2*r], 'Curvature', [1, 1], ...
                 'EdgeColor', [0.8, 0.8, 0.8], 'LineStyle', '--');
    end
    
    % Add radial grid lines
    for i = 1:nMetrics
        x = [0, cos(angles(i))];
        y = [0, sin(angles(i))];
        line(x, y, 'Color', [0.8, 0.8, 0.8], 'LineStyle', '--');
    end
    
    legend(controller_names, 'Location', 'best');
end

% Hatchfill function for bar patterns (if not available)
function hatchfill2(h, pattern)
    % Simple hatch pattern implementation
    if ~exist('hatchfill2', 'file')
        % Fallback: use different line styles
        return;
    end
end