%% mega_nobel_analysis.m
% Mega Nobel-Level Multi-Tank Control Analysis
% Paste into file and run (requires normalmodcont.mat in current folder)

clear; close all; clc;

%% ---------- Load Data ----------
% Check if file exists
if exist('normalmodcont.mat', 'file') ~= 2
    error('File normalmodcont.mat not found. Please place it in the current folder.');
end

% Load data with error checking
try
    load('normalmodcont.mat');
    fprintf('File loaded successfully.\n');
catch ME
    error('Error loading file: %s', ME.message);
end

% Check if expected variable exists
if ~exist('out', 'var')
    error('Variable "out" not found in the loaded file.');
end

% Display what's in the file to understand its structure
fprintf('Variables in the file:\n');
whos

% Try to extract time and signals with multiple approaches
if isfield(out, 'Normalall')
    dataStruct = out.Normalall;
    fprintf('Using out.Normalall structure.\n');
elseif isfield(out, 'simout')
    dataStruct = out.simout;
    fprintf('Using out.simout structure.\n');
else
    % Try to use whatever structure is available
    fieldNames = fieldnames(out);
    dataStruct = out.(fieldNames{1});
    fprintf('Using %s structure.\n', fieldNames{1});
end

% Extract time
if isfield(dataStruct, 'time')
    time = dataStruct.time(:,1);
else
    error('Time data not found in the structure.');
end
dt = mean(diff(time));

% Try to extract signals with flexible approach
if isfield(dataStruct, 'signals')
    signals = dataStruct.signals;
    nSignals = length(signals);
    fprintf('Found %d signals.\n', nSignals);
    
    % Display signal information
    for i = 1:nSignals
        if isfield(signals(i), 'label')
            fprintf('Signal %d: %s\n', i, signals(i).label);
        else
            fprintf('Signal %d: No label\n', i);
        end
    end
    
    % Try to identify tank signals (SP/PV)
    tank_signals = {};
    for i = 1:nSignals
        if isfield(signals(i), 'values') && size(signals(i).values, 2) >= 2
            tank_signals{end+1} = i;
        end
    end
    
    nTanks = min(3, length(tank_signals)); % Limit to 3 tanks max
    tank_names = {'Tank 1', 'Tank 2', 'Tank 3'};
    
    % Extract SP/PV for tanks
    sp = cell(1, nTanks);
    pv = cell(1, nTanks);
    mv = cell(1, nTanks);
    
    for k = 1:nTanks
        sigIdx = tank_signals{k};
        if sigIdx <= nSignals
            sp{k} = signals(sigIdx).values(:,1);
            pv{k} = signals(sigIdx).values(:,2);
            
            % Try to find MV signals (often the next signal)
            if sigIdx+1 <= nSignals && isfield(signals(sigIdx+1), 'values')
                mv{k} = signals(sigIdx+1).values(:,1);
            else
                mv{k} = [];
            end
        else
            sp{k} = [];
            pv{k} = [];
            mv{k} = [];
        end
    end
else
    error('Signals not found in the expected format.');
end

%% ---------- Preallocate Results ----------
% Create a simpler results table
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
    
    % Check if we have valid data
    if isempty(y) || isempty(s)
        fprintf('Warning: No data for %s. Skipping.\n', tank_names{k});
        continue;
    end
    
    % Basic integrals
    try
        Results.IAE(k) = trapz(time, abs(e));
        Results.ISE(k) = trapz(time, e.^2);
        Results.ITAE(k) = trapz(time, time .* abs(e));
    catch
        fprintf('Error calculating integrals for %s.\n', tank_names{k});
    end
    
    % Overshoot (relative to step change)
    try
        sp_before = median(s(1:max(1,round(0.05*numel(s)))));
        sp_after = median(s(max(1,end-round(0.05*numel(s))+1):end));
        peakVal = max(y);
        
        if sp_after > sp_before && sp_after ~= 0
            Results.Overshoot_pct(k) = max(0, (peakVal - sp_after)/abs(sp_after) * 100);
        else
            Results.Overshoot_pct(k) = 0;
        end
    catch
        Results.Overshoot_pct(k) = NaN;
    end
    
    % Settling time (2% sustained)
    try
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
    catch
        Results.SettlingTime_s(k) = NaN;
    end
    
    % Variance of PV
    try
        Results.VariancePV(k) = var(y);
    catch
        Results.VariancePV(k) = NaN;
    end
    
    % Shannon entropy of PV via histogram
    try
        nbins = min(50, length(y));
        ph = histcounts(y, nbins, 'Normalization', 'probability');
        ph(ph == 0) = [];
        Results.EntropyPV(k) = -sum(ph .* log2(ph));
    catch
        Results.EntropyPV(k) = NaN;
    end
    
    % KL divergence between PV and SP distributions
    try
        nbins = min(50, length(y));
        p = histcounts(y, nbins, 'Normalization', 'probability') + eps;
        q = histcounts(s, nbins, 'Normalization', 'probability') + eps;
        Results.KL_PV_SP(k) = sum(p .* log2(p ./ q));
    catch
        Results.KL_PV_SP(k) = NaN;
    end
    
    % Fractal dimension (Higuchi approximation)
    try
        Results.FractalDim(k) = higuchi_fd(e, 5);
    catch
        Results.FractalDim(k) = NaN;
    end
    
    % H-inf proxy: peak magnitude in frequency domain of error
    try
        Efft = abs(fft(e));
        Results.HinfErr(k) = max(Efft)/length(Efft);
    catch
        Results.HinfErr(k) = NaN;
    end
    
    % Lyapunov exponent estimate
    try
        Results.LyapExp(k) = estimate_lyapunov(e, dt);
    catch
        Results.LyapExp(k) = NaN;
    end
    
    % Resilience: detect steps and compute recovery time
    try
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
    catch
        Results.RecoveryTime_s(k) = NaN;
        Results.ResilienceIndex(k) = NaN;
        Results.DisturbanceMag(k) = NaN;
    end
    
    % MV energy (if MV present)
    try
        if ~isempty(mv{k})
            Results.MV_Energy(k) = trapz(time, mv{k}.^2);
        else
            Results.MV_Energy(k) = NaN;
        end
    catch
        Results.MV_Energy(k) = NaN;
    end
end

%% ---------- Cross-tank interaction metrics ----------
% Cross-correlation matrix (max absolute coeff)
XcorrMat = zeros(nTanks);
for i = 1:nTanks
    for j = 1:nTanks
        if isempty(pv{i}) || isempty(pv{j})
            XcorrMat(i,j) = 0;
        else
            xc = xcorr(pv{i}-mean(pv{i}), pv{j}-mean(pv{j}), 'coeff');
            XcorrMat(i,j) = max(abs(xc));
        end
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
        elseif isempty(pv{i}) || isempty(pv{j})
            CoherMat(i,j) = 0;
        else
            try
                [Cxy, ~] = mscohere(pv{i}, pv{j}, [], [], [], 1/dt);
                CoherMat(i,j) = mean(Cxy);
            catch
                CoherMat(i,j) = 0;
            end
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

%% ---------- Mega Figure ----------
try
    fig = figure('Position', [50, 50, 1800, 1000], 'PaperPositionMode', 'auto');
    sgtitle('MEGA Nobel-Level Multi-Tank Analysis', 'FontSize', 16, 'FontWeight', 'bold');

    % 1) Closed-loop responses per tank
    for k = 1:nTanks
        if isempty(pv{k}) || isempty(sp{k})
            continue;
        end
        
        subplot(4, 4, k);
        plot(time, sp{k}, '--k', 'LineWidth', 1.2); 
        hold on;
        plot(time, pv{k}, 'LineWidth', 1.2);
        
        if ~isempty(mv{k})
            yyaxis right; 
            plot(time, mv{k}, ':', 'LineWidth', 1); 
            ylabel('MV');
            yyaxis left;
        end
        
        title(sprintf('%s: SP vs PV', tank_names{k})); 
        xlabel('Time (s)'); 
        ylabel('Height'); 
        grid on;
        legend('SP', 'PV', 'Location', 'best');
    end

    % 2) Error heatmap
    subplot(4, 4, 4);
    ErrMat = [];
    for k = 1:nTanks
        if ~isempty(sp{k}) && ~isempty(pv{k})
            ErrMat = [ErrMat, sp{k}-pv{k}];
        end
    end
    
    if ~isempty(ErrMat)
        imagesc(time, 1:nTanks, ErrMat'); 
        colormap(flipud(jet)); 
        colorbar;
        yticks(1:nTanks); 
        yticklabels(tank_names); 
        xlabel('Time (s)'); 
        title('Error Heatmap (SP-PV)');
    end

    % 3) Error distributions
    subplot(4, 4, 5);
    hold on;
    for k = 1:nTanks
        if ~isempty(sp{k}) && ~isempty(pv{k})
            histogram(sp{k}-pv{k}, 50, 'Normalization', 'pdf', 'DisplayName', tank_names{k}, 'DisplayStyle', 'stairs');
        end
    end
    title('Error Distribution'); 
    legend; 
    grid on;

    % 4) Phase portraits
    subplot(4, 4, 6);
    hold on;
    for k = 1:nTanks
        if ~isempty(sp{k}) && ~isempty(pv{k})
            plot(pv{k}, sp{k}-pv{k}, '.', 'DisplayName', tank_names{k});
        end
    end
    title('Phase Portrait (PV vs Error)'); 
    xlabel('PV'); 
    ylabel('Error'); 
    legend; 
    grid on;

    % 5) Cross-correlation heatmap
    subplot(4, 4, 7);
    imagesc(XcorrMat); 
    colorbar; 
    xticks(1:nTanks); 
    yticks(1:nTanks); 
    xticklabels(tank_names); 
    yticklabels(tank_names);
    title('Max Cross-correlation (abs)'); 
    axis square;

    % 6) Coherence matrix heatmap
    subplot(4, 4, 8);
    imagesc(CoherMat); 
    colorbar; 
    xticks(1:nTanks); 
    yticks(1:nTanks); 
    xticklabels(tank_names); 
    yticklabels(tank_names);
    title('Mean Coherence'); 
    axis square;

    % 7) 3D surface error
    subplot(4, 4, 9);
    if ~isempty(ErrMat)
        [Xt, Yt] = meshgrid(time, 1:nTanks);
        surf(Xt, Yt, ErrMat', 'EdgeColor', 'none'); 
        view(45, 30); 
        colorbar;
        yticks(1:nTanks); 
        yticklabels(tank_names); 
        title('Error Surface (SP-PV)'); 
        xlabel('Time (s)'); 
        ylabel('Tank');
    end

    % 8) Results summary text
    subplot(4, 4, 10);
    axis off;
    text(0, 1.0, 'Key Metrics Summary (per tank)', 'FontWeight', 'bold', 'FontSize', 11);
    ypos = 0.9;
    for k = 1:nTanks
        sline = sprintf('%s | IAE=%.2f | OS=%.2f%% | Ent=%.2f', ...
            tank_names{k}, Results.IAE(k), Results.Overshoot_pct(k), Results.EntropyPV(k));
        text(0, ypos, sline, 'FontSize', 9, 'Interpreter', 'none');
        ypos = ypos - 0.1;
    end

    % 9) Resilience bars
    subplot(4, 4, 11);
    bar([Results.RecoveryTime_s]); 
    set(gca, 'XTickLabel', tank_names); 
    title('Average Recovery Time (s)'); 
    ylabel('s'); 
    grid on;

    % 10) Resilience index
    subplot(4, 4, 12);
    bar([Results.ResilienceIndex]); 
    set(gca, 'XTickLabel', tank_names); 
    title('Resilience Index'); 
    grid on;

    % 11) MV energy
    subplot(4, 4, 13);
    bar([Results.MV_Energy]); 
    set(gca, 'XTickLabel', tank_names); 
    title('MV Energy'); 
    ylabel('Energy'); 
    grid on;

    % 12) Network graph
    subplot(4, 4, 14);
    G = graph(XcorrMat - diag(diag(XcorrMat)), tank_names);
    p = plot(G, 'Layout', 'force', 'NodeLabel', tank_names, 'MarkerSize', 7);
    title('Interaction Network');

    % 13) Error time series overlay
    subplot(4, 4, [15, 16]);
    hold on;
    for k = 1:nTanks
        if ~isempty(sp{k}) && ~isempty(pv{k})
            plot(time, sp{k}-pv{k}, 'LineWidth', 1);
        end
    end
    legend(tank_names, 'Location', 'best'); 
    title('Error Time Series (overlay)'); 
    xlabel('Time (s)'); 
    ylabel('SP-PV'); 
    grid on;

    % Save figure
    saveas(fig, 'mega_nobel_analysis.png');
    savefig(fig, 'mega_nobel_analysis.fig');
    fprintf('Figures saved successfully.\n');
    
catch figError
    fprintf('Error creating figure: %s\n', figError.message);
end

%% ---------- Export CSV summary ----------
try
    writetable(ResultsTable, 'mega_nobel_summary.csv');
    fprintf('Summary CSV saved: mega_nobel_summary.csv\n');
catch
    fprintf('Error saving CSV file.\n');
end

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
    
    if isempty(sp) || isempty(pv) || length(sp) ~= length(pv)
        return;
    end
    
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