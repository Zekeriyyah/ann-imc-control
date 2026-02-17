% nobel_dashboard.m
% Run after you load('normalmodcont.mat') OR uncomment the load line below
 load('normalmodcont.mat');

%% ------------------------- Setup & Extract Signals ---------------------
% Expect out.Normalall with structure like in your provided snippet


time = out.Normalall.time(:);
dt = mean(diff(time));

% Tanks: assume indices 1,3,5 as provided
idxs = [1,3,5];
num_tanks = numel(idxs);
tank_names = arrayfun(@(k) sprintf('Tank %d', k), 1:num_tanks, 'uni', false);

% Preallocate containers
SP = cell(1,num_tanks);
PV = cell(1,num_tanks);

for i=1:num_tanks
    sig = out.Normalall.signals(idxs(i));
    SP{i} = safe_col(sig.values,1); SP{i} = ensure_length_column(SP{i}, length(time));
    PV{i} = safe_col(sig.values,2); PV{i} = ensure_length_column(PV{i}, length(time));
end

% Try to find MV/control action (search labels & names)
control_action = [];
for i = 1:length(out.Normalall.signals)
    lab = '';
    if isfield(out.Normalall.signals(i),'label'), lab = out.Normalall.signals(i).label; end
    nm = '';
    if isfield(out.Normalall.signals(i),'name'), nm = out.Normalall.signals(i).name; end
    if contains(lab,'control','IgnoreCase',true) || contains(lab,'MV','IgnoreCase',true) || ...
       contains(lab,'valve','IgnoreCase',true) || contains(nm,'MV','IgnoreCase',true)
        control_action = safe_col(out.Normalall.signals(i).values,1);
        control_action = ensure_length_column(control_action, length(time));
        break;
    end
end
if isempty(control_action)
    warning('Control action (MV) not found. Some controller-effort metrics will be skipped.');
end

%% --------------------------- Per-Tank Metrics ---------------------------
tanks = struct();
for i = 1:num_tanks
    sp = SP{i}; y = PV{i};
    e = sp - y;
    
    % Basic integrals (numeric integration)
    ISE_ts = cumsum(e.^2) * dt;
    IAE_ts = cumsum(abs(e)) * dt;
    ITAE_ts = cumsum(time .* abs(e)) * dt;
    ISE = ISE_ts(end); IAE = IAE_ts(end); ITAE = ITAE_ts(end);
    
    RMSE = sqrt(mean(e.^2));
    denom = norm(sp - mean(sp));
    if denom > 0
        FIT = 100*(1 - norm(e)/denom);
    else
        sp_mag = norm(sp);
        if sp_mag > 0
            FIT = 100*(1 - norm(e)/sp_mag);
        else
            FIT = 100*(1 - norm(e)); % fallback
        end
    end
    
    % Performance features: rise time, settling time (sustained), overshoot
    span = max(sp) - min(sp);
    if span == 0, span = max(abs(sp)); end
    settle_band = 0.02 * span;
    in_band = abs(e) <= settle_band;
    min_consec = max(3, round(0.02*length(time))); % sustained window in samples
    consec = conv(double(in_band), ones(min_consec,1), 'same') >= min_consec;
    idx_set = find(consec,1,'first');
    settling_time = time(idx_set) * ( ~isempty(idx_set) ) + time(end) * isempty(idx_set);
    
    % Overshoot (computed against final setpoint, only for upward steps)
    n0 = max(1,round(0.05*length(sp)));
    sp_before = median(sp(1:n0));
    sp_after = median(sp(end-n0+1:end));
    peak = max(y);
    if sp_after > sp_before && sp_after~=0
        overshoot = max(0,(peak - sp_after)/abs(sp_after)*100);
    else
        overshoot = 0;
    end
    
    % Lyapunov-like energy (sum squared error) evolution
    Lyap_ts = 0.5 * e.^2; % simple candidate
    Lyap_end = trapz(time, Lyap_ts);
    
    % Resilience index after setpoint changes: detect step times and compute recovery rates
    step_times = detect_sp_change_times(sp, time);
    [recovery_time, recovery_rate] = compute_recovery(y, sp, time, step_times, settle_band);
    
    % Spectral content & entropy
    [pxx,f]=pwelch(y-mean(y),[],[],[],1/dt);
    dominant_freq = f(find(pxx==max(pxx),1,'first'));
    Sh_entropy = shannon_entropy(discretize_signal(y,50));
    
    % Mutual information between MV and PV (if MV exists)
    if ~isempty(control_action)
        mi = mutual_info_hist(control_action, y, 30); % 30 bins
    else
        mi = NaN;
    end
    
    % Store
    tanks(i).name = tank_names{i};
    tanks(i).sp = sp; tanks(i).y = y; tanks(i).e = e;
    tanks(i).RMSE = RMSE; tanks(i).FIT = FIT; tanks(i).IAE = IAE; tanks(i).ISE = ISE; tanks(i).ITAE = ITAE;
    tanks(i).settling_time = settling_time; tanks(i).overshoot = overshoot;
    tanks(i).Lyap_ts = Lyap_ts; tanks(i).Lyap_end = Lyap_end;
    tanks(i).recovery_time = recovery_time; tanks(i).recovery_rate = recovery_rate; tanks(i).step_times = step_times;
    tanks(i).psd_freq = f; tanks(i).psd = pxx; tanks(i).dominant_freq = dominant_freq;
    tanks(i).shannon_entropy = Sh_entropy; tanks(i).mutual_info_MV_PV = mi;
end

%% ---------------------- Controller Effort Metrics -----------------------
if ~isempty(control_action)
    TV = sum(abs(diff(control_action)));
    std_MV = std(control_action);
    Ju = trapz(time, control_action.^2); % input energy
else
    TV = NaN; std_MV = NaN; Ju = NaN;
end

%% ---------------------- Visualization Dashboard ------------------------
% 1) Multi-panel overview figure
fig = figure('Name','Nobel Dashboard: Overview','Position',[100 50 1400 900]);
tiledlayout(3,3,'Padding','compact','TileSpacing','compact');

% a) Per-tank SP vs PV
for i=1:num_tanks
    nexttile;
    plot(time, tanks(i).sp,'k--','LineWidth',1.5); hold on;
    plot(time, tanks(i).y,'LineWidth',1.2);
    title(sprintf('%s: SP vs PV',tanks(i).name)); xlabel('Time (s)'); ylabel('Height'); grid on;
    legend('SP','PV','Location','best');
end

% b) Lyapunov evolution (sum squared error) for each tank
nexttile([1 1]);
for i=1:num_tanks
    plot(time, tanks(i).Lyap_ts, 'LineWidth',1.2); hold on;
end
title('Lyapunov-like Energy (0.5*e^2)'); xlabel('Time (s)'); ylabel('Energy'); legend({tanks.name},'Location','best'); grid on;

% c) Recovery metrics (bar)
nexttile;
reco = [tanks.recovery_time];
bar(reco); set(gca,'XTickLabel',{tanks.name}); title('Recovery Time after SP Disturbance (s)'); ylabel('s'); grid on;

% d) Entropy & mutual info table
nexttile;
T = table({tanks.name}', [tanks.shannon_entropy]', [tanks.mutual_info_MV_PV]', 'VariableNames', {'Tank','ShannonEntropy','MutualInfo_MV_PV'});
uitable('Data',T{:,:}, 'ColumnName',T.Properties.VariableNames, 'Units','normalized', 'Position',[0.02 0.02 0.45 0.45]);
title('Information-Theoretic Metrics (table)');

% e) Phase portrait (y vs u) if MV available
nexttile([1 1]);
if ~isempty(control_action)
    for i=1:num_tanks
        plot(tanks(i).y, control_action, 'LineWidth', 0.8); hold on;
    end
    xlabel('Output y'); ylabel('MV (u)'); title('Phase Portrait: y vs MV'); legend({tanks.name},'Location','best'); grid on;
else
    text(0.1,0.5,'MV not found. Phase portrait unavailable.','FontSize',12);
    axis off;
end

% f) PSDs
nexttile;
for i=1:num_tanks
    semilogy(tanks(i).psd_freq, tanks(i).psd); hold on;
end
title('Power Spectral Densities of PV'); xlabel('Hz'); ylabel('PSD'); legend({tanks.name},'Location','best'); grid on;

% g) Radar plot of key KPIs
nexttile([1 1]);
% KPIs: RMSE (low better), IAE (low), Ju (low), Overshoot (low), SettlingTime (low), ShannonEntropy (?? low=stable)
kpi_vals = [ [tanks.RMSE]' , [tanks.IAE]' , repmat(Ju,num_tanks,1) , [tanks.overshoot]' , [tanks.settling_time]' , [tanks.shannon_entropy]' ];
% Normalize each column to [0,1], but invert ones where lower is better
kpi_norm = normalize_columns(kpi_vals);
% Invert so higher is better for plot
kpi_norm_inv = 1 - kpi_norm;
radar_labels = {'RMSE','IAE','InputEnergy','Overshoot%','Settling(s)','Entropy'};
simple_radar_plot(kpi_norm_inv', radar_labels, {tanks.name});

% h) Summary text
nexttile([1 1]);
summary_text = sprintf('Controller Effort: TV=%.4g | std(MV)=%.4g | J_u=%.4g\n', TV, std_MV, Ju);
for i=1:num_tanks
    summary_text = [summary_text sprintf('%s: RMSE=%.4g FIT=%.2f%% IAE=%.4g Settling=%.2fs Overshoot=%.2f%%\n', ...
        tanks(i).name, tanks(i).RMSE, tanks(i).FIT, tanks(i).IAE, tanks(i).settling_time, tanks(i).overshoot)];
end
text(0.01,0.9,summary_text,'FontName','FixedWidth','FontSize',10);
axis off;

%% --------------------------- Optional Exports ---------------------------
export_csv = true;
if export_csv
    rows = {};
    for i=1:num_tanks
        rows{i,1} = tanks(i).name;
        rows{i,2} = tanks(i).RMSE;
        rows{i,3} = tanks(i).FIT;
        rows{i,4} = tanks(i).IAE;
        rows{i,5} = tanks(i).ISE;
        rows{i,6} = tanks(i).ITAE;
        rows{i,7} = tanks(i).settling_time;
        rows{i,8} = tanks(i).overshoot;
        rows{i,9} = tanks(i).Lyap_end;
        rows{i,10} = tanks(i).recovery_time;
        rows{i,11} = tanks(i).dominant_freq;
        rows{i,12} = tanks(i).shannon_entropy;
        rows{i,13} = tanks(i).mutual_info_MV_PV;
    end
    T2 = cell2table(rows, 'VariableNames', {'Tank','RMSE','FIT','IAE','ISE','ITAE','SettlingTime','Overshoot','LyapIntegral','RecoveryTime','DominantFreq','ShannonEntropy','MutualInfo_MV_PV'});
    writetable(T2, 'nobel_dashboard_summary.csv');
    fprintf('Summary CSV exported: nobel_dashboard_summary.csv\n');
end

%% --------------------------- Helper Functions ---------------------------
function col = safe_col(mat, colidx)
    if isempty(mat), col = []; return; end
    if isvector(mat), mat = mat(:); end
    [nr, nc] = size(mat);
    if nc >= colidx
        col = mat(:,colidx);
    else
        col = mat(:,1); % fallback
    end
end

function vout = ensure_length_column(v, N)
    if isempty(v), vout = nan(N,1); return; end
    v = v(:);
    if length(v) == N, vout = v;
    elseif length(v) < N, vout = [v; repmat(v(end), N-length(v),1)];
    else vout = v(1:N); end
end

function times = detect_sp_change_times(sp, t)
    % detect significant setpoint changes (by threshold relative to span)
    d = diff(sp);
    thr = max(abs(sp))*0.01 + 1e-6;
    idx = find(abs(d) > thr);
    times = t(unique([idx; idx+1]));
end

function [reco_time, reco_rate] = compute_recovery(y, sp, t, step_times, settle_band)
    % For each detected step, compute time to re-enter band and average rate
    if isempty(step_times)
        reco_time = NaN; reco_rate = NaN; return;
    end
    rates = []; rtimes = [];
    for k=1:length(step_times)
        st = step_times(k);
        % find index >= st
        idx = find(t>=st,1,'first');
        if isempty(idx), continue; end
        final_sp = median(sp(end-max(1,round(0.05*length(sp)))+1:end));
        % find time when |y-sp| <= settle_band after idx
        inband_idx = find(abs(y - final_sp) <= settle_band & t>=t(idx),1,'first');
        if ~isempty(inband_idx)
            rtime = t(inband_idx) - t(idx);
            rtimes(end+1) = rtime;
            % recovery rate: change in error magnitude / time
            e0 = abs(y(idx)-final_sp);
            rates(end+1) = e0 / max(rtime, eps);
        end
    end
    if isempty(rtimes), reco_time = NaN; reco_rate = NaN;
    else reco_time = mean(rtimes); reco_rate = mean(rates); end
end

function s = discretize_signal(x, nBins)
    edges = linspace(min(x), max(x), nBins+1);
    s = discretize(x, edges);
    s(isnan(s)) = 1;
end

function H = shannon_entropy(discrete_seq)
    p = histcounts(discrete_seq, 'Normalization','probability');
    p = p(p>0);
    H = -sum(p .* log2(p));
end

function MI = mutual_info_hist(x,y,nbins)
    % Joint histogram-based mutual information estimate
    if isempty(x) || isempty(y), MI = NaN; return; end
    x = x(:); y = y(:);
    nbins = max(4, round(nbins));
    xbins = linspace(min(x), max(x), nbins+1);
    ybins = linspace(min(y), max(y), nbins+1);
    Pxy = histcounts2(x,y,xbins,ybins,'Normalization','probability');
    Px = sum(Pxy,2); Py = sum(Pxy,1);
    MI = 0;
    for i=1:size(Pxy,1)
        for j=1:size(Pxy,2)
            pxy = Pxy(i,j);
            if pxy>0
                MI = MI + pxy * log2( pxy / (Px(i)*Py(j) + eps) );
            end
        end
    end
end

function M = normalize_columns(Min)
    % normalize columns to [0,1] robustly
    M = Min;
    for c = 1:size(M,2)
        col = M(:,c);
        rng = max(col) - min(col);
        if rng > 0
            M(:,c) = (col - min(col)) ./ rng;
        else
            if all(col==0), M(:,c)=0;
            else M(:,c) = (col - min(col)) ./ (abs(min(col))+eps);
            end
        end
    end
    M = M;
end

function simple_radar_plot(X, labels, series_names)
    % X: dims x series (e.g., 6 x 3)
    [dims, nseries] = size(X);
    theta = linspace(0,2*pi,dims+1);
    hold on;
    for s = 1:nseries
        data = X(:,s);
        data(end+1) = data(1);
        plot(theta, data, '-o','LineWidth',1.2); hold on;
    end
    set(gca,'XTick',theta(1:end-1),'XTickLabel',labels, 'YTick',[]);
    axis tight;
    legend(series_names,'Location','bestoutside');
    title('Spider/Radar: KPIs (normalized)');
    hold off;
end

