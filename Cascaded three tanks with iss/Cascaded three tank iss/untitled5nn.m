%% 📌 Full Postdoctoral-Level Control Performance Analysis
clear; close all; clc;

% Load your .mat file
load('normalmodcont.mat');

% Extract time vector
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

%% Put everything in arrays for loop processing
setpoints = {setpoint1, setpoint2, setpoint3};
process_variables = {process_variable1, process_variable2, process_variable3};
tank_names = {'Tank 1', 'Tank 2', 'Tank 3'};

%% Function to compute performance metrics
computeMetrics = @(sp, pv, t) struct( ...
    'IAE', trapz(t, abs(sp - pv)), ...
    'ISE', trapz(t, (sp - pv).^2), ...
    'ITAE', trapz(t, t .* abs(sp - pv)), ...
    'Overshoot', (max(pv) - sp(end)) / max(sp) * 100, ...
    'SettlingTime', settlingTime(t, pv, sp, 0.02), ...
    'Variance', var(pv), ...
    'ShannonEntropy', -sum((pv./sum(pv+eps)) .* log2(pv./sum(pv+eps)+eps)) ...
);

%% Collect metrics for all tanks
results = [];
for i = 1:3
    metrics = computeMetrics(setpoints{i}, process_variables{i}, time);
    results = [results; {tank_names{i}, metrics.IAE, metrics.ISE, metrics.ITAE, ...
        metrics.Overshoot, metrics.SettlingTime, metrics.Variance, metrics.ShannonEntropy}];
end

% Convert to table
T = cell2table(results, 'VariableNames', ...
    {'Tank','IAE','ISE','ITAE','Overshoot_%','SettlingTime_s','Variance','ShannonEntropy'});

disp('📊 Control Performance Metrics Table');
disp(T);

%% 📈 Plot all tanks
figure('Name','Process Control Performance','NumberTitle','off','Position',[100 100 1200 700]);

for i = 1:3
    subplot(3,1,i);
    plot(time, setpoints{i}, 'r--', 'LineWidth', 1.8); hold on;
    plot(time, process_variables{i}, 'b', 'LineWidth', 1.8);
    xlabel('Time (s)'); ylabel('Height (m)');
    legend('Setpoint','Process Variable');
    title(['Dynamic Response - ' tank_names{i}]);
    grid on; box on;
end

%% 📊 Bar Plot of Performance Metrics
figure('Name','Control Metrics Comparison','NumberTitle','off','Position',[100 100 1000 600]);
bar(categorical(T.Tank), [T.IAE T.ISE T.ITAE]);
legend({'IAE','ISE','ITAE'});
ylabel('Error Magnitude');
title('Error-Based Performance Metrics Across Tanks');
grid on;

%% 🔧 Supporting Function: Settling Time
function Ts = settlingTime(t, y, sp, tol)
    yfinal = sp(end);
    idx = find(abs(y - yfinal) > tol*abs(yfinal), 1, 'last');
    if isempty(idx)
        Ts = 0;
    else
        Ts = t(idx);
    end
end
