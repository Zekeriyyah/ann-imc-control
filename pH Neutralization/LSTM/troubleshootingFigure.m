LW = 1.4; % Line width

% Sample data (replace with your actual data)
time = linspace(0, 10, 100);
pred_data_y = sin(time); % Example predicted data
test_data_y = sin(time) + 0.1 * randn(size(time)); % Example actual data with noise

% Create figure
f1 = figure('Visible', 'on', 'Position', [100, 100, 800, 600]);

% Plot predicted and actual data
plot(time, pred_data_y, 'k', 'LineWidth', LW); % Predicted
hold on;
plot(time, test_data_y, 'r', 'LineWidth', LW); % Actual

% Labeling
xlabel('Time (s)');
ylabel('pH');
title('Validation Data (Open Loop)');
grid on;
legend('Predicted', 'Actual', 'Location', 'best');

% Adjust y-axis limits if necessary
ylim([-1.5, 1.5]); % Adjust based on your data range

%% 
% Sample data
x = 1:10;
y = rand(1, 10);
z = rand(1, 10);

% Create a figure
f = figure('Visible', 'on');

% Plot data
plot(x, y);
hold on
plot(x, z);

% Ensure the figure is maximized
set(f, 'WindowState', 'maximized');

