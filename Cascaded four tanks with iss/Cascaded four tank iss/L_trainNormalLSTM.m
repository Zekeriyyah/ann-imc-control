% MATLAB built-in LSTM training for 4-tank system
% Using trainNetwork function with LSTM layer - CORRECTED VERSION

close all; clear all; clc;

%% Load and Prepare Data
load train_data.mat
load test_data.mat

% Extract training data (2 inputs, 4 outputs)
y_train_un = [train.train4.signals(2).values, ... % output 1
              train.train4.signals(5).values, ... % output 2
              train.train4.signals(1).values, ... % output 3
              train.train4.signals(4).values];    % output 4
              
u_train_un = [train.train4.signals(3).values, ... % Input 1
              train.train4.signals(6).values];    % Input 2

% Extract testing data
y_test_un = [test.test4.signals(2).values, ... % output 1
             test.test4.signals(5).values, ... % output 2
             test.test4.signals(1).values, ... % output 3
             test.test4.signals(4).values];    % output 4
              
u_test_un = [test.test4.signals(3).values, ... % Input 1
             test.test4.signals(6).values];    % Input 2

% Data validation
fprintf('Data validation:\n');
fprintf('Training data: %d samples\n', size(u_train_un, 1));
fprintf('Testing data: %d samples\n', size(u_test_un, 1));
fprintf('Input dimensions: %d\n', size(u_train_un, 2));
fprintf('Output dimensions: %d\n', size(y_train_un, 2));

%% Prepare Data for MATLAB LSTM - IMPROVED VERSION
% Normalize data 
u_mean = mean(u_train_un);
u_std = std(u_train_un);
y_mean = mean(y_train_un);
y_std = std(y_train_un);

u_train_norm = (u_train_un - u_mean) ./ u_std;
y_train_norm = (y_train_un - y_mean) ./ y_std;
u_test_norm = (u_test_un - u_mean) ./ u_std;
y_test_norm = (y_test_un - y_mean) ./ y_std;

% Create time-lagged features
lag = 2;
num_inputs = size(u_train_un, 2);
num_outputs = size(y_train_un, 2);

% Prepare sequences for LSTM - CORRECTED APPROACH
XTrain = {};
YTrain = {};

for i = (lag+1):size(u_train_norm, 1)
    % Input sequence: [lagged outputs, lagged inputs, current input]
    input_seq = [];
    
    % Add lagged outputs (from t-2 to t-1)
    for l = 1:lag
        input_seq = [input_seq; y_train_norm(i-l, :)];
    end
    
    % Add lagged inputs (from t-2 to t-1)  
    for l = 1:lag
        input_seq = [input_seq; u_train_norm(i-l, :)];
    end
    
    % Current input (time t)
    input_seq = [input_seq; u_train_norm(i, :)];
    
    % Target: current outputs (time t)
    target_seq = y_train_norm(i, :)';
    
    XTrain{end+1} = input_seq';  % Transpose to features x time steps
    YTrain{end+1} = target_seq;  % Single output for each sequence
end

% Prepare test data similarly
XTest = {};
YTest = {};

for i = (lag+1):size(u_test_norm, 1)
    input_seq = [];
    
    for l = 1:lag
        input_seq = [input_seq; y_test_norm(i-l, :)];
    end
    
    for l = 1:lag
        input_seq = [input_seq; u_test_norm(i-l, :)];
    end
    
    input_seq = [input_seq; u_test_norm(i, :)];
    target_seq = y_test_norm(i, :)';
    
    XTest{end+1} = input_seq';
    YTest{end+1} = target_seq;
end

fprintf('Training sequences: %d\n', numel(XTrain));
fprintf('Test sequences: %d\n', numel(XTest));
fprintf('Input feature size: %d\n', size(XTrain{1}, 2));
fprintf('Sequence length: %d\n', size(XTrain{1}, 1));

%% Define LSTM Network Architecture - CORRECTED
inputSize = size(XTrain{1}, 2); % Number of features per time step
numHiddenUnits = 50; % Number of LSTM units
numResponses = num_outputs; % Number of outputs

% CORRECTED LAYER ARCHITECTURE
layers = [
    sequenceInputLayer(inputSize, 'Name', 'input')
    
    % First LSTM layer - using 'last' output mode for many-to-one prediction
    lstmLayer(numHiddenUnits, 'OutputMode', 'last', 'Name', 'lstm1')
    
    % Dropout layer for regularization
    dropoutLayer(0.2, 'Name', 'dropout1')
    
    % Fully connected layer
    fullyConnectedLayer(floor(numHiddenUnits/2), 'Name', 'fc1')
    
    % ReLU activation
    reluLayer('Name', 'relu')
    
    % Dropout layer
    dropoutLayer(0.1, 'Name', 'dropout2')
    
    % Output layer
    fullyConnectedLayer(numResponses, 'Name', 'output')
    
    % Regression layer for continuous outputs
    regressionLayer('Name', 'regression')
];

% Display network architecture
fprintf('Network Architecture:\n');
disp(layers);
% analyzeNetwork(layers); % Uncomment if you want to see detailed analysis

%% Training Options - IMPROVED
options = trainingOptions('adam', ...
    'MaxEpochs', 150, ... % Increased epochs
    'GradientThreshold', 1, ...
    'InitialLearnRate', 0.005, ... % Slightly higher learning rate
    'LearnRateSchedule', 'piecewise', ...
    'LearnRateDropPeriod', 30, ...
    'LearnRateDropFactor', 0.5, ...
    'Verbose', 1, ...
    'VerboseFrequency', 10, ...
    'Plots', 'training-progress', ...
    'ValidationData', {XTest, YTest}, ...
    'ValidationFrequency', 15, ...
    'Shuffle', 'every-epoch', ...
    'ExecutionEnvironment', 'auto', ...
    'L2Regularization', 0.001); % Added L2 regularization

%% Train the Network
fprintf('Starting LSTM training with MATLAB trainNetwork...\n');
fprintf('Network architecture: %d features -> LSTM(%d) -> FC -> Output(%d)\n', ...
        inputSize, numHiddenUnits, numResponses);

try
    net = trainNetwork(XTrain, YTrain, layers, options);
    fprintf('Training completed successfully!\n');
catch ME
    fprintf('Training failed with error: %s\n', ME.message);
    fprintf('Trying simplified architecture...\n');
    
    % Fallback to simpler architecture
    layers_simple = [
        sequenceInputLayer(inputSize, 'Name', 'input')
        lstmLayer(30, 'OutputMode', 'last', 'Name', 'lstm1')
        fullyConnectedLayer(numResponses, 'Name', 'output')
        regressionLayer('Name', 'regression')
    ];
    
    options_simple = trainingOptions('adam', ...
        'MaxEpochs', 100, ...
        'InitialLearnRate', 0.001, ...
        'Verbose', 1, ...
        'Plots', 'training-progress');
    
    net = trainNetwork(XTrain, YTrain, layers_simple, options_simple);
end

%% Make Predictions
fprintf('Making predictions...\n');

% Training predictions
YPredTrain = predict(net, XTrain, 'ExecutionEnvironment', 'auto');

% Test predictions  
YPredTest = predict(net, XTest, 'ExecutionEnvironment', 'auto');

% Convert predictions from cell array to matrix
y_pred_train = cell2mat(YPredTrain')';  % Corrected indexing
y_pred_test = cell2mat(YPredTest')';

% Get actual values (remove initial lag points)
y_actual_train = y_train_norm(lag+1:end, :)';
y_actual_test = y_test_norm(lag+1:end, :)';

% Ensure same dimensions
min_len = min(size(y_pred_train, 2), size(y_actual_train, 2));
y_pred_train = y_pred_train(:, 1:min_len);
y_actual_train = y_actual_train(:, 1:min_len);

min_len_test = min(size(y_pred_test, 2), size(y_actual_test, 2));
y_pred_test = y_pred_test(:, 1:min_len_test);
y_actual_test = y_actual_test(:, 1:min_len_test);

% Unnormalize predictions
y_pred_train_unnorm = (y_pred_train .* y_std' + y_mean')';
y_pred_test_unnorm = (y_pred_test .* y_std' + y_mean')';

y_actual_train_unnorm = y_train_un(lag+1:end, :);
y_actual_test_unnorm = y_test_un(lag+1:end, :);

% Trim to match lengths
y_actual_train_unnorm = y_actual_train_unnorm(1:size(y_pred_train_unnorm, 1), :);
y_actual_test_unnorm = y_actual_test_unnorm(1:size(y_pred_test_unnorm, 1), :);

%% Calculate Metrics
output_names = {'Tank 1 Level', 'Tank 2 Level', 'Tank 3 Level', 'Tank 4 Level'};
metrics_train = cell(1, num_outputs);
metrics_test = cell(1, num_outputs);

fprintf('\n=== FINAL RESULTS ===\n');
for i = 1:num_outputs
    metrics_train{i} = computeMetrics(y_actual_train_unnorm(:, i), y_pred_train_unnorm(:, i));
    metrics_test{i} = computeMetrics(y_actual_test_unnorm(:, i), y_pred_test_unnorm(:, i));
    
    fprintf('\n%s:\n', output_names{i});
    fprintf('  Training - FIT: %6.2f%%, R²: %6.4f, MAE: %6.4f, RMSE: %6.4f\n', ...
            metrics_train{i}.FIT, metrics_train{i}.R2, metrics_train{i}.MAE, metrics_train{i}.RMSE);
    fprintf('  Testing  - FIT: %6.2f%%, R²: %6.4f, MAE: %6.4f, RMSE: %6.4f\n', ...
            metrics_test{i}.FIT, metrics_test{i}.R2, metrics_test{i}.MAE, metrics_test{i}.RMSE);
end

% Calculate average performance
avg_fit_train = mean([metrics_train{1}.FIT, metrics_train{2}.FIT, metrics_train{3}.FIT, metrics_train{4}.FIT]);
avg_fit_test = mean([metrics_test{1}.FIT, metrics_test{2}.FIT, metrics_test{3}.FIT, metrics_test{4}.FIT]);
fprintf('\nAverage Performance:\n');
fprintf('  Training FIT: %.2f%%, Testing FIT: %.2f%%\n', avg_fit_train, avg_fit_test);

%% Enhanced Plotting
time_train_plot = train.train4.time(lag+1:end);
time_test_plot = test.test4.time(lag+1:end);

% Ensure time vectors match data length
time_train_plot = time_train_plot(1:size(y_actual_train_unnorm, 1));
time_test_plot = time_test_plot(1:size(y_actual_test_unnorm, 1));

% Training results with better visualization
figure(1);
set(gcf, 'Position', [50, 50, 1400, 900]);
for i = 1:num_outputs
    subplot(2, 2, i);
    plot(time_train_plot, y_actual_train_unnorm(:, i), 'r-', 'LineWidth', 1.5); hold on;
    plot(time_train_plot, y_pred_train_unnorm(:, i), 'b--', 'LineWidth', 1.2);
    xlabel('Time (s)'); ylabel('Level'); 
    title(sprintf('%s - Training (FIT: %.1f%%)', output_names{i}, metrics_train{i}.FIT));
    legend('Actual', 'Predicted', 'Location', 'best'); 
    grid on;
    set(gca, 'FontSize', 10);
end
sgtitle('MATLAB LSTM - Training Results', 'FontSize', 14, 'FontWeight', 'bold');

% Test results
figure(2);
set(gcf, 'Position', [100, 100, 1400, 900]);
for i = 1:num_outputs
    subplot(2, 2, i);
    plot(time_test_plot, y_actual_test_unnorm(:, i), 'r-', 'LineWidth', 1.5); hold on;
    plot(time_test_plot, y_pred_test_unnorm(:, i), 'b--', 'LineWidth', 1.2);
    xlabel('Time (s)'); ylabel('Level'); 
    title(sprintf('%s - Testing (FIT: %.1f%%)', output_names{i}, metrics_test{i}.FIT));
    legend('Actual', 'Predicted', 'Location', 'best'); 
    grid on;
    set(gca, 'FontSize', 10);
end
sgtitle('MATLAB LSTM - Test Results', 'FontSize', 14, 'FontWeight', 'bold');

% Scatter plots for correlation analysis
figure(3);
set(gcf, 'Position', [150, 150, 1200, 800]);
for i = 1:num_outputs
    subplot(2, 2, i);
    scatter(y_actual_test_unnorm(:, i), y_pred_test_unnorm(:, i), 20, 'filled', 'MarkerFaceAlpha', 0.6);
    hold on;
    
    % Perfect prediction line
    max_val = max([y_actual_test_unnorm(:, i); y_pred_test_unnorm(:, i)]);
    min_val = min([y_actual_test_unnorm(:, i); y_pred_test_unnorm(:, i)]);
    plot([min_val max_val], [min_val max_val], 'r--', 'LineWidth', 2);
    
    xlabel('Actual'); ylabel('Predicted');
    title(sprintf('%s - Correlation (R²: %.3f)', output_names{i}, metrics_test{i}.R2));
    grid on;
    axis equal;
end
sgtitle('MATLAB LSTM - Prediction vs Actual Correlation', 'FontSize', 14, 'FontWeight', 'bold');

%% Save the Model with Additional Information
training_info = struct();
training_info.inputSize = inputSize;
training_info.numHiddenUnits = numHiddenUnits;
training_info.lag = lag;
training_info.u_mean = u_mean;
training_info.u_std = u_std;
training_info.y_mean = y_mean;
training_info.y_std = y_std;
training_info.metrics_train = metrics_train;
training_info.metrics_test = metrics_test;
training_info.output_names = output_names;

save('MATLAB_LSTM_4tank_model.mat', 'net', 'training_info', '-v7.3');

fprintf('\nMATLAB LSTM model saved to MATLAB_LSTM_4tank_model.mat\n');
fprintf('Model includes training information and metrics.\n');
fprintf('Training completed successfully!\n');

%% Helper Function for Metrics
function metrics = computeMetrics(y_true, y_pred)
    y_true = y_true(:);
    y_pred = y_pred(:);
    valid_idx = ~isnan(y_true) & ~isnan(y_pred);
    y_true = y_true(valid_idx);
    y_pred = y_pred(valid_idx);
    
    if isempty(y_true)
        metrics.FIT = NaN;
        metrics.R2 = NaN;
        metrics.MAE = NaN;
        metrics.RMSE = NaN;
        return;
    end
    
    residuals = y_true - y_pred;
    y_avg = mean(y_true);
    
    % FIT Index
    numerator = norm(y_true - y_pred);
    denominator = norm(y_true - y_avg);
    if denominator > 0
        metrics.FIT = max(min(100 * (1 - numerator/denominator), 100), -100);
    else
        metrics.FIT = NaN;
    end
    
    % R²
    SS_res = sum(residuals.^2);
    SS_tot = sum((y_true - y_avg).^2);
    if SS_tot > 0
        metrics.R2 = max(min(1 - SS_res/SS_tot, 1), -1);
    else
        metrics.R2 = NaN;
    end
    
    % MAE
    metrics.MAE = mean(abs(residuals));
    
    % RMSE
    metrics.RMSE = sqrt(mean(residuals.^2));
end