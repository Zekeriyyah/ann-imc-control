% MIMO_ESN_Beginner.m - Complete Echo State Network Implementation
% For 3-input, 3-output systems with comprehensive visualization

clear all; close all; clc;

%% Step 1: Load and Prepare Data
% Load your training and testing data
disp('Loading data...');
load train_data.mat;
load test_data.mat;

% Extract 3 inputs and 3 outputs from training data
y_train_un = [train.training.signals(1).values, ... % Output 1
              train.training.signals(3).values, ... % Output 2
              train.training.signals(5).values];    % Output 3
              
u_train_un = [train.training.signals(2).values, ... % Input 1
              train.training.signals(4).values, ... % Input 2
              train.training.signals(6).values];    % Input 3

% Extract 3 inputs and 3 outputs from test data
y_test_un = [test.testing.signals(1).values, ... % Output 1
             test.testing.signals(3).values, ... % Output 2
             test.testing.signals(5).values];    % Output 3
              
u_test_un = [test.testing.signals(2).values, ... % Input 1
             test.testing.signals(4).values, ... % Input 2
             test.testing.signals(6).values];    % Input 3

% Get time vectors
time_train = train.training.time(1:size(y_train_un,1));
time_test = test.testing.time(1:size(y_test_un,1));

%% Step 2: Normalize Data (Z-score normalization)
disp('Normalizing data...');
num_inputs = size(u_train_un, 2);
num_outputs = size(y_train_un, 2);

% Calculate mean and std for normalization
u_mean = mean(u_train_un);
u_std = std(u_train_un);
y_mean = mean(y_train_un);
y_std = std(y_train_un);

% Normalize training data
u_train = (u_train_un - u_mean) ./ u_std;
y_train = (y_train_un - y_mean) ./ y_std;

% Normalize test data
u_test = (u_test_un - u_mean) ./ u_std;
y_test = (y_test_un - y_mean) ./ y_std;

%% Step 3: Set Up ESN Parameters
disp('Setting up ESN parameters...');
% Reservoir parameters
reservoir_size = 300;      % Number of neurons in the reservoir
spectral_radius = 0.95;    % Should be < 1 for stability
input_scaling = 0.5;       % Scaling of input weights
leak_rate = 0.3;           % Between 0 (slow) and 1 (fast)
sparsity = 0.7;            % Fraction of zero weights in reservoir

% Training parameters
washout = 100;             % Initial steps to ignore
reg_param = 1e-6;          % Regularization parameter

%% Step 4: Initialize the ESN
disp('Initializing ESN...');
% Input weights (including bias term)
Win = (rand(reservoir_size, 1 + num_inputs) - 0.5) * input_scaling;

% Reservoir weights (sparse matrix)
Wres = sprandn(reservoir_size, reservoir_size, sparsity);
Wres(Wres ~= 0) = Wres(Wres ~= 0) - 0.5;

% Adjust spectral radius (for stability)
opts.tol = 1e-2;
current_radius = max(abs(eigs(Wres, 1, 'lm', opts)));
Wres = Wres * (spectral_radius / current_radius);

%% Step 5: Train the ESN
disp('Training ESN...');
% Collect reservoir states
R = zeros(reservoir_size, size(u_train,1)-washout);
r = zeros(reservoir_size, 1);

for t = 1:size(u_train,1)
    % Current input with bias term
    u_in = [1; u_train(t,:)'];
    
    % Update reservoir state
    r = (1-leak_rate)*r + leak_rate*tanh(Win*u_in + Wres*r);
    
    % Store state after washout period
    if t > washout
        R(:,t-washout) = r;
    end
end

% Prepare targets (ignore washout period)
Y_target = y_train(washout+1:end,:)';

% Train output weights (ridge regression)
R_reg = [R; ones(1,size(R,2))]; % Add bias term
Wout = Y_target * R_reg' / (R_reg * R_reg' + reg_param*eye(size(R_reg,1)));

%% Step 6: Test the ESN
disp('Testing ESN...');
% Initialize test states
R_test = zeros(reservoir_size, size(u_test,1));
r_test = zeros(reservoir_size, 1);
test_pred = zeros(size(u_test,1), num_outputs);

for t = 1:size(u_test,1)
    % Current input with bias term
    u_in = [1; u_test(t,:)'];
    
    % Update reservoir state
    r_test = (1-leak_rate)*r_test + leak_rate*tanh(Win*u_in + Wres*r_test);
    R_test(:,t) = r_test;
    
    % Make prediction
    test_pred(t,:) = (Wout * [r_test; 1])';
end

% Un-normalize predictions
test_pred_un = test_pred .* y_std + y_mean;

%% Step 7: Evaluate Performance
disp('Calculating metrics...');
% Training prediction (for reference)
train_pred = (Wout * R_reg)';
train_pred_un = train_pred .* y_std + y_mean;

% Calculate metrics for each output
metrics_train = cell(1, num_outputs);
metrics_test = cell(1, num_outputs);

for i = 1:num_outputs
    % Training metrics
    metrics_train{i} = calculate_metrics(...
        y_train_un(washout+1:end,i), train_pred_un(:,i));
    
    % Test metrics
    metrics_test{i} = calculate_metrics(...
        y_test_un(:,i), test_pred_un(:,i));
end

%% Step 8: Visualize Results
disp('Creating plots...');
% Plot predictions vs actual for each output
figure('Position', [100, 100, 1200, 800]);

for i = 1:num_outputs
    % Training data plot
    subplot(3,2,2*i-1);
    plot(time_train(washout+1:end), y_train_un(washout+1:end,i), 'b-', 'LineWidth', 1.5);
    hold on;
    plot(time_train(washout+1:end), train_pred_un(:,i), 'r--', 'LineWidth', 1);
    title(['Output ' num2str(i) ' - Training']);
    xlabel('Time');
    ylabel('Value');
    legend('Actual', 'Predicted');
    grid on;
    
    % Test data plot
    subplot(3,2,2*i);
    plot(time_test, y_test_un(:,i), 'b-', 'LineWidth', 1.5);
    hold on;
    plot(time_test, test_pred_un(:,i), 'r--', 'LineWidth', 1);
    title(['Output ' num2str(i) ' - Testing']);
    xlabel('Time');
    ylabel('Value');
    legend('Actual', 'Predicted');
    grid on;
end

% Plot reservoir states
figure;
imagesc(R_test);
colorbar;
title('Reservoir State Activations');
xlabel('Time Steps');
ylabel('Reservoir Neurons');

%% Step 9: Display Results
disp('=== Training Metrics ===');
for i = 1:num_outputs
    fprintf('Output %d: FIT=%.2f, R²=%.4f, MAE=%.4f, RMSE=%.4f\n', ...
            i, metrics_train{i}.FIT, metrics_train{i}.R2, ...
            metrics_train{i}.MAE, metrics_train{i}.RMSE);
end

disp('=== Test Metrics ===');
for i = 1:num_outputs
    fprintf('Output %d: FIT=%.2f, R²=%.4f, MAE=%.4f, RMSE=%.4f\n', ...
            i, metrics_test{i}.FIT, metrics_test{i}.R2, ...
            metrics_test{i}.MAE, metrics_test{i}.RMSE);
end

% Check stability
[isStable, eig_ratio] = check_stability(Wres, spectral_radius);
fprintf('\n=== Stability Analysis ===\n');
fprintf('Desired Spectral Radius: %.4f\n', spectral_radius);
fprintf('Actual Spectral Radius: %.4f\n', eig_ratio);
fprintf('System is stable: %d\n', isStable);

%% Helper Functions
function metrics = calculate_metrics(y_true, y_pred)
    % Remove any NaN values
    valid_idx = ~isnan(y_true) & ~isnan(y_pred);
    y_true = y_true(valid_idx);
    y_pred = y_pred(valid_idx);
    
    % Calculate residuals
    residuals = y_true - y_pred;
    y_mean = mean(y_true);
    
    % FIT Index (0-100%, higher is better)
    numerator = norm(y_true - y_pred);
    denominator = norm(y_true - y_mean);
    if denominator > 0
        metrics.FIT = 100 * (1 - numerator/denominator);
    else
        metrics.FIT = NaN;
    end
    
    % R-squared (0-1, higher is better)
    SS_res = sum(residuals.^2);
    SS_tot = sum((y_true - y_mean).^2);
    if SS_tot > 0
        metrics.R2 = 1 - SS_res/SS_tot;
    else
        metrics.R2 = NaN;
    end
    
    % MAE (Mean Absolute Error, lower is better)
    metrics.MAE = mean(abs(residuals));
    
    % RMSE (Root Mean Square Error, lower is better)
    metrics.RMSE = sqrt(mean(residuals.^2));
end

function [isStable, eig_ratio] = check_stability(Wres, desired_radius)
    % Check stability using spectral radius
    opts.tol = 1e-2;
    current_radius = max(abs(eigs(Wres, 1, 'lm', opts)));
    eig_ratio = current_radius;
    isStable = current_radius <= desired_radius;
end