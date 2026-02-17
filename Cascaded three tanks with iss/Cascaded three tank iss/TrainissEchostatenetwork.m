% Complete MIMO Reservoir Computing (ESN) implementation with:
% - Multiple inputs and outputs (3x3 system)
% - Comprehensive training metrics and visualization
% - Stability constraints and verification
% - Weight analysis and export features
% - Z-score normalization

close all; clear all; clc;

%% Load and Prepare Data
% Load training and testing data 
load train_data.mat
load test_data.mat

% Get initial steady-state values
[~, init_ss] = get_init_op(); 

% Extract training data (3 inputs, 3 outputs)
y_train_un = [train.training.signals(1).values, ... % output 1
              train.training.signals(3).values, ... % output 2
              train.training.signals(5).values];    % output 3
              
u_train_un = [train.training.signals(2).values, ... % Input 1
              train.training.signals(4).values, ... % Input 2
              train.training.signals(6).values];    % Input 3

% Scaling parameters
num_inputs = size(u_train_un, 2);
num_outputs = size(y_train_un, 2);

% Calculate mean and std for z-score normalization
u_mean = mean(u_train_un);
u_std = std(u_train_un);
y_mean = mean(y_train_un);
y_std = std(y_train_un);

% Scale data using z-score normalization
u = (u_train_un - u_mean) ./ u_std;
y = (y_train_un - y_mean) ./ y_std;

% Initial conditions (scaled)
uo = (init_ss(1:num_inputs) - u_mean) ./ u_std;
yo = (init_ss(num_inputs+1:end) - y_mean) ./ y_std;

%% Create time-lagged features for MIMO system
Ndata = size(u, 1);
lag = 2; % Using 2 time steps as in the original example

% Initialize regressor matrices
X = [];
T = [];

% Create lagged features for each output
for out_idx = 1:num_outputs
    for l = 1:lag
        % Create lagged outputs
        if l == 1
            y_lagged = [yo(out_idx), y(1:Ndata-1,out_idx)'];
        else
            y_lagged = [yo(out_idx)*ones(1,l-1), y(1:Ndata-l+1,out_idx)'];
        end
        X = [X; y_lagged];
        
        % Create lagged inputs (same for all outputs)
        for in_idx = 1:num_inputs
            if l == 1
                u_lagged = [uo(in_idx), u(1:Ndata-1,in_idx)'];
            else
                u_lagged = [uo(in_idx)*ones(1,l-1), u(1:Ndata-l+1,in_idx)'];
            end
            X = [X; u_lagged];
        end
    end
end

% Target is current outputs
T = y(1:Ndata,:)';

%% Prepare test data
y_test_un = [test.testing.signals(1).values, ... % output 1
             test.testing.signals(3).values, ... % output 2
             test.testing.signals(5).values];    % output 3
              
u_test_un = [test.testing.signals(2).values, ... % Input 1
             test.testing.signals(4).values, ... % Input 2
             test.testing.signals(6).values];    % Input 3

test_data_size = size(u_test_un, 1);
u_test = (u_test_un - u_mean) ./ u_std;
y_test = (y_test_un - y_mean) ./ y_std;

% Create test regressors
X_test = [];
for out_idx = 1:num_outputs
    for l = 1:lag
        % Create lagged outputs
        if l == 1
            y_lagged = [yo(out_idx), y_test(1:test_data_size-1,out_idx)'];
        else
            y_lagged = [yo(out_idx)*ones(1,l-1), y_test(1:test_data_size-l+1,out_idx)'];
        end
        X_test = [X_test; y_lagged];
        
        % Create lagged inputs
        for in_idx = 1:num_inputs
            if l == 1
                u_lagged = [uo(in_idx), u_test(1:test_data_size-1,in_idx)'];
            else
                u_lagged = [uo(in_idx)*ones(1,l-1), u_test(1:test_data_size-l+1,in_idx)'];
            end
            X_test = [X_test; u_lagged];
        end
    end
end

Y_test = y_test(1:end,:)';

time_train = train.training.time(1:size(y_train_un,1));
time_test = test.testing.time(1:size(y_test_un,1));

%% ESN Parameters
reservoir_size = 1000; % Number of reservoir neurons
spectral_radius = 0.99; % Desired spectral radius
input_scaling = 0.2; % Scaling of input weights
leak_rate = 0.33; % Leaky integration rate
sparsity = 0.4; % Sparsity of reservoir connections
reg_param = 1e-6; % Regularization parameter

%% Initialize ESN
[Win, Wres] = initializeESN(num_inputs, num_outputs, reservoir_size, ...
                           spectral_radius, input_scaling, sparsity);

%% Train ESN (Teacher Forcing)
% Collect reservoir statesa
washout = 10; % Initial washout period
X_train = X(:,washout+1:end);
T_train = T(:,washout+1:end);

R = zeros(reservoir_size, size(X_train,2));
r = zeros(reservoir_size, 1);

for t = 1:size(X_train,2)
    u_in = X_train(1:num_inputs,t); % Current input
    r = (1-leak_rate)*r + leak_rate*tanh(Win*[1; u_in] + Wres*r);
    R(:,t) = r;
end

% Train output weights with ridge regression
R_reg = [R; ones(1,size(R,2))]; % Include bias term
Wout = T_train * R_reg' / (R_reg * R_reg' + reg_param * eye(size(R_reg,1)));

% Training prediction
train_pred_scaled = Wout * R_reg;

%% Test ESN (Autonomous)
X_test = X_test(:,washout+1:end);
Y_test = Y_test(:,washout+1:end);

R_test = zeros(reservoir_size, size(X_test,2));
r_test = zeros(reservoir_size, 1);
test_pred_scaled = zeros(num_outputs, size(X_test,2));

for t = 1:size(X_test,2)
    u_in = X_test(1:num_inputs,t); % Current input
    r_test = (1-leak_rate)*r_test + leak_rate*tanh(Win*[1; u_in] + Wres*r_test);
    R_test(:,t) = r_test;
    test_pred_scaled(:,t) = Wout * [r_test; 1];
end

%% Unscale predictions
train_pred = zeros(size(train_pred_scaled));
test_pred = zeros(size(test_pred_scaled));
for i = 1:num_outputs
    train_pred(i,:) = train_pred_scaled(i,:) * y_std(i) + y_mean(i);
    test_pred(i,:) = test_pred_scaled(i,:) * y_std(i) + y_mean(i);
end

% Get corresponding true values
y_train_true = y_train_un(washout+1:end,:)';
y_test_true = y_test_un(washout+1:end,:)';

%% Compute Metrics
metrics_train = cell(1, num_outputs);
metrics_test = cell(1, num_outputs);
for i = 1:num_outputs
    metrics_train{i} = computeMetrics(y_train_true(i,:)', train_pred(i,:)');
    metrics_test{i} = computeMetrics(y_test_true(i,:)', test_pred(i,:)');
end

%% Stability Analysis
[isStable, eig_ratio] = checkESNStability(Wres, spectral_radius);

%% Save Model
save('mimo_esn_model.mat', 'Win', 'Wres', 'Wout', 'leak_rate', ...
     'u_mean', 'u_std', 'y_mean', 'y_std', 'metrics_train', 'metrics_test', ...
     'spectral_radius', 'isStable', 'eig_ratio', '-v7.3');

%% Plot Results
% Prediction vs Actual - Training Data
figure(1);
for i = 1:num_outputs
    subplot(num_outputs, 1, i);
    plot(time_train(washout+1:end), y_train_true(i,:), 'r-', 'LineWidth', 1.5); hold on;
    plot(time_train(washout+1:end), train_pred(i,:), 'b--', 'LineWidth', 1.5);
    xlabel('Time (s)'); 
    ylabel(['Output ' num2str(i)]); 
    title(['Training Data - Output ' num2str(i)]);
    legend('Actual', 'Predicted', 'Location', 'best'); 
    grid on;
end

% Prediction vs Actual - Test Data
figure(2);
for i = 1:num_outputs
    subplot(num_outputs, 1, i);
    plot(time_test(washout+1:end), y_test_true(i,:), 'r-', 'LineWidth', 1.5); hold on;
    plot(time_test(washout+1:end), test_pred(i,:), 'b--', 'LineWidth', 1.5);
    xlabel('Time (s)'); 
    ylabel(['Output ' num2str(i)]); 
    title(['Test Data - Output ' num2str(i)]);
    legend('Actual', 'Predicted', 'Location', 'best'); 
    grid on;
end

% Reservoir States Visualization
figure(3);
imagesc(R_test); colorbar;
xlabel('Time Steps');
ylabel('Reservoir Neurons');
title('Reservoir State Activations');

% Weight Visualization
figure(4);
subplot(2,2,1);
imagesc(Win); colorbar; title('Input Weights');
xlabel('Input Dimension'); ylabel('Reservoir Units');

subplot(2,2,2);
spy(Wres); title('Reservoir Connections');
xlabel('Reservoir Units'); ylabel('Reservoir Units');

subplot(2,2,3);
histogram(Win); title('Input Weight Distribution');
xlabel('Weight Value'); ylabel('Count');

subplot(2,2,4);
histogram(Wres(Wres~=0)); title('Reservoir Weight Distribution');
xlabel('Weight Value'); ylabel('Count');

%% Display Results
fprintf('\n=== Training Metrics ===\n');
for i = 1:num_outputs
    fprintf('Output %d: FIT=%.2f, R²=%.4f, MAE=%.4f, RMSE=%.4f\n', ...
            i, metrics_train{i}.FIT, metrics_train{i}.R2, ...
            metrics_train{i}.MAE, metrics_train{i}.RMSE);
end

fprintf('\n=== Test Metrics ===\n');
for i = 1:num_outputs
    fprintf('Output %d: FIT=%.2f, R²=%.4f, MAE=%.4f, RMSE=%.4f\n', ...
            i, metrics_test{i}.FIT, metrics_test{i}.R2, ...
            metrics_test{i}.MAE, metrics_test{i}.RMSE);
end

fprintf('\n=== Stability Analysis ===\n');
fprintf('Spectral Radius: %.4f\n', spectral_radius);
fprintf('Actual Spectral Radius: %.4f\n', eig_ratio);
fprintf('System is stable: %d\n', isStable);

%% Helper Functions
function [Win, Wres] = initializeESN(num_inputs, num_outputs, reservoir_size, ...
                                    spectral_radius, input_scaling, sparsity)
    % Initialize input weights (including bias term)
    Win = (rand(reservoir_size, 1 + num_inputs) - 0.5) * input_scaling;
    
    % Initialize reservoir weights
    Wres = sprandn(reservoir_size, reservoir_size, sparsity);
    Wres(Wres ~= 0) = Wres(Wres ~= 0) - 0.5;
    
    % Adjust spectral radius using eigs for sparse matrices
    opts.tol = 1e-2; % Faster computation with reduced accuracy
    current_radius = max(abs(eigs(Wres, 1, 'lm', opts))); % Largest magnitude eigenvalue
    
    if current_radius > 0
        Wres = Wres * (spectral_radius / current_radius);
    else
        warning('Reservoir matrix has zero spectral radius');
    end
end

function [isStable, eig_ratio] = checkESNStability(Wres, desired_radius)
    % Check if reservoir is stable by comparing spectral radii
    opts.tol = 1e-2; % Faster computation with reduced accuracy
    current_radius = max(abs(eigs(Wres, 1, 'lm', opts))); % Largest magnitude eigenvalue
    eig_ratio = current_radius;
    isStable = current_radius <= desired_radius;
end

function metrics = computeMetrics(y_true, y_pred)
    y_true = y_true(:);
    y_pred = y_pred(:);
    valid_idx = ~isnan(y_true) & ~isnan(y_pred);
    y_true = y_true(valid_idx);
    y_pred = y_pred(valid_idx);
    
    residuals = y_true - y_pred;
    y_avg = mean(y_true);
    
    % FIT Index
    numerator = norm(y_true - y_pred);
    denominator = norm(y_true - y_avg);
    if denominator > 0
        metrics.FIT = 100 * (1 - numerator/denominator);
    else
        metrics.FIT = NaN;
    end
    
    % R²
    SS_res = sum(residuals.^2);
    SS_tot = sum((y_true - y_avg).^2);
    if SS_tot > 0
        metrics.R2 = 1 - SS_res/SS_tot;
    else
        metrics.R2 = NaN;
    end
    
    % MAE
    metrics.MAE = mean(abs(residuals));
    
    % RMSE
    metrics.RMSE = sqrt(mean(residuals.^2));
    
    % MSE
    metrics.MSE = mean(residuals.^2);
end