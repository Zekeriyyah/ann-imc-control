% Complete MIMO Reservoir Computing (ESN) Implementation
% Optimized for stability and performance with 3x3 systems

close all; clear; clc;

%% Load and Prepare Data
try
    load train_data.mat;
    load test_data.mat;
catch
    error('Failed to load data files. Ensure train_data.mat and test_data.mat exist.');
end

% Extract 3 inputs and 3 outputs
y_train_un = [train.training.signals(1).values, train.training.signals(3).values, train.training.signals(5).values];
u_train_un = [train.training.signals(2).values, train.training.signals(4).values, train.training.signals(6).values];
y_test_un = [test.testing.signals(1).values, test.testing.signals(3).values, test.testing.signals(5).values];
u_test_un = [test.testing.signals(2).values, test.testing.signals(4).values, test.testing.signals(6).values];

% Normalization
[u, u_mean, u_std] = zscore(u_train_un);
[y, y_mean, y_std] = zscore(y_train_un);
u_test = (u_test_un - u_mean) ./ u_std;
y_test = (y_test_un - y_mean) ./ y_std;

time_train = train.training.time(1:size(y_train_un,1));
time_test = test.testing.time(1:size(y_test_un,1));

%% ESN Parameters (Optimized)
params.reservoir_size = 400;       % Increased from 350 for better capacity
params.spectral_radius = 0.85;     % Better balance than 0.8
params.input_scaling = [0.4; 0.6; 0.3]'; % Output-specific scaling
params.leak_rate = [0.25; 0.35; 0.2]';   % Output-specific leak rates
params.sparsity = 0.2;             % Increased from 0.1 for better connectivity
params.reg_param = 1e-6;
params.washout = 150;              % Increased washout period

%% Initialize ESN with Stability Checks
[Win, Wres] = initializeESN(size(u,2), size(y,2), params);

%% Train ESN
[R, states] = collectReservoirStates(Win, Wres, u, params);

% Train output weights with regularization
R_reg = [R; ones(1,size(R,2))];
Wout = y(params.washout+1:end,:)' * R_reg' / (R_reg * R_reg' + params.reg_param*eye(size(R_reg,1)));

%% Test ESN
[test_pred, R_test] = predictESN(Win, Wres, Wout, u_test, params);

% Unnormalize predictions
train_pred = states.train_pred .* y_std + y_mean;
test_pred = test_pred .* y_std + y_mean;
y_train_true = y_train_un(params.washout+1:end,:);
y_test_true = y_test_un;

%% Evaluate and Visualize
metrics_train = evaluatePerformance(y_train_true, states.train_pred);
metrics_test = evaluatePerformance(y_test_true, test_pred);

plotResults(time_train, time_test, y_train_true, y_test_true, ...
            states.train_pred, test_pred, R_test, Win, Wres);

displayMetrics(metrics_train, metrics_test, params);

%% Core Functions
function [Win, Wres] = initializeESN(num_inputs, num_outputs, params)
    % Input weights with bias
    Win = (rand(params.reservoir_size, 1 + num_inputs) - 0.5) .* ...
          [ones(params.reservoir_size,1), repmat(params.input_scaling, params.reservoir_size,1)];
    
    % Sparse reservoir weights
    Wres = sprandn(params.reservoir_size, params.reservoir_size, params.sparsity);
    Wres(Wres ~= 0) = Wres(Wres ~= 0) - 0.5;
    
    % Ensure stability
    opts.tol = 1e-2;
    max_eig = max(abs(eigs(Wres, 1, 'lm', opts)));
    if max_eig > 0
        Wres = Wres * (params.spectral_radius / max_eig);
    else
        error('Reservoir initialization failed - zero spectral radius');
    end
end

function [R, states] = collectReservoirStates(Win, Wres, u, params)
    R = zeros(params.reservoir_size, size(u,1)-params.washout);
    r = zeros(params.reservoir_size, 1);
    states.train_pred = zeros(size(u,1)-params.washout, size(u,2));
    
    for t = 1:size(u,1)
        u_in = [1; u(t,:)'];
        r = (1-params.leak_rate(1))*r + params.leak_rate(1)*tanh(Win*u_in + Wres*r);
        
        if t > params.washout
            R(:,t-params.washout) = r;
            states.train_pred(t-params.washout,:) = r;
        end
    end
end

function [test_pred, R_test] = predictESN(Win, Wres, Wout, u_test, params)
    R_test = zeros(params.reservoir_size, size(u_test,1));
    r_test = zeros(params.reservoir_size, 1);
    test_pred = zeros(size(u_test,1), size(u_test,2));
    
    for t = 1:size(u_test,1)
        u_in = [1; u_test(t,:)'];
        r_test = (1-params.leak_rate(1))*r_test + params.leak_rate(1)*tanh(Win*u_in + Wres*r_test);
        R_test(:,t) = r_test;
        test_pred(t,:) = (Wout * [r_test; 1])';
    end
end

%% Utility Functions
function metrics = evaluatePerformance(y_true, y_pred)
    for i = 1:size(y_true,2)
        residuals = y_true(:,i) - y_pred(:,i);
        metrics(i).FIT = 100 * (1 - norm(residuals)/norm(y_true(:,i)-mean(y_true(:,i))));
        metrics(i).R2 = 1 - sum(residuals.^2)/sum((y_true(:,i)-mean(y_true(:,i))).^2);
        metrics(i).MAE = mean(abs(residuals));
        metrics(i).RMSE = sqrt(mean(residuals.^2));
    end
end

function plotResults(time_train, time_test, y_train, y_test, train_pred, test_pred, R_test, Win, Wres)
    % Prediction plots
    figure('Position', [100, 100, 1200, 800]);
    for i = 1:3
        subplot(3,2,2*i-1);
        plot(time_train, y_train(:,i), 'b', time_train, train_pred(:,i), 'r--');
        title(['Output ' num2str(i) ' - Training']);
        
        subplot(3,2,2*i);
        plot(time_test, y_test(:,i), 'b', time_test, test_pred(:,i), 'r--');
        title(['Output ' num2str(i) ' - Testing']);
    end
    
    % Weight visualizations
    figure;
    subplot(2,2,1); imagesc(Win); colorbar; title('Input Weights');
    subplot(2,2,2); spy(Wres); title('Reservoir Connections');
    subplot(2,2,3); histogram(nonzeros(Wres)); title('Reservoir Weight Distribution');
    subplot(2,2,4); imagesc(R_test); colorbar; title('Reservoir States');
end

function displayMetrics(metrics_train, metrics_test, params)
    fprintf('\n=== Optimized ESN Parameters ===\n');
    disp(params);
    
    fprintf('\n=== Training Metrics ===\n');
    for i = 1:3
        fprintf('Output %d: FIT=%.2f, R²=%.4f, MAE=%.4f, RMSE=%.4f\n', ...
                i, metrics_train(i).FIT, metrics_train(i).R2, ...
                metrics_train(i).MAE, metrics_train(i).RMSE);
    end
    
    fprintf('\n=== Test Metrics ===\n');
    for i = 1:3
        fprintf('Output %d: FIT=%.2f, R²=%.4f, MAE=%.4f, RMSE=%.4f\n', ...
                i, metrics_test(i).FIT, metrics_test(i).R2, ...
                metrics_test(i).MAE, metrics_test(i).RMSE);
    end
end