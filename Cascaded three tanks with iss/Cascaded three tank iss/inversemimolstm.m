% Complete MIMO LSTM Inverse Model implementation with:
% - Forward and inverse model training
% - Comprehensive training metrics and visualization
% - Stability constraints and verification
% - Weight analysis and export features
% - Z-score normalization

close all;
clear all; 
clc;

%% Load and Prepare Data
load train_data.mat
load test_data.mat

% Get initial steady-state values (modify with your actual function)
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

% Initialize regressor matrices for forward model (predict outputs)
X_forward = [];
T_forward = y(1:Ndata,:)'; % Targets are current outputs

% Initialize regressor matrices for inverse model (predict inputs)
X_inverse = [];
T_inverse = u(1:Ndata,:)'; % Targets are current inputs

% Create lagged features for both models
for out_idx = 1:num_outputs
    for l = 1:lag
        % Create lagged outputs (for both models)
        if l == 1
            y_lagged = [yo(out_idx), y(1:Ndata-1,out_idx)'];
        else
            y_lagged = [yo(out_idx)*ones(1,l-1), y(1:Ndata-l+1,out_idx)'];
        end
        X_forward = [X_forward; y_lagged];
        X_inverse = [X_inverse; y_lagged];
        
        % Create lagged inputs (for both models)
        for in_idx = 1:num_inputs
            if l == 1
                u_lagged = [uo(in_idx), u(1:Ndata-1,in_idx)'];
            else
                u_lagged = [uo(in_idx)*ones(1,l-1), u(1:Ndata-l+1,in_idx)'];
            end
            X_forward = [X_forward; u_lagged];
            X_inverse = [X_inverse; u_lagged];
        end
    end
end

% For inverse model, add future outputs as features
for out_idx = 1:num_outputs
    future_y = [y(2:Ndata,out_idx)', yo(out_idx)]; % y(k+1)
    X_inverse = [X_inverse; future_y];
end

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

% Create test regressors for both models
X_forward_test = [];
X_inverse_test = [];

for out_idx = 1:num_outputs
    for l = 1:lag
        % Create lagged outputs
        if l == 1
            y_lagged = [yo(out_idx), y_test(1:test_data_size-1,out_idx)'];
        else
            y_lagged = [yo(out_idx)*ones(1,l-1), y_test(1:test_data_size-l+1,out_idx)'];
        end
        X_forward_test = [X_forward_test; y_lagged];
        X_inverse_test = [X_inverse_test; y_lagged];
        
        % Create lagged inputs
        for in_idx = 1:num_inputs
            if l == 1
                u_lagged = [uo(in_idx), u_test(1:test_data_size-1,in_idx)'];
            else
                u_lagged = [uo(in_idx)*ones(1,l-1), u_test(1:test_data_size-l+1,in_idx)'];
            end
            X_forward_test = [X_forward_test; u_lagged];
            X_inverse_test = [X_inverse_test; u_lagged];
        end
    end
end

% For inverse model test, add future outputs
for out_idx = 1:num_outputs
    future_y_test = [y_test(2:test_data_size,out_idx)', yo(out_idx)]; % y(k+1)
    X_inverse_test = [X_inverse_test; future_y_test];
end

Y_forward_test = y_test(1:end,:)';
Y_inverse_test = u_test(1:end,:)';

time_train = train.training.time(1:size(y_train_un,1));
time_test = test.testing.time(1:size(y_test_un,1));

%% Training Parameters
options = struct();
options.maxEpochs = 500;
options.miniBatchSize = 64;
options.learningRate = 0.001;
options.lambda = 0.01; % Stability penalty weight
options.gradClipThreshold = 1.0; % Gradient clipping threshold
num_hidden_units = 20; % Increased for MIMO system

%% Train Forward Model
fprintf('\nTraining Forward Model...\n');
net_forward = initializeMIMOLSTM(size(X_forward,1), num_hidden_units, num_outputs);
[net_forward, forward_metrics] = trainLSTM(net_forward, X_forward, T_forward, ...
                                          X_forward_test, Y_forward_test, ...
                                          y_train_un, y_test_un, y_mean, y_std, ...
                                          u_std, options, 'Forward');

%% Train Inverse Model
fprintf('\nTraining Inverse Model...\n');
net_inverse = initializeMIMOLSTM(size(X_inverse,1), num_hidden_units, num_inputs);
[net_inverse, inverse_metrics] = trainLSTM(net_inverse, X_inverse, T_inverse, ...
                                          X_inverse_test, Y_inverse_test, ...
                                          u_train_un, u_test_un, u_mean, u_std, ...
                                          u_std, options, 'Inverse');

%% Combined System Evaluation
% Test the cascaded system (inverse then forward model)
test_pred_inverse_scaled = predictStableLSTM(net_inverse, X_inverse_test);
test_pred_inverse = zeros(size(test_pred_inverse_scaled));
for i = 1:num_inputs
    test_pred_inverse(i,:) = test_pred_inverse_scaled(i,:) * u_std(i) + u_mean(i);
end

% Create input features for forward model using predicted inputs
X_forward_test_pred = [];
for out_idx = 1:num_outputs
    for l = 1:lag
        % Create lagged outputs
        if l == 1
            y_lagged = [yo(out_idx), y_test(1:test_data_size-1,out_idx)'];
        else
            y_lagged = [yo(out_idx)*ones(1,l-1), y_test(1:test_data_size-l+1,out_idx)'];
        end
        X_forward_test_pred = [X_forward_test_pred; y_lagged];
        
        % Create lagged inputs using predicted inputs
        for in_idx = 1:num_inputs
            if l == 1
                u_lagged = [uo(in_idx), test_pred_inverse_scaled(in_idx,1:test_data_size-1)];
            else
                u_lagged = [uo(in_idx)*ones(1,l-1), test_pred_inverse_scaled(in_idx,1:test_data_size-l+1)];
            end
            X_forward_test_pred = [X_forward_test_pred; u_lagged];
        end
    end
end

% Predict outputs using predicted inputs
test_pred_forward_scaled = predictStableLSTM(net_forward, X_forward_test_pred);
test_pred_forward = zeros(size(test_pred_forward_scaled));
for i = 1:num_outputs
    test_pred_forward(i,:) = test_pred_forward_scaled(i,:) * y_std(i) + y_mean(i);
end

% Calculate cascaded system metrics
cascaded_metrics = cell(1, num_outputs);
for i = 1:num_outputs
    cascaded_metrics{i} = computeMetrics(y_test_un(:,i), test_pred_forward(i,:)');
end

%% Save Models and Results
save('mimo_lstm_models.mat', 'net_forward', 'net_inverse', ...
     'u_mean', 'u_std', 'y_mean', 'y_std', ...
     'forward_metrics', 'inverse_metrics', 'cascaded_metrics', '-v7.3');

%% Plot Results
plotTrainingResults(time_train, time_test, ...
                   y_train_un, y_test_un, ...
                   u_train_un, u_test_un, ...
                   net_forward, net_inverse, ...
                   X_forward, X_inverse, ...
                   X_forward_test, X_inverse_test, ...
                   y_mean, y_std, u_mean, u_std, ...
                   forward_metrics, inverse_metrics);

%% Helper Functions
function [net, metrics] = trainLSTM(net, X, T, X_test, Y_test, ...
                                   true_train, true_test, ...
                                   output_mean, output_std, input_scale, ...
                                   options, model_type)
    % Training loop for LSTM network
    num_samples = size(X, 2);
    num_batches = ceil(num_samples / options.miniBatchSize);
    
    train_loss_history = zeros(1, options.maxEpochs);
    test_loss_history = zeros(1, options.maxEpochs);
    fit_history = zeros(size(T,1), options.maxEpochs);
    r2_history = zeros(size(T,1), options.maxEpochs);
    mae_history = zeros(size(T,1), options.maxEpochs);
    rmse_history = zeros(size(T,1), options.maxEpochs);
    stability_history = false(1, options.maxEpochs);
    
    for epoch = 1:options.maxEpochs
        % Shuffle data
        idx = randperm(num_samples);
        X = X(:, idx);
        T = T(:, idx);
        
        epoch_loss = 0;
        
        for batch = 1:num_batches
            % Get batch
            start_idx = (batch-1)*options.miniBatchSize + 1;
            end_idx = min(batch*options.miniBatchSize, num_samples);
            
            X_batch = X(:, start_idx:end_idx);
            T_batch = T(:, start_idx:end_idx);
            
            % Forward and backward pass
            [loss, grads, states] = lstmForwardBackward(net, X_batch, T_batch, input_scale, options.lambda);
            
            % Gradient clipping
            fields = fieldnames(grads);
            for k = 1:numel(fields)
                field = fields{k};
                grad_norm = norm(grads.(field)(:));
                if grad_norm > options.gradClipThreshold
                    grads.(field) = grads.(field) * (options.gradClipThreshold/grad_norm);
                end
            end
            
            % Update weights with stability projection
            net = updateWeightsWithStability(net, grads, options.learningRate, input_scale);
            
            epoch_loss = epoch_loss + loss * (end_idx - start_idx + 1) / num_samples;
        end
        
        % Check and record stability
        isStable = checkStability(net, input_scale);
        stability_history(epoch) = isStable;
        
        % Store training loss
        train_loss_history(epoch) = epoch_loss;
        
        % Calculate test metrics
        test_pred_scaled = predictStableLSTM(net, X_test);
        
        % Unscale predictions
        test_pred = zeros(size(test_pred_scaled));
        for i = 1:size(T,1)
            test_pred(i,:) = test_pred_scaled(i,:) * output_std(i) + output_mean(i);
        end
        
        % Compute metrics for each output
        for i = 1:size(T,1)
            metrics_test = computeMetrics(true_test(:,i), test_pred(i,:)');
            fit_history(i, epoch) = metrics_test.FIT;
            r2_history(i, epoch) = metrics_test.R2;
            mae_history(i, epoch) = metrics_test.MAE;
            rmse_history(i, epoch) = metrics_test.RMSE;
        end
        
        % Store test loss
        test_loss_history(epoch) = mean(mean((test_pred_scaled - Y_test).^2));
        
        % Display progress
        if mod(epoch, 1) == 0 || epoch == 1
            fprintf('%s Model - Epoch %d/%d - Loss: %.4f | Test MSE: %.4f | ', ...
                    model_type, epoch, options.maxEpochs, epoch_loss, test_loss_history(epoch));
            fprintf('FIT: [%s] | ', sprintf('%.2f, ', fit_history(:, epoch)));
            fprintf('R²: [%s] | Stable: %d\n', ...
                    sprintf('%.4f, ', r2_history(:, epoch)), isStable);
        end
        
        % Early stopping if stable and loss plateaus
        if epoch > 10 && isStable && abs(train_loss_history(epoch)-train_loss_history(epoch-10)) < 1e-5
            fprintf('Early stopping at epoch %d\n', epoch);
            break;
        end
    end
    
    % Final evaluation
    train_pred_scaled = predictStableLSTM(net, X);
    test_pred_scaled = predictStableLSTM(net, X_test);
    
    % Unscale predictions
    train_pred = zeros(size(train_pred_scaled));
    test_pred = zeros(size(test_pred_scaled));
    for i = 1:size(T,1)
        train_pred(i,:) = train_pred_scaled(i,:) * output_std(i) + output_mean(i);
        test_pred(i,:) = test_pred_scaled(i,:) * output_std(i) + output_mean(i);
    end
    
    % Compute metrics
    metrics_train = cell(1, size(T,1));
    metrics_test = cell(1, size(T,1));
    for i = 1:size(T,1)
        metrics_train{i} = computeMetrics(true_train(:,i), train_pred(i,:)');
        metrics_test{i} = computeMetrics(true_test(:,i), test_pred(i,:)');
    end
    
    % Package results
    metrics = struct();
    metrics.train = metrics_train;
    metrics.test = metrics_test;
    metrics.train_loss_history = train_loss_history(1:epoch);
    metrics.test_loss_history = test_loss_history(1:epoch);
    metrics.stability_history = stability_history(1:epoch);
    metrics.fit_history = fit_history(:,1:epoch);
    metrics.r2_history = r2_history(:,1:epoch);
    metrics.mae_history = mae_history(:,1:epoch);
    metrics.rmse_history = rmse_history(:,1:epoch);
end

function plotTrainingResults(time_train, time_test, ...
                           y_train_un, y_test_un, ...
                           u_train_un, u_test_un, ...
                           net_forward, net_inverse, ...
                           X_forward, X_inverse, ...
                           X_forward_test, X_inverse_test, ...
                           y_mean, y_std, u_mean, u_std, ...
                           forward_metrics, inverse_metrics)
    % Plot comprehensive training results
    
    % Forward model predictions
    train_pred_forward_scaled = predictStableLSTM(net_forward, X_forward);
    test_pred_forward_scaled = predictStableLSTM(net_forward, X_forward_test);
    
    train_pred_forward = zeros(size(train_pred_forward_scaled));
    test_pred_forward = zeros(size(test_pred_forward_scaled));
    for i = 1:size(y_train_un,2)
        train_pred_forward(i,:) = train_pred_forward_scaled(i,:) * y_std(i) + y_mean(i);
        test_pred_forward(i,:) = test_pred_forward_scaled(i,:) * y_std(i) + y_mean(i);
    end
    
    % Inverse model predictions
    train_pred_inverse_scaled = predictStableLSTM(net_inverse, X_inverse);
    test_pred_inverse_scaled = predictStableLSTM(net_inverse, X_inverse_test);
    
    train_pred_inverse = zeros(size(train_pred_inverse_scaled));
    test_pred_inverse = zeros(size(test_pred_inverse_scaled));
    for i = 1:size(u_train_un,2)
        train_pred_inverse(i,:) = train_pred_inverse_scaled(i,:) * u_std(i) + u_mean(i);
        test_pred_inverse(i,:) = test_pred_inverse_scaled(i,:) * u_std(i) + u_mean(i);
    end
    
    % Create figures
    figure('Name', 'Forward Model Results', 'Position', [100, 100, 1200, 800]);
    
    % Training data predictions
    for i = 1:size(y_train_un,2)
        subplot(3,2,(i-1)*2+1);
        plot(time_train, y_train_un(:,i), 'r-', 'LineWidth', 1.5); hold on;
        plot(time_train, train_pred_forward(i,1:length(time_train)), 'b--', 'LineWidth', 1.5);
        xlabel('Time (s)'); 
        ylabel(['Output ' num2str(i)]); 
        title(['Training Data - Output ' num2str(i)]);
        legend('Actual', 'Predicted', 'Location', 'best'); 
        grid on;
    end
    
    % Test data predictions
    for i = 1:size(y_test_un,2)
        subplot(3,2,(i-1)*2+2);
        plot(time_test, y_test_un(:,i), 'r-', 'LineWidth', 1.5); hold on;
        plot(time_test, test_pred_forward(i,1:length(time_test)), 'b--', 'LineWidth', 1.5);
        xlabel('Time (s)'); 
        ylabel(['Output ' num2str(i)]); 
        title(['Test Data - Output ' num2str(i)]);
        legend('Actual', 'Predicted', 'Location', 'best'); 
        grid on;
    end
    
    % Training progress
    figure('Name', 'Forward Model Training Progress', 'Position', [100, 100, 1200, 600]);
    subplot(2,2,1);
    plot(forward_metrics.train_loss_history, 'b-', 'LineWidth', 1.5); hold on;
    plot(forward_metrics.test_loss_history, 'r-', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('Loss (MSE)'); title('Training Progress');
    legend('Train Loss', 'Test Loss', 'Location', 'best'); grid on;
    
    subplot(2,2,2);
    plot(forward_metrics.fit_history', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('FIT Index'); title('FIT Index Over Time'); 
    legend('Output 1', 'Output 2', 'Output 3', 'Location', 'best');
    grid on;
    
    subplot(2,2,3);
    plot(forward_metrics.r2_history', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('R²'); title('R² Over Time');
    legend('Output 1', 'Output 2', 'Output 3', 'Location', 'best');
    grid on;
    
    subplot(2,2,4);
    stairs(forward_metrics.stability_history, 'k-', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('Stable (1/0)'); 
    title('Stability Over Time'); grid on;
    ylim([-0.1 1.1]);
    
    % Inverse model results
    figure('Name', 'Inverse Model Results', 'Position', [100, 100, 1200, 800]);
    
    % Training data predictions
    for i = 1:size(u_train_un,2)
        subplot(3,2,(i-1)*2+1);
        plot(time_train, u_train_un(:,i), 'r-', 'LineWidth', 1.5); hold on;
        plot(time_train, train_pred_inverse(i,1:length(time_train)), 'b--', 'LineWidth', 1.5);
        xlabel('Time (s)'); 
        ylabel(['Input ' num2str(i)]); 
        title(['Training Data - Input ' num2str(i)]);
        legend('Actual', 'Predicted', 'Location', 'best'); 
        grid on;
    end
    
    % Test data predictions
    for i = 1:size(u_test_un,2)
        subplot(3,2,(i-1)*2+2);
        plot(time_test, u_test_un(:,i), 'r-', 'LineWidth', 1.5); hold on;
        plot(time_test, test_pred_inverse(i,1:length(time_test)), 'b--', 'LineWidth', 1.5);
        xlabel('Time (s)'); 
        ylabel(['Input ' num2str(i)]); 
        title(['Test Data - Input ' num2str(i)]);
        legend('Actual', 'Predicted', 'Location', 'best'); 
        grid on;
    end
    
    % Training progress
    figure('Name', 'Inverse Model Training Progress', 'Position', [100, 100, 1200, 600]);
    subplot(2,2,1);
    plot(inverse_metrics.train_loss_history, 'b-', 'LineWidth', 1.5); hold on;
    plot(inverse_metrics.test_loss_history, 'r-', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('Loss (MSE)'); title('Training Progress');
    legend('Train Loss', 'Test Loss', 'Location', 'best'); grid on;
    
    subplot(2,2,2);
    plot(inverse_metrics.fit_history', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('FIT Index'); title('FIT Index Over Time'); 
    legend('Input 1', 'Input 2', 'Input 3', 'Location', 'best');
    grid on;
    
    subplot(2,2,3);
    plot(inverse_metrics.r2_history', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('R²'); title('R² Over Time');
    legend('Input 1', 'Input 2', 'Input 3', 'Location', 'best');
    grid on;
    
    subplot(2,2,4);
    stairs(inverse_metrics.stability_history, 'k-', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('Stable (1/0)'); 
    title('Stability Over Time'); grid on;
    ylim([-0.1 1.1]);
end

% Include all other helper functions from the original code (initializeMIMOLSTM, 
% lstmForwardBackward, updateWeightsWithStability, checkStability, 
% predictStableLSTM, issConstraint, computeNumericalGradients, 
% computeMetrics, sigmoid, etc.)
%% Helper Functions
function net = initializeMIMOLSTM(input_size, hidden_units, output_size)
    % Initialize MIMO LSTM network with Xavier/Glorot initialization
    net = struct();
    scale = sqrt(2/(input_size + hidden_units));
    
    % Input weights
    net.Wf = randn(hidden_units, input_size) * scale;
    net.Wi = randn(hidden_units, input_size) * scale;
    net.Wc = randn(hidden_units, input_size) * scale;
    net.Wo = randn(hidden_units, input_size) * scale;
    
    % Recurrent weights
    net.Uf = randn(hidden_units, hidden_units) * scale;
    net.Ui = randn(hidden_units, hidden_units) * scale;
    net.Uc = randn(hidden_units, hidden_units) * scale;
    net.Uo = randn(hidden_units, hidden_units) * scale;
    
    % Biases
    net.bf = zeros(hidden_units, 1);
    net.bi = zeros(hidden_units, 1);
    net.bc = zeros(hidden_units, 1);
    net.bo = zeros(hidden_units, 1);
    
    % Output weights
    net.Wy = randn(output_size, hidden_units) * scale;
    net.by = zeros(output_size, 1);
end

function [loss, grads, states] = lstmForwardBackward(net, X, Y, input_scale, lambda)
    % Forward pass
    T = size(X, 2);
    n = size(net.Wf, 1);
    
    % Initialize states
    h = zeros(n, T);
    c = zeros(n, T);
    f = zeros(n, T);
    i = zeros(n, T);
    o = zeros(n, T);
    c_tilde = zeros(n, T);
    
    % Forward pass through time
    for t = 1:T
        if t == 1
            h_prev = zeros(n, 1);
            c_prev = zeros(n, 1);
        else
            h_prev = h(:, t-1);
            c_prev = c(:, t-1);
        end
        
        % LSTM gates
        f(:, t) = sigmoid(net.Wf * X(:, t) + net.Uf * h_prev + net.bf);
        i(:, t) = sigmoid(net.Wi * X(:, t) + net.Ui * h_prev + net.bi);
        o(:, t) = sigmoid(net.Wo * X(:, t) + net.Uo * h_prev + net.bo);
        c_tilde(:, t) = tanh(net.Wc * X(:, t) + net.Uc * h_prev + net.bc);
        
        % Cell state
        c(:, t) = f(:, t) .* c_prev + i(:, t) .* c_tilde(:, t);
        
        % Hidden state
        h(:, t) = o(:, t) .* tanh(c(:, t));
    end
    
    % Output
    y_pred = net.Wy * h + net.by;
    
    % Check for NaNs
    if any(isnan(y_pred(:)))
        error('NaN detected in predictions');
    end
    if any(isnan(h(:))) || any(isnan(c(:)))
        error('NaN detected in hidden states');
    end
    
    % MSE loss
    mse_loss = mean(sum((y_pred - Y).^2, 1));
    
    % δISS constraint loss
    [iss_loss, iss_grad] = issConstraint(net, input_scale);
    
    % Total loss
    loss = mse_loss + lambda * iss_loss;
    
    % Backward pass
    grads = struct();
    
    % Output layer gradients
    dy = 2 * (y_pred - Y) / size(X, 2);
    grads.Wy = dy * h';
    grads.by = sum(dy, 2);
    
    % Initialize gradients
    dh_next = zeros(n, 1);
    dc_next = zeros(n, 1);
    
    grads.Wf = zeros(size(net.Wf));
    grads.Wi = zeros(size(net.Wi));
    grads.Wc = zeros(size(net.Wc));
    grads.Wo = zeros(size(net.Wo));
    
    grads.Uf = zeros(size(net.Uf));
    grads.Ui = zeros(size(net.Ui));
    grads.Uc = zeros(size(net.Uc));
    grads.Uo = zeros(size(net.Uo));
    
    grads.bf = zeros(size(net.bf));
    grads.bi = zeros(size(net.bi));
    grads.bc = zeros(size(net.bc));
    grads.bo = zeros(size(net.bo));
    
    % Backward pass through time
    for t = T:-1:1
        % Hidden state gradient
        dh = net.Wy' * dy(:, t) + dh_next;
        
        % Output gate
        do = dh .* tanh(c(:, t));
        d_o = do .* o(:, t) .* (1 - o(:, t));
        
        % Cell state gradient
        dc = dh .* o(:, t) .* (1 - tanh(c(:, t)).^2) + dc_next;
        
        % Forget gate
        if t > 1
            df = dc .* c(:, t-1);
        else
            df = dc .* zeros(size(c(:, 1)));
        end
        d_f = df .* f(:, t) .* (1 - f(:, t));
        
        % Input gate
        di = dc .* c_tilde(:, t);
        d_i = di .* i(:, t) .* (1 - i(:, t));
        
        % Cell input
        dc_tilde = dc .* i(:, t);
        d_c_tilde = dc_tilde .* (1 - c_tilde(:, t).^2);
        
        % Input weights
        grads.Wf = grads.Wf + d_f * X(:, t)';
        grads.Wi = grads.Wi + d_i * X(:, t)';
        grads.Wo = grads.Wo + d_o * X(:, t)';
        grads.Wc = grads.Wc + d_c_tilde * X(:, t)';
        
        % Recurrent weights
        if t > 1
            grads.Uf = grads.Uf + d_f * h(:, t-1)';
            grads.Ui = grads.Ui + d_i * h(:, t-1)';
            grads.Uo = grads.Uo + d_o * h(:, t-1)';
            grads.Uc = grads.Uc + d_c_tilde * h(:, t-1)';
        end
        
        % Biases
        grads.bf = grads.bf + d_f;
        grads.bi = grads.bi + d_i;
        grads.bo = grads.bo + d_o;
        grads.bc = grads.bc + d_c_tilde;
        
        % Previous gradients
        dh_next = net.Uf' * d_f + net.Ui' * d_i + net.Uo' * d_o + net.Uc' * d_c_tilde;
        if t > 1
            dc_next = f(:, t) .* dc;
        end
    end
    
    % Add δISS constraint gradients
    if lambda > 0
        fields = fieldnames(iss_grad);
        for k = 1:numel(fields)
            field = fields{k};
            if ~isempty(iss_grad.(field))
                grads.(field) = grads.(field) + lambda * iss_grad.(field);
            end
        end
    end
    
    states.h = h;
    states.c = c;
end

function net = updateWeightsWithStability(net, grads, lr, input_scale)
    % Update weights with gradient descent
    fields = fieldnames(grads);
    for k = 1:numel(fields)
        field = fields{k};
        if ~isempty(grads.(field))
            net.(field) = net.(field) - lr * grads.(field);
        end
    end
    
    % Project weights to satisfy δISS constraints if needed
    if ~checkStability(net, input_scale)
        % Simple projection: scale weights to satisfy constraints
        scale_factor = 0.95; % Conservative scaling
        net.Wf = net.Wf * scale_factor;
        net.Wi = net.Wi * scale_factor;
        net.Wc = net.Wc * scale_factor;
        net.Wo = net.Wo * scale_factor;
        
        net.Uf = net.Uf * scale_factor;
        net.Ui = net.Ui * scale_factor;
        net.Uc = net.Uc * scale_factor;
        net.Uo = net.Uo * scale_factor;
    end
end

function isStable = checkStability(net, input_scale)
    % Check δISS condition with numerical safety
    try
        sigma_f = sigmoid(norm([net.Wf * input_scale, net.Uf, net.bf], 'inf'));
        sigma_i = sigmoid(norm([net.Wi * input_scale, net.Ui, net.bi], 'inf'));
        sigma_o = sigmoid(norm([net.Wo * input_scale, net.Uo, net.bo], 'inf'));
        sigma_c = tanh(norm([net.Wc * input_scale, net.Uc, net.bc], 'inf'));
        
        if (1 - sigma_f) < eps
            sigma_x = 1;
        else
            sigma_x = tanh(sigma_i * sigma_c / (1 - sigma_f));
        end
        
        term1 = 0.25 * norm(net.Uf, 'inf') * sigma_i * sigma_c;
        term2 = sigma_i * norm(net.Uc, 'inf');
        term3 = 0.25 * norm(net.Ui, 'inf') * sigma_c;
        
        if (1 - sigma_f) < eps
            alpha = term2 + term3;
        else
            alpha = term1/(1 - sigma_f) + term2 + term3;
        end
        
        score1 = -1 + sigma_f + alpha * sigma_o + 0.25 * sigma_x * norm(net.Uo, 'inf');
        score2 = 0.25 * sigma_f * sigma_x * norm(net.Uo, 'inf');
        
        isStable = (score1 < score2) && (score2 < 1);
    catch
        isStable = false;
    end
end

function y_pred = predictStableLSTM(net, X)
    % Make predictions with the stable LSTM
    T = size(X, 2);
    n = size(net.Wf, 1);
    
    h = zeros(n, 1);
    c = zeros(n, 1);
    y_pred = zeros(size(net.Wy,1), T);
    
    for t = 1:T
        % LSTM gates
        f = sigmoid(net.Wf * X(:, t) + net.Uf * h + net.bf);
        i = sigmoid(net.Wi * X(:, t) + net.Ui * h + net.bi);
        o = sigmoid(net.Wo * X(:, t) + net.Uo * h + net.bo);
        c_tilde = tanh(net.Wc * X(:, t) + net.Uc * h + net.bc);
        
        % Cell state
        c = f .* c + i .* c_tilde;
        
        % Hidden state
        h = o .* tanh(c);
        
        % Output
        y_pred(:,t) = net.Wy * h + net.by;
    end
end

function [loss, grad] = issConstraint(net, input_scale)
    % Simplified δISS constraint calculation with numerical safety
    try
        % Calculate input term norms separately
        Wf_term = norm(net.Wf * input_scale, 'inf');
        Uf_term = norm(net.Uf, 'inf');
        bf_term = norm(net.bf, 'inf');
        sigma_f = sigmoid(Wf_term + Uf_term + bf_term);
        
        Wi_term = norm(net.Wi * input_scale, 'inf');
        Ui_term = norm(net.Ui, 'inf');
        bi_term = norm(net.bi, 'inf');
        sigma_i = sigmoid(Wi_term + Ui_term + bi_term);
        
        Wo_term = norm(net.Wo * input_scale, 'inf');
        Uo_term = norm(net.Uo, 'inf');
        bo_term = norm(net.bo, 'inf');
        sigma_o = sigmoid(Wo_term + Uo_term + bo_term);
        
        Wc_term = norm(net.Wc * input_scale, 'inf');
        Uc_term = norm(net.Uc, 'inf');
        bc_term = norm(net.bc, 'inf');
        sigma_c = tanh(Wc_term + Uc_term + bc_term);
        
        % Calculate intermediate terms with bounds checking
        if (1 - sigma_f) < eps
            sigma_x = 1;
        else
            sigma_x = tanh(sigma_i * sigma_c / (1 - sigma_f));
        end
        
        % Calculate alpha with bounds checking
        term1 = 0.25 * norm(net.Uf, 'inf') * sigma_i * sigma_c;
        term2 = sigma_i * norm(net.Uc, 'inf');
        term3 = 0.25 * norm(net.Ui, 'inf') * sigma_c;
        
        if (1 - sigma_f) < eps
            alpha = term2 + term3;
        else
            alpha = term1/(1 - sigma_f) + term2 + term3;
        end
        
        % Calculate scores with bounds checking
        score1 = -1 + sigma_f + alpha * sigma_o + 0.25 * sigma_x * norm(net.Uo, 'inf');
        score2 = 0.25 * sigma_f * sigma_x * norm(net.Uo, 'inf');
        
        % Penalize violations
        loss = max(score1 - score2, 0) + max(score2 - 1, 0);
        
        % Initialize empty gradients
        grad = struct();
        if loss > 0
            % Use numerical gradients if constraint is violated
            grad = computeNumericalGradients(net, input_scale);
        end
    catch
        loss = 1e6; % Large penalty if calculation fails
        grad = struct();
    end
end

function grad = computeNumericalGradients(net, input_scale)
    % Memory-efficient numerical gradient calculation
    grad = struct();
    epsilon = 1e-6;
    params = {'Wf', 'Wi', 'Wc', 'Wo', 'Uf', 'Ui', 'Uc', 'Uo', 'bf', 'bi', 'bc', 'bo'};
    
    for k = 1:length(params)
        param = params{k};
        original_value = net.(param);
        grad.(param) = zeros(size(original_value));
        
        % Process in smaller chunks if matrix is large
        chunk_size = min(100, numel(original_value));
        num_chunks = ceil(numel(original_value)/chunk_size);
        
        for chunk = 1:num_chunks
            idx_start = (chunk-1)*chunk_size + 1;
            idx_end = min(chunk*chunk_size, numel(original_value));
            idx = idx_start:idx_end;
            
            % Compute gradients for this chunk
            for i = idx
                % Save original value
                temp = original_value(i);
                
                % Positive perturbation
                net.(param)(i) = temp + epsilon;
                loss_plus = issConstraintSimple(net, input_scale);
                
                % Negative perturbation
                net.(param)(i) = temp - epsilon;
                loss_minus = issConstraintSimple(net, input_scale);
                
                % Central difference
                grad.(param)(i) = (loss_plus - loss_minus) / (2 * epsilon);
                
                % Reset parameter
                net.(param)(i) = temp;
            end
        end
    end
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

function y = sigmoid(x)
    y = 1 ./ (1 + exp(-x));
end

function loss = issConstraintSimple(net, input_scale)
    % Simplified version for numerical gradient calculation
    try
        sigma_f = sigmoid(norm([net.Wf * input_scale, net.Uf, net.bf], 'inf'));
        sigma_i = sigmoid(norm([net.Wi * input_scale, net.Ui, net.bi], 'inf'));
        sigma_o = sigmoid(norm([net.Wo * input_scale, net.Uo, net.bo], 'inf'));
        sigma_c = tanh(norm([net.Wc * input_scale, net.Uc, net.bc], 'inf'));
        
        if (1 - sigma_f) < eps
            sigma_x = 1;
        else
            sigma_x = tanh(sigma_i * sigma_c / (1 - sigma_f));
        end
        
        term1 = 0.25 * norm(net.Uf, 'inf') * sigma_i * sigma_c;
        term2 = sigma_i * norm(net.Uc, 'inf');
        term3 = 0.25 * norm(net.Ui, 'inf') * sigma_c;
        
        if (1 - sigma_f) < eps
            alpha = term2 + term3;
        else
            alpha = term1/(1 - sigma_f) + term2 + term3;
        end
        
        score1 = -1 + sigma_f + alpha * sigma_o + 0.25 * sigma_x * norm(net.Uo, 'inf');
        score2 = 0.25 * sigma_f * sigma_x * norm(net.Uo, 'inf');
        
        loss = max(score1 - score2, 0) + max(score2 - 1, 0);
    catch
        loss = 1e6;
    end
end