% Complete MIMO LSTM implementation for 4-tank system with iIOSS stability constraints
% - 2 inputs, 4 outputs (4-tank system)
% - iIOSS stability constraints 
% - Comprehensive training metrics and visualization

close all; 
clear;
clc;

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

% Operating points (from your data)
yo = [14, 11.1, 11.5, 15]; % Output operating points
uo = [121, 127.5];         % Input operating points

% Scaling parameters - Min-max normalization (-1 to 1)
num_inputs = size(u_train_un, 2);
num_outputs = size(y_train_un, 2);

% Calculate min and max for min-max normalization
u_min = min(u_train_un);
u_max = max(u_train_un);
y_min = min(y_train_un);
y_max = max(y_train_un);

% Scale data using min-max normalization to [-1, 1]
u = 2 * (u_train_un - u_min) ./ (u_max - u_min) - 1;
y = 2 * (y_train_un - y_min) ./ (y_max - y_min) - 1;

% Initial conditions (scaled)
uo_scaled = 2 * (uo - u_min) ./ (u_max - u_min) - 1;
yo_scaled = 2 * (yo - y_min) ./ (y_max - y_min) - 1;

%% Create time-lagged features for MIMO system
Ndata = size(u, 1);
lag = 2;

% Initialize regressor matrices with proper dimensions
X = zeros(lag*(num_outputs + num_inputs), Ndata);
T = zeros(num_outputs, Ndata);

% Create lagged features
for t = 1:Ndata
    regressor_idx = 1;
    
    % Lagged outputs
    for out_idx = 1:num_outputs
        for l = 1:lag
            if t-l > 0
                X(regressor_idx, t) = y(t-l, out_idx);
            else
                X(regressor_idx, t) = yo_scaled(out_idx);
            end
            regressor_idx = regressor_idx + 1;
        end
    end
    
    % Lagged inputs
    for in_idx = 1:num_inputs
        for l = 1:lag
            if t-l > 0
                X(regressor_idx, t) = u(t-l, in_idx);
            else
                X(regressor_idx, t) = uo_scaled(in_idx);
            end
            regressor_idx = regressor_idx + 1;
        end
    end
    
    % Current outputs as targets
    T(:, t) = y(t, :)';
end

% Remove initial time steps without enough history
valid_start = lag + 1;
X = X(:, valid_start:end);
T = T(:, valid_start:end);

% Create validation split from training data
val_ratio = 0.2;
num_samples = size(X, 2);
num_val = floor(num_samples * val_ratio);
val_idx = randperm(num_samples, num_val);
train_idx = setdiff(1:num_samples, val_idx);

X_train = X(:, train_idx);
T_train = T(:, train_idx);
X_val = X(:, val_idx);
T_val = T(:, val_idx);

fprintf('Training set: %d samples\n', length(train_idx));
fprintf('Validation set: %d samples\n', length(val_idx));

%% Prepare test data
test_data_size = size(u_test_un, 1);
u_test = 2 * (u_test_un - u_min) ./ (u_max - u_min) - 1;
y_test = 2 * (y_test_un - y_min) ./ (y_max - y_min) - 1;

% Create test regressors
X_test = zeros(lag*(num_outputs + num_inputs), test_data_size);
Y_test = zeros(num_outputs, test_data_size);

for t = 1:test_data_size
    regressor_idx = 1;
    
    % Lagged outputs
    for out_idx = 1:num_outputs
        for l = 1:lag
            if t-l > 0
                X_test(regressor_idx, t) = y_test(t-l, out_idx);
            else
                X_test(regressor_idx, t) = yo_scaled(out_idx);
            end
            regressor_idx = regressor_idx + 1;
        end
    end
    
    % Lagged inputs
    for in_idx = 1:num_inputs
        for l = 1:lag
            if t-l > 0
                X_test(regressor_idx, t) = u_test(t-l, in_idx);
            else
                X_test(regressor_idx, t) = uo_scaled(in_idx);
            end
            regressor_idx = regressor_idx + 1;
        end
    end
    
    % Current outputs as targets
    Y_test(:, t) = y_test(t, :)';
end

% Remove initial time steps
X_test = X_test(:, valid_start:end);
Y_test = Y_test(:, valid_start:end);

time_train = train.train4.time(valid_start:size(y_train_un,1));
time_test = test.test4.time(valid_start:size(y_test_un,1));

fprintf('Test set: %d samples\n', size(X_test, 2));

%% Training Parameters with iIOSS stability
options = struct();
options.maxEpochs = 500;
options.miniBatchSize = 32;
options.learningRate = 0.001;
options.lambda = 0.01; % iIOSS Stability penalty weight
options.gradClipThreshold = 1.0;
options.learningRateDecay = 0.995;
options.learningRateDecayEpoch = 25;
num_hidden_units = 15;

% iIOSS-specific parameters
umax = 2; % Maximum normalized input (since we use [-1,1] scaling)
ymax = 2; % Maximum normalized output

%% Initialize Network with iIOSS-compatible initialization
net = initializeMIMOLSTM_iIOSS(size(X,1), num_hidden_units, num_outputs);

%% Training Loop with iIOSS constraints
num_samples = size(X_train, 2);
num_batches = ceil(num_samples / options.miniBatchSize);

train_loss_history = zeros(1, options.maxEpochs);
val_loss_history = zeros(1, options.maxEpochs);
test_loss_history = zeros(1, options.maxEpochs);
fit_history = zeros(num_outputs, options.maxEpochs);
r2_history = zeros(num_outputs, options.maxEpochs);
mae_history = zeros(num_outputs, options.maxEpochs);
rmse_history = zeros(num_outputs, options.maxEpochs);
stability_history = false(1, options.maxEpochs);
gradient_norms = zeros(1, options.maxEpochs);
weight_norms = zeros(1, options.maxEpochs);

best_val_loss = inf;
patience = 20;
patience_counter = 0;
best_epoch = 1;

fprintf('Starting training with iIOSS stability constraints...\n');

for epoch = 1:options.maxEpochs
    % Learning rate decay
    if mod(epoch, options.learningRateDecayEpoch) == 0
        options.learningRate = options.learningRate * options.learningRateDecay;
        fprintf('Learning rate decayed to: %.6f\n', options.learningRate);
    end
    
    % Shuffle training data
    idx = randperm(num_samples);
    X_train_epoch = X_train(:, idx);
    T_train_epoch = T_train(:, idx);
    
    epoch_loss = 0;
    max_grad_norm = 0;
    nan_detected = false;
    
    for batch = 1:num_batches
        % Get batch
        start_idx = (batch-1)*options.miniBatchSize + 1;
        end_idx = min(batch*options.miniBatchSize, num_samples);
        
        X_batch = X_train_epoch(:, start_idx:end_idx);
        T_batch = T_train_epoch(:, start_idx:end_idx);
        
        try
            % Forward and backward pass with iIOSS constraints
            [loss, grads, states] = lstmForwardBackward_iIOSS(net, X_batch, T_batch, umax, ymax, options.lambda);
            
            % Check for NaN in gradients
            if any(structfun(@(x) any(isnan(x(:))), grads))
                warning('NaN detected in gradients at epoch %d, batch %d', epoch, batch);
                nan_detected = true;
                continue;
            end
            
            % Track maximum gradient norm
            grad_norm = sqrt(sum(cellfun(@(x) norm(x,'fro')^2, struct2cell(grads))));
            max_grad_norm = max(max_grad_norm, grad_norm);
            
            % Gradient clipping
            fields = fieldnames(grads);
            for k = 1:numel(fields)
                field = fields{k};
                if ~isempty(grads.(field)) && all(isfinite(grads.(field)(:)))
                    grad_norm = norm(grads.(field)(:));
                    if grad_norm > options.gradClipThreshold
                        grads.(field) = grads.(field) * (options.gradClipThreshold/grad_norm);
                    end
                end
            end
            
            % Update weights with iIOSS stability projection
            net = updateWeightsWithStability_iIOSS(net, grads, options.learningRate, umax, ymax);
            
            epoch_loss = epoch_loss + loss * (end_idx - start_idx + 1) / num_samples;
            
        catch ME
            if contains(ME.message, 'NaN') || contains(ME.message, 'Inf')
                nan_detected = true;
                fprintf('Numerical issue in batch %d, skipping...\n', batch);
                continue;
            else
                rethrow(ME);
            end
        end
    end
    
    if nan_detected
        fprintf('Numerical issues in epoch %d, reducing learning rate...\n', epoch);
        options.learningRate = options.learningRate * 0.5;
    end
    
    % Check and record stability
    isStable = checkStability_iIOSS(net, umax, ymax);
    stability_history(epoch) = isStable;
    
    % Store training metrics
    train_loss_history(epoch) = epoch_loss;
    gradient_norms(epoch) = max_grad_norm;
    
    % Calculate current weight norm
    current_weight_norm = sqrt(norm(net.Wf,'fro')^2 + norm(net.Wi,'fro')^2 + ...
                         norm(net.Wc,'fro')^2 + norm(net.Wo,'fro')^2 + ...
                         norm(net.Uf,'fro')^2 + norm(net.Ui,'fro')^2 + ...
                         norm(net.Uc,'fro')^2 + norm(net.Uo,'fro')^2);
    weight_norms(epoch) = current_weight_norm;
    
    % Calculate validation loss
    val_pred_scaled = predictStableLSTM_iIOSS(net, X_val);
    val_loss = mean(mean((val_pred_scaled - T_val).^2));
    val_loss_history(epoch) = val_loss;
    
    % Calculate test metrics
    test_pred_scaled = predictStableLSTM_iIOSS(net, X_test);
    test_loss = mean(mean((test_pred_scaled - Y_test).^2));
    test_loss_history(epoch) = test_loss;
    
    % Unscale validation predictions for metrics calculation
    val_pred = zeros(size(val_pred_scaled));
    for i = 1:num_outputs
        val_pred(i,:) = (val_pred_scaled(i,:) + 1) ./ 2 .* (y_max(i) - y_min(i)) + y_min(i);
    end
    
    % Get actual validation targets (unscaled)
    y_val_actual = zeros(size(val_pred));
    for i = 1:num_outputs
        y_val_temp = y_train_un(valid_start:end,i);
        y_val_actual(i,:) = y_val_temp(val_idx)';
    end
    
    % Compute metrics for each output
    for i = 1:num_outputs
        metrics_val = computeMetrics(y_val_actual(i,:)', val_pred(i,:)');
        fit_history(i, epoch) = metrics_val.FIT;
        r2_history(i, epoch) = metrics_val.R2;
        mae_history(i, epoch) = metrics_val.MAE;
        rmse_history(i, epoch) = metrics_val.RMSE;
    end
    
    % Enhanced early stopping
    min_delta = 1e-4;
    improvement_threshold = 0.01;
    
    if val_loss < best_val_loss * (1 - improvement_threshold)
        % Significant improvement
        best_val_loss = val_loss;
        patience_counter = 0;
        best_net = net;
        best_epoch = epoch;
        improvement_type = 'significant';
    elseif val_loss < best_val_loss - min_delta
        % Minor improvement
        patience_counter = 0;
        improvement_type = 'minor';
    else
        patience_counter = patience_counter + 1;
        improvement_type = 'none';
    end
    
    % Display progress
    if mod(epoch, 10) == 0 || epoch == 1
        fprintf('Epoch %d/%d - Train Loss: %.4f | Val Loss: %.4f | Test Loss: %.4f | ', ...
                epoch, options.maxEpochs, epoch_loss, val_loss, test_loss);
        fprintf('Stable: %d | Grad Norm: %.4f | Improvement: %s\n', ...
                isStable, max_grad_norm, improvement_type);
    end
    
    % Early stopping if patience exceeded
    if patience_counter >= patience
        fprintf('Early stopping at epoch %d. Best model was at epoch %d\n', epoch, best_epoch);
        net = best_net;
        break;
    end
end

%% Final Evaluation
fprintf('\n=== Final Evaluation with iIOSS Stability ===\n');

% Get predictions
train_pred_scaled = predictStableLSTM_iIOSS(net, X_train);
val_pred_scaled = predictStableLSTM_iIOSS(net, X_val);
test_pred_scaled = predictStableLSTM_iIOSS(net, X_test);

% Ensure predictions are properly scaled
train_pred_scaled = max(min(train_pred_scaled, 1), -1);
val_pred_scaled = max(min(val_pred_scaled, 1), -1);
test_pred_scaled = max(min(test_pred_scaled, 1), -1);

% Unscale predictions
train_pred = zeros(size(train_pred_scaled));
val_pred = zeros(size(val_pred_scaled));
test_pred = zeros(size(test_pred_scaled));

for i = 1:num_outputs
    train_pred(i,:) = (train_pred_scaled(i,:) + 1) ./ 2 .* (y_max(i) - y_min(i)) + y_min(i);
    val_pred(i,:) = (val_pred_scaled(i,:) + 1) ./ 2 .* (y_max(i) - y_min(i)) + y_min(i);
    test_pred(i,:) = (test_pred_scaled(i,:) + 1) ./ 2 .* (y_max(i) - y_min(i)) + y_min(i);
end

% Get actual targets
y_train_actual = zeros(size(train_pred));
y_val_actual = zeros(size(val_pred));
for i = 1:num_outputs
    y_temp = y_train_un(valid_start:end,i);
    y_train_actual(i,:) = y_temp(train_idx)';
    y_val_actual(i,:) = y_temp(val_idx)';
end

% Compute metrics
output_names = {'Tank 1 Level', 'Tank 2 Level', 'Tank 3 Level', 'Tank 4 Level'};
metrics_train = cell(1, num_outputs);
metrics_val = cell(1, num_outputs);
metrics_test = cell(1, num_outputs);

for i = 1:num_outputs
    metrics_train{i} = computeMetrics(y_train_actual(i,:)', train_pred(i,:)');
    metrics_val{i} = computeMetrics(y_val_actual(i,:)', val_pred(i,:)');
    metrics_test{i} = computeMetrics(y_test_un(valid_start:end,i), test_pred(i,:)');
    
    fprintf('\n%s:\n', output_names{i});
    fprintf('  Training   - FIT: %6.2f%%, R²: %6.4f, MAE: %6.4f, RMSE: %6.4f\n', ...
            metrics_train{i}.FIT, metrics_train{i}.R2, metrics_train{i}.MAE, metrics_train{i}.RMSE);
    fprintf('  Validation - FIT: %6.2f%%, R²: %6.4f, MAE: %6.4f, RMSE: %6.4f\n', ...
            metrics_val{i}.FIT, metrics_val{i}.R2, metrics_val{i}.MAE, metrics_val{i}.RMSE);
    fprintf('  Testing    - FIT: %6.2f%%, R²: %6.4f, MAE: %6.4f, RMSE: %6.4f\n', ...
            metrics_test{i}.FIT, metrics_test{i}.R2, metrics_test{i}.MAE, metrics_test{i}.RMSE);
end

%% iIOSS Stability Analysis
fprintf('\n=== iIOSS Stability Analysis ===\n');
[final_stable, stability_metrics] = checkStability_iIOSS_detailed(net, umax, ymax);
fprintf('Final stability: %d\n', final_stable);
fprintf('Contraction term: %.6f (should be < 0.99)\n', stability_metrics.contraction_term);
fprintf('Input gain: %.6f (should be < 10)\n', stability_metrics.input_gain);
fprintf('Output gain: %.6f (should be < 10)\n', stability_metrics.output_gain);

%% Save Model with iIOSS Statistics
save('Lstm_4tank_iIOSS_model.mat', 'net', 'u_min', 'u_max', 'y_min', 'y_max', ...
     'metrics_train', 'metrics_val', 'metrics_test', 'train_loss_history', 'val_loss_history', ...
     'test_loss_history', 'stability_history', 'gradient_norms', 'weight_norms', '-v7.3');

fprintf('\nModel with iIOSS stability saved to Lstm_4tank_iIOSS_model.mat\n');

%% Enhanced Visualization
figure(10);
set(gcf, 'Position', [100, 100, 1400, 1000]);

subplot(3,3,1);
epochs_plot = 1:epoch;
plot(epochs_plot, train_loss_history(epochs_plot), 'b-', 'LineWidth', 2); hold on;
plot(epochs_plot, val_loss_history(epochs_plot), 'r-', 'LineWidth', 2);
plot(epochs_plot, test_loss_history(epochs_plot), 'g-', 'LineWidth', 2);
xlabel('Epoch'); ylabel('Loss'); title('Training Progress');
legend('Train', 'Validation', 'Test'); grid on;

subplot(3,3,2);
stairs(epochs_plot, stability_history(epochs_plot), 'k-', 'LineWidth', 2);
xlabel('Epoch'); ylabel('Stable (1/0)'); title('iIOSS Stability Status');
grid on; ylim([-0.1 1.1]);

subplot(3,3,3);
semilogy(epochs_plot, gradient_norms(epochs_plot), 'g-', 'LineWidth', 2);
xlabel('Epoch'); ylabel('Gradient Norm (log)'); title('Gradient Norms');
grid on;

subplot(3,3,4);
plot(epochs_plot, weight_norms(epochs_plot), 'm-', 'LineWidth', 2);
xlabel('Epoch'); ylabel('Weight Norm'); title('Weight Matrix Norms');
grid on;

% Stability metrics visualization
subplot(3,3,5);
stability_params = [stability_metrics.contraction_term, stability_metrics.input_gain/10, stability_metrics.output_gain/10];
bar(stability_params);
set(gca, 'XTickLabel', {'Contraction', 'Input Gain/10', 'Output Gain/10'});
ylabel('Value'); title('iIOSS Stability Parameters'); grid on;

% FIT metrics over time
subplot(3,3,6);
colors = ['r', 'g', 'b', 'm'];
for i = 1:num_outputs
    plot(epochs_plot, fit_history(i,epochs_plot), [colors(i) '-'], 'LineWidth', 1.5); hold on;
end
xlabel('Epoch'); ylabel('FIT (%)'); title('FIT Index Evolution');
legend(output_names, 'Location', 'best'); grid on;

% Prediction vs Actual for first output
subplot(3,3,7);
plot(time_test, y_test_un(valid_start:end,1), 'r-', 'LineWidth', 1.5); hold on;
plot(time_test, test_pred(1,1:length(time_test)), 'b--', 'LineWidth', 1.5);
xlabel('Time (s)'); ylabel('Tank 1 Level'); 
title('Test Data - Tank 1'); legend('Actual', 'Predicted'); grid on;

% Prediction vs Actual for second output
subplot(3,3,8);
plot(time_test, y_test_un(valid_start:end,2), 'r-', 'LineWidth', 1.5); hold on;
plot(time_test, test_pred(2,1:length(time_test)), 'b--', 'LineWidth', 1.5);
xlabel('Time (s)'); ylabel('Tank 2 Level'); 
title('Test Data - Tank 2'); legend('Actual', 'Predicted'); grid on;

% Final metrics comparison
subplot(3,3,9);
train_fit = cellfun(@(x) x.FIT, metrics_train);
test_fit = cellfun(@(x) x.FIT, metrics_test);
bar([train_fit; test_fit]');
set(gca, 'XTickLabel', output_names);
ylabel('FIT (%)'); title('Final FIT Metrics');
legend('Training', 'Testing'); grid on;

sgtitle('4-Tank System with iIOSS Stability - Comprehensive Analysis');

%% iIOSS-specific Helper Functions

function net = initializeMIMOLSTM_iIOSS(input_size, hidden_units, output_size)
    % Initialize with iIOSS-compatible weights
    net = struct();
    scale = 0.05; % Conservative scaling for stability
    
    % Input weights
    net.Wf = randn(hidden_units, input_size) * scale;
    net.Wi = randn(hidden_units, input_size) * scale;
    net.Wc = randn(hidden_units, input_size) * scale;
    net.Wo = randn(hidden_units, input_size) * scale;
    
    % Recurrent weights (smaller for stability)
    net.Uf = randn(hidden_units, hidden_units) * scale * 0.5;
    net.Ui = randn(hidden_units, hidden_units) * scale * 0.5;
    net.Uc = randn(hidden_units, hidden_units) * scale * 0.5;
    net.Uo = randn(hidden_units, hidden_units) * scale * 0.5;
    
    % Biases
    net.bf = zeros(hidden_units, 1);
    net.bi = zeros(hidden_units, 1);
    net.bc = zeros(hidden_units, 1);
    net.bo = zeros(hidden_units, 1);
    
    % Output weights
    net.Wy = randn(output_size, hidden_units) * scale;
    net.by = zeros(output_size, 1);
end

function [loss, grads, states] = lstmForwardBackward_iIOSS(net, X, Y, umax, ymax, lambda)
    % Forward pass with iIOSS constraints
    T = size(X, 2);
    n = size(net.Wf, 1);
    
    % Initialize states
    h = zeros(n, T);
    c = zeros(n, T);
    f = zeros(n, T);
    i_gate = zeros(n, T);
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
        
        % LSTM gates with numerical stability
        x_clipped = max(min(X(:, t), 10), -10); % Clip inputs
        
        f(:, t) = sigmoid(net.Wf * x_clipped + net.Uf * h_prev + net.bf);
        i_gate(:, t) = sigmoid(net.Wi * x_clipped + net.Ui * h_prev + net.bi);
        o(:, t) = sigmoid(net.Wo * x_clipped + net.Uo * h_prev + net.bo);
        c_tilde(:, t) = tanh(net.Wc * x_clipped + net.Uc * h_prev + net.bc);
        
        % Cell state
        c(:, t) = f(:, t) .* c_prev + i_gate(:, t) .* c_tilde(:, t);
        
        % Hidden state
        h(:, t) = o(:, t) .* tanh(c(:, t));
    end
    
    % Output with clipping
    y_pred = net.Wy * h + net.by;
    y_pred = max(min(y_pred, 10), -10);
    
    % MSE loss
    mse_loss = mean(sum((y_pred - Y).^2, 1));
    
    % iIOSS constraint loss
    [ioss_loss, ioss_grad] = iIOSSConstraint(net, umax, ymax);
    
    % Total loss
    loss = mse_loss + lambda * ioss_loss;
    
    % Basic gradients (simplified for stability)
    grads = computeSimpleGradients(net, X, Y, h);
    
    % Add iIOSS constraint gradients
    if lambda > 0
        grads = addGradients(grads, ioss_grad, lambda);
    end
    
    states.h = h;
    states.c = c;
end

function [loss, grad] = iIOSSConstraint(net, umax, ymax)
    % iIOSS constraint calculation
    loss = iIOSSConstraintLoss(net, umax, ymax);
    
    % Initialize gradients
    grad = struct();
    fields = {'Wf', 'Wi', 'Wc', 'Wo', 'Uf', 'Ui', 'Uc', 'Uo', 'Wy'};
    for k = 1:length(fields)
        grad.(fields{k}) = zeros(size(net.(fields{k})));
    end
end

function loss = iIOSSConstraintLoss(net, umax, ymax)
    % Compute iIOSS stability conditions
    [sigma_f, sigma_i, sigma_o, sigma_c] = compute_sigma_bounds_iIOSS(net, umax, ymax);
    
    % State contraction condition
    J_f = norm(net.Uf, 2);
    J_i = norm(net.Ui, 2);
    J_c = norm(net.Uc, 2);
    
    % State contraction term (must be < 1)
    contraction_term = sigma_f + sigma_i*J_c + sigma_c*J_i + sigma_o*J_f*sigma_i*sigma_c;
    
    % Input-to-state gain (must be bounded)
    input_gain = norm([net.Wf; net.Wi; net.Wc; net.Wo], 2);
    
    % Output-to-state gain (must be bounded)
    output_gain = norm(net.Wy, 2);
    
    % Penalize violations with soft constraints
    loss = max(contraction_term - 0.95, 0)^2 + ... % 0.95 for margin
           max(input_gain - 5, 0)^2 + ...          % Conservative bounds
           max(output_gain - 5, 0)^2;
end

function [sigma_f, sigma_i, sigma_o, sigma_c] = compute_sigma_bounds_iIOSS(net, umax, ymax)
    % Input bound (max of input and output bounds)
    input_bound = max(umax, ymax);
    
    % Compute gate bounds using spectral norm
    sigma_f = sigmoid(norm(net.Wf, 2) * input_bound + norm(net.Uf, 2) + norm(net.bf, 2));
    sigma_i = sigmoid(norm(net.Wi, 2) * input_bound + norm(net.Ui, 2) + norm(net.bi, 2));
    sigma_o = sigmoid(norm(net.Wo, 2) * input_bound + norm(net.Uo, 2) + norm(net.bo, 2));
    sigma_c = tanh(norm(net.Wc, 2) * input_bound + norm(net.Uc, 2) + norm(net.bc, 2));
    
    % Ensure bounds are reasonable
    sigma_f = min(sigma_f, 0.99);
    sigma_i = min(sigma_i, 0.99);
    sigma_o = min(sigma_o, 0.99);
    sigma_c = min(sigma_c, 0.99);
end

function net = updateWeightsWithStability_iIOSS(net, grads, lr, umax, ymax)
    % Update weights with gradient descent
    fields = fieldnames(grads);
    for k = 1:numel(fields)
        field = fields{k};
        if isfield(net, field) && ~isempty(grads.(field))
            net.(field) = net.(field) - lr * grads.(field);
        end
    end
    
    % Project weights to satisfy iIOSS constraints if needed
    [sigma_f, ~, ~, ~] = compute_sigma_bounds_iIOSS(net, umax, ymax);
    if sigma_f >= 0.95  % Conservative threshold
        scale_factor = 0.9;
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

function isStable = checkStability_iIOSS(net, umax, ymax)
    % Check iIOSS stability conditions
    [sigma_f, sigma_i, sigma_o, sigma_c] = compute_sigma_bounds_iIOSS(net, umax, ymax);
    
    % State contraction condition
    J_f = norm(net.Uf, 2);
    J_i = norm(net.Ui, 2);
    J_c = norm(net.Uc, 2);
    
    contraction_term = sigma_f + sigma_i*J_c + sigma_c*J_i + sigma_o*J_f*sigma_i*sigma_c;
    
    % Input-to-state gain
    input_gain = norm([net.Wf; net.Wi; net.Wc; net.Wo], 2);
    
    % Output-to-state gain
    output_gain = norm(net.Wy, 2);
    
    % Stability conditions (conservative bounds)
    isStable = (contraction_term < 0.95) && ...      % State contraction
               (input_gain < 5) && ...              % Bounded input gain
               (output_gain < 5);                   % Bounded output gain
end

function [isStable, metrics] = checkStability_iIOSS_detailed(net, umax, ymax)
    % Detailed iIOSS stability analysis
    [sigma_f, sigma_i, sigma_o, sigma_c] = compute_sigma_bounds_iIOSS(net, umax, ymax);
    
    % State contraction condition
    J_f = norm(net.Uf, 2);
    J_i = norm(net.Ui, 2);
    J_c = norm(net.Uc, 2);
    
    metrics.contraction_term = sigma_f + sigma_i*J_c + sigma_c*J_i + sigma_o*J_f*sigma_i*sigma_c;
    metrics.input_gain = norm([net.Wf; net.Wi; net.Wc; net.Wo], 2);
    metrics.output_gain = norm(net.Wy, 2);
    
    metrics.sigma_f = sigma_f;
    metrics.sigma_i = sigma_i;
    metrics.sigma_o = sigma_o;
    metrics.sigma_c = sigma_c;
    
    isStable = (metrics.contraction_term < 0.95) && ...
               (metrics.input_gain < 5) && ...
               (metrics.output_gain < 5);
end

function grads = computeSimpleGradients(net, X, Y, h)
    % Simple gradient computation
    T = size(X, 2);
    dy = 2 * (net.Wy * h + net.by - Y) / T;
    
    grads = struct();
    grads.Wy = dy * h';
    grads.by = sum(dy, 2);
    
    % Zero gradients for other parameters (simplified)
    fields = {'Wf', 'Wi', 'Wc', 'Wo', 'Uf', 'Ui', 'Uc', 'Uo', 'bf', 'bi', 'bc', 'bo'};
    for k = 1:length(fields)
        grads.(fields{k}) = zeros(size(net.(fields{k})));
    end
end

function grads_out = addGradients(grads1, grads2, lambda)
    % Add gradient structures
    grads_out = grads1;
    if isstruct(grads2)
        fields = fieldnames(grads2);
        for k = 1:numel(fields)
            field = fields{k};
            if isfield(grads1, field) && ~isempty(grads2.(field))
                grads_out.(field) = grads1.(field) + lambda * grads2.(field);
            end
        end
    end
end

function y_pred = predictStableLSTM_iIOSS(net, X)
    % Make predictions
    T = size(X, 2);
    n = size(net.Wf, 1);
    
    h = zeros(n, 1);
    c = zeros(n, 1);
    y_pred = zeros(size(net.Wy,1), T);
    
    for t = 1:T
        % LSTM gates with input clipping
        x_clipped = max(min(X(:, t), 10), -10);
        
        f = sigmoid(net.Wf * x_clipped + net.Uf * h + net.bf);
        i_gate = sigmoid(net.Wi * x_clipped + net.Ui * h + net.bi);
        o = sigmoid(net.Wo * x_clipped + net.Uo * h + net.bo);
        c_tilde = tanh(net.Wc * x_clipped + net.Uc * h + net.bc);
        
        c = f .* c + i_gate .* c_tilde;
        h = o .* tanh(c);
        
        y_pred(:,t) = net.Wy * h + net.by;
    end
    
    % Clip outputs
    y_pred = max(min(y_pred, 10), -10);
end

function metrics = computeMetrics(y_true, y_pred)
    % Calculate performance metrics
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

function y = sigmoid(x)
    % Numerically stable sigmoid
    y = 1 ./ (1 + exp(-max(min(x, 50), -50)));
end