% Complete MIMO LSTM implementation for 2-input, 4-output tank system
% Features:
% - Min-max normalization (-1 to 1)
% - Stability constraints
% - Comprehensive training metrics
% - Weight analysis and visualization
% - Improved numerical stability
% - Fixed training evaluation issues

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

%% Training Parameters
options = struct();
options.maxEpochs = 1000;
options.miniBatchSize = 32;
options.learningRate = 0.001;
options.lambda = 0.03; % Stability penalty weight
options.gradClipThreshold = 1.0; % Gradient clipping threshold
options.weightDecay = 1e-4; % Weight decay for regularization
options.dropoutRate = 0.1; % Dropout-like regularization
num_hidden_units = 10; % Increased for MIMO system

%% Initialize Network
net = initializeMIMOLSTM(size(X,1), num_hidden_units, num_outputs);

%% Training Loop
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
learning_rates = zeros(1, options.maxEpochs);

best_val_loss = inf;
patience = 20;
patience_counter = 0;
best_epoch = 1;

fprintf('Starting training...\n');

for epoch = 1:options.maxEpochs
    % Learning rate scheduling
    if epoch > 100 && mod(epoch, 50) == 0
        options.learningRate = options.learningRate * 0.9;
        fprintf('Learning rate reduced to: %.6f\n', options.learningRate);
    end
    learning_rates(epoch) = options.learningRate;
    
    % Shuffle training data
    idx = randperm(num_samples);
    X_train_epoch = X_train(:, idx);
    T_train_epoch = T_train(:, idx);
    
    epoch_loss = 0;
    
    for batch = 1:num_batches
        % Get batch
        start_idx = (batch-1)*options.miniBatchSize + 1;
        end_idx = min(batch*options.miniBatchSize, num_samples);
        
        X_batch = X_train_epoch(:, start_idx:end_idx);
        T_batch = T_train_epoch(:, start_idx:end_idx);
        
        % Forward and backward pass
        [loss, grads, states] = lstmForwardBackward(net, X_batch, T_batch, 2, options.lambda);
        
        % Gradient clipping
        fields = fieldnames(grads);
        for k = 1:numel(fields)
            field = fields{k};
            grad_norm = norm(grads.(field)(:));
            if grad_norm > options.gradClipThreshold
                grads.(field) = grads.(field) * (options.gradClipThreshold/grad_norm);
            end
        end
        
        % Update weights with enhanced regularization
        net = updateWeightsWithEnhancedRegularization(net, grads, options.learningRate, 2, epoch, options);
        
        epoch_loss = epoch_loss + loss * (end_idx - start_idx + 1) / num_samples;
    end
    
    % Check and record stability
    isStable = checkStability(net, 2);
    stability_history(epoch) = isStable;
    
    % Store training loss
    train_loss_history(epoch) = epoch_loss;
    
    % Calculate validation loss
    val_pred_scaled = predictStableLSTM(net, X_val);
    val_loss = mean(mean((val_pred_scaled - T_val).^2));
    val_loss_history(epoch) = val_loss;
    
    % Calculate test metrics
    test_pred_scaled = predictStableLSTM(net, X_test);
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
    if mod(epoch, 1) == 0 || epoch == 1
        fprintf('Epoch %d/%d - Train Loss: %.4f | Val Loss: %.4f | Test Loss: %.4f | ', ...
                epoch, options.maxEpochs, epoch_loss, val_loss, test_loss);
        fprintf('FIT: [');
        fprintf('%.2f ', fit_history(:, epoch));
        fprintf('] | ');
        fprintf('Improvement: %s | Stable: %d | LR: %.6f\n', improvement_type, isStable, options.learningRate);
    end
    
    % Early stopping if patience exceeded
    if patience_counter >= patience
        fprintf('Early stopping at epoch %d. Best model was at epoch %d\n', epoch, best_epoch);
        net = best_net;
        
        % Final validation
        final_val_loss = mean(mean((predictStableLSTM(net, X_val) - T_val).^2));
        final_test_loss = mean(mean((predictStableLSTM(net, X_test) - Y_test).^2));
        fprintf('Final validation loss: %.6f, Final test loss: %.6f\n', final_val_loss, final_test_loss);
        break;
    end
end

%% Final Evaluation with Corrected Scaling
fprintf('\n=== Final Evaluation ===\n');

% Get predictions for all sets
train_pred_scaled = predictStableLSTM(net, X_train);
val_pred_scaled = predictStableLSTM(net, X_val);
test_pred_scaled = predictStableLSTM(net, X_test);

% Debug: Check scaled values range
fprintf('Scaled predictions range - Train: [%.4f, %.4f], Val: [%.4f, %.4f], Test: [%.4f, %.4f]\n', ...
        min(train_pred_scaled(:)), max(train_pred_scaled(:)), ...
        min(val_pred_scaled(:)), max(val_pred_scaled(:)), ...
        min(test_pred_scaled(:)), max(test_pred_scaled(:)));

% Ensure predictions are properly scaled before unscaling
train_pred_scaled = max(min(train_pred_scaled, 1), -1);
val_pred_scaled = max(min(val_pred_scaled, 1), -1);
test_pred_scaled = max(min(test_pred_scaled, 1), -1);

% Unscale predictions correctly
train_pred = zeros(size(train_pred_scaled));
val_pred = zeros(size(val_pred_scaled));
test_pred = zeros(size(test_pred_scaled));

for i = 1:num_outputs
    train_pred(i,:) = (train_pred_scaled(i,:) + 1) ./ 2 .* (y_max(i) - y_min(i)) + y_min(i);
    val_pred(i,:) = (val_pred_scaled(i,:) + 1) ./ 2 .* (y_max(i) - y_min(i)) + y_min(i);
    test_pred(i,:) = (test_pred_scaled(i,:) + 1) ./ 2 .* (y_max(i) - y_min(i)) + y_min(i);
end

% Get actual targets (unscaled)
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

%% Weight Analysis and Export
% Extract weights for analysis
Wu1 = [net.Wi; net.Wf; net.Wc; net.Wo];  % Combined input weights
WR1 = [net.Ui; net.Uf; net.Uc; net.Uo];  % Combined recurrent weights
b1 = [net.bi; net.bf; net.bc; net.bo];   % Combined biases
Wy = net.Wy;  % Output weights
by = net.by;  % Output bias

% Save all variables
save('Lstm_4tank_deltaissmodel.mat', 'net', 'Wu1', 'WR1', 'b1', 'Wy', 'by', ...
     'u_min', 'u_max', 'y_min', 'y_max', 'metrics_train', 'metrics_val', 'metrics_test', ...
     'train_loss_history', 'val_loss_history', 'test_loss_history', 'stability_history', ...
     'learning_rates', '-v7.3');

fprintf('\nModel saved to Lstm_4tank_deltaissmodel.mat\n');

%% Diagnostic Plots
figure(10);
set(gcf, 'Position', [100, 100, 1200, 800]);

% Plot scaled vs unscaled comparisons for first output
subplot(2,2,1);
plot(T_train(1,:), train_pred_scaled(1,:), 'bo', 'MarkerSize', 3);
xlabel('Scaled Training Targets'); ylabel('Scaled Predictions');
title('Training Data: Scaled Targets vs Predictions');
grid on; axis equal;

subplot(2,2,2);
plot(y_train_actual(1,:), train_pred(1,:), 'ro', 'MarkerSize', 3);
xlabel('Actual Training Values'); ylabel('Predicted Values');
title('Training Data: Actual vs Predicted (Unscaled)');
grid on;

subplot(2,2,3);
histogram(train_pred_scaled(1,:) - T_train(1,:), 50);
xlabel('Scaled Prediction Error'); ylabel('Frequency');
title('Scaled Training Error Distribution');

subplot(2,2,4);
histogram(y_train_actual(1,:) - train_pred(1,:), 50);
xlabel('Unscaled Prediction Error'); ylabel('Frequency');
title('Unscaled Training Error Distribution');
sgtitle('Diagnostic Plots - Training Data Analysis');

%% Plot Results
% Prediction vs Actual - Training Data
figure(1);
set(gcf, 'Position', [100, 100, 1200, 800]);
for i = 1:num_outputs
    subplot(2, 2, i);
    plot(time_train(train_idx), y_train_actual(i,:), 'r-', 'LineWidth', 1.5); hold on;
    plot(time_train(train_idx), train_pred(i,:), 'b--', 'LineWidth', 1.5);
    xlabel('Time (s)'); 
    ylabel(output_names{i}); 
    title(['Training Data - ' output_names{i}]);
    legend('Actual', 'Predicted', 'Location', 'best'); 
    grid on;
end
sgtitle('Training Data: Actual vs Predicted');

% Prediction vs Actual - Validation Data
figure(2);
set(gcf, 'Position', [100, 100, 1200, 800]);
for i = 1:num_outputs
    subplot(2, 2, i);
    plot(time_train(val_idx), y_val_actual(i,:), 'r-', 'LineWidth', 1.5); hold on;
    plot(time_train(val_idx), val_pred(i,:), 'b--', 'LineWidth', 1.5);
    xlabel('Time (s)'); 
    ylabel(output_names{i}); 
    title(['Validation Data - ' output_names{i}]);
    legend('Actual', 'Predicted', 'Location', 'best'); 
    grid on;
end
sgtitle('Validation Data: Actual vs Predicted');

% Prediction vs Actual - Test Data
figure(3);
set(gcf, 'Position', [100, 100, 1200, 800]);
for i = 1:num_outputs
    subplot(2, 2, i);
    plot(time_test, y_test_un(valid_start:end,i), 'r-', 'LineWidth', 1.5); hold on;
    plot(time_test, test_pred(i,1:length(time_test)), 'b--', 'LineWidth', 1.5);
    xlabel('Time (s)'); 
    ylabel(output_names{i}); 
    title(['Test Data - ' output_names{i}]);
    legend('Actual', 'Predicted', 'Location', 'best'); 
    grid on;
end
sgtitle('Test Data: Actual vs Predicted');

% Training Progress
figure(4);
set(gcf, 'Position', [100, 100, 1200, 1000]);
subplot(4,1,1);
plot(1:epoch, train_loss_history(1:epoch), 'b-', 'LineWidth', 1.5); hold on;
plot(1:epoch, val_loss_history(1:epoch), 'g-', 'LineWidth', 1.5);
plot(1:epoch, test_loss_history(1:epoch), 'r-', 'LineWidth', 1.5);
xlabel('Epoch'); ylabel('Loss (MSE)'); title('Training Progress');
legend('Train Loss', 'Validation Loss', 'Test Loss', 'Location', 'best'); grid on;

subplot(4,1,2);
colors = ['r', 'g', 'b', 'm'];
for i = 1:num_outputs
    plot(1:epoch, fit_history(i,1:epoch), [colors(i) '-'], 'LineWidth', 1.5); hold on;
end
xlabel('Epoch'); ylabel('FIT Index'); title('FIT Index Over Time (Validation)'); 
legend(output_names, 'Location', 'best');
grid on;

subplot(4,1,3);
for i = 1:num_outputs
    plot(1:epoch, r2_history(i,1:epoch), [colors(i) '-'], 'LineWidth', 1.5); hold on;
end
xlabel('Epoch'); ylabel('R²'); title('R² Over Time (Validation)');
legend(output_names, 'Location', 'best');
grid on;

subplot(4,1,4);
stairs(1:epoch, stability_history(1:epoch), 'k-', 'LineWidth', 1.5);
xlabel('Epoch'); ylabel('Stable (1/0)'); 
title('Stability Over Time'); grid on;
ylim([-0.1 1.1]);
sgtitle('Training Metrics and Stability');

% Learning Rate Schedule
figure(5);
plot(1:epoch, learning_rates(1:epoch), 'm-', 'LineWidth', 2);
xlabel('Epoch'); ylabel('Learning Rate'); 
title('Learning Rate Schedule'); grid on;

% Metrics Comparison
figure(6);
set(gcf, 'Position', [100, 100, 1200, 800]);
metrics_names = {'FIT', 'R²', 'MAE', 'RMSE'};
train_metrics = zeros(num_outputs, 4);
val_metrics = zeros(num_outputs, 4);
test_metrics = zeros(num_outputs, 4);

for i = 1:num_outputs
    train_metrics(i, 1) = metrics_train{i}.FIT;
    train_metrics(i, 2) = metrics_train{i}.R2;
    train_metrics(i, 3) = metrics_train{i}.MAE;
    train_metrics(i, 4) = metrics_train{i}.RMSE;
    
    val_metrics(i, 1) = metrics_val{i}.FIT;
    val_metrics(i, 2) = metrics_val{i}.R2;
    val_metrics(i, 3) = metrics_val{i}.MAE;
    val_metrics(i, 4) = metrics_val{i}.RMSE;
    
    test_metrics(i, 1) = metrics_test{i}.FIT;
    test_metrics(i, 2) = metrics_test{i}.R2;
    test_metrics(i, 3) = metrics_test{i}.MAE;
    test_metrics(i, 4) = metrics_test{i}.RMSE;
end

for i = 1:4
    subplot(2, 2, i);
    bar([train_metrics(:, i), val_metrics(:, i), test_metrics(:, i)]);
    set(gca, 'XTick', 1:num_outputs, 'XTickLabel', output_names);
    ylabel(metrics_names{i});
    title([metrics_names{i} ' - Train vs Val vs Test']);
    legend('Train', 'Validation', 'Test', 'Location', 'best');
    grid on;
end
sgtitle('Performance Metrics Comparison');

%% Stability Verification
if checkStability(net, 2)
    disp('Network is δISS stable!');
    % Additional stability analysis
    sigma_f = sigmoid(norm([net.Wf * 2, net.Uf, net.bf], 'fro'));
    sigma_i = sigmoid(norm([net.Wi * 2, net.Ui, net.bi], 'fro'));
    sigma_o = sigmoid(norm([net.Wo * 2, net.Uo, net.bo], 'fro'));
    sigma_c = tanh(norm([net.Wc * 2, net.Uc, net.bc], 'fro'));
    
    fprintf('Stability parameters:\n');
    fprintf('  σ_f: %.4f\n', sigma_f);
    fprintf('  σ_i: %.4f\n', sigma_i);
    fprintf('  σ_o: %.4f\n', sigma_o);
    fprintf('  σ_c: %.4f\n', sigma_c);
else
    disp('Network is not δISS stable.');
end

fprintf('\n=== Training Completed ===\n');
fprintf('Best model at epoch: %d\n', best_epoch);
fprintf('Final validation loss: %.6f\n', val_loss_history(best_epoch));
fprintf('Final test loss: %.6f\n', test_loss_history(best_epoch));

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
    if lambda > 0 && isstruct(iss_grad)
        fields = fieldnames(iss_grad);
        for k = 1:numel(fields)
            field = fields{k};
            if isfield(grads, field) && ~isempty(iss_grad.(field))
                grads.(field) = grads.(field) + lambda * iss_grad.(field);
            end
        end
    end
    
    states.h = h;
    states.c = c;
end

function net = updateWeightsWithEnhancedRegularization(net, grads, lr, input_scale, epoch, options)
    % Update weights with enhanced regularization
    fields = fieldnames(grads);
    for k = 1:numel(fields)
        field = fields{k};
        if isfield(net, field) && ~isempty(grads.(field))
            % Apply weight decay
            grads.(field) = grads.(field) + options.weightDecay * net.(field);
            
            % Apply dropout-like regularization (except biases)
            if ~contains(field, 'b') && rand() < options.dropoutRate
                grads.(field) = grads.(field) * 0.5; % Reduce gradient magnitude
            end
            
            % Add small gradient noise for better generalization
            grad_noise_std = 0.001;
            grads.(field) = grads.(field) + grad_noise_std * randn(size(grads.(field)));
            
            net.(field) = net.(field) - lr * grads.(field);
        end
    end
    
    % Project weights to satisfy δISS constraints if needed
    if ~checkStability(net, input_scale)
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
        epsilon = 1e-10;
        
        % Calculate with safer numerical approach
        sigma_f = min(sigmoid(norm([net.Wf * input_scale, net.Uf], 'fro') + norm(net.bf, 2)), 1-epsilon);
        sigma_i = min(sigmoid(norm([net.Wi * input_scale, net.Ui], 'fro') + norm(net.bi, 2)), 1-epsilon);
        sigma_o = min(sigmoid(norm([net.Wo * input_scale, net.Uo], 'fro') + norm(net.bo, 2)), 1-epsilon);
        sigma_c = min(tanh(norm([net.Wc * input_scale, net.Uc], 'fro') + norm(net.bc, 2)), 1-epsilon);
        
        % Calculate stability scores with protection
        if sigma_f > 1 - epsilon
            sigma_x = 1;
            alpha = sigma_i * norm(net.Uc, 'fro') + 0.25 * norm(net.Ui, 'fro') * sigma_c;
        else
            sigma_x = tanh(sigma_i * sigma_c / (1 - sigma_f));
            alpha = 0.25 * norm(net.Uf, 'fro') * sigma_i * sigma_c / (1 - sigma_f) + ...
                   sigma_i * norm(net.Uc, 'fro') + 0.25 * norm(net.Ui, 'fro') * sigma_c;
        end
        
        score1 = -1 + sigma_f + alpha * sigma_o + 0.25 * sigma_x * norm(net.Uo, 'fro');
        score2 = 0.25 * sigma_f * sigma_x * norm(net.Uo, 'fro');
        
        isStable = (score1 < score2) && (score2 < 1);
    catch
        isStable = false;
    end
end

function [loss, grad] = issConstraint(net, input_scale)
    % More robust δISS constraint calculation
    loss = 0;
    grad = struct();
    
    try
        % Calculate with safer numerical approach
        epsilon = 1e-10;
        
        % Calculate gate activations with bounds
        sigma_f = min(sigmoid(norm([net.Wf * input_scale, net.Uf], 'fro') + norm(net.bf, 2)), 1-epsilon);
        sigma_i = min(sigmoid(norm([net.Wi * input_scale, net.Ui], 'fro') + norm(net.bi, 2)), 1-epsilon);
        sigma_o = min(sigmoid(norm([net.Wo * input_scale, net.Uo], 'fro') + norm(net.bo, 2)), 1-epsilon);
        sigma_c = min(tanh(norm([net.Wc * input_scale, net.Uc], 'fro') + norm(net.bc, 2)), 1-epsilon);
        
        % Calculate stability scores with protection
        if sigma_f > 1 - epsilon
            sigma_x = 1;
            alpha = sigma_i * norm(net.Uc, 'fro') + 0.25 * norm(net.Ui, 'fro') * sigma_c;
        else
            sigma_x = tanh(sigma_i * sigma_c / (1 - sigma_f));
            alpha = 0.25 * norm(net.Uf, 'fro') * sigma_i * sigma_c / (1 - sigma_f) + ...
                   sigma_i * norm(net.Uc, 'fro') + 0.25 * norm(net.Ui, 'fro') * sigma_c;
        end
        
        score1 = -1 + sigma_f + alpha * sigma_o + 0.25 * sigma_x * norm(net.Uo, 'fro');
        score2 = 0.25 * sigma_f * sigma_x * norm(net.Uo, 'fro');
        
        % Apply constraints with soft penalties
        loss = max(score1 - score2, 0)^2 + max(score2 - 1, 0)^2;
        
    catch
        loss = 1e6; % Large penalty if calculation fails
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

function metrics = computeMetrics(y_true, y_pred)
    y_true = y_true(:);
    y_pred = y_pred(:);
    valid_idx = ~isnan(y_true) & ~isnan(y_pred);
    y_true = y_true(valid_idx);
    y_pred = y_pred(valid_idx);
    
    if isempty(y_true) || isempty(y_pred)
        metrics.FIT = NaN;
        metrics.R2 = NaN;
        metrics.MAE = NaN;
        metrics.RMSE = NaN;
        metrics.MSE = NaN;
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
    
    % MSE
    metrics.MSE = mean(residuals.^2);
end

function y = sigmoid(x)
    y = 1 ./ (1 + exp(-x));
end