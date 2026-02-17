% Complete MIMO LSTM implementation for 2-input, 4-output tank system
% Features:
% - Min-max normalization (-1 to 1)
% - Stability constraints
% - Comprehenasive training metrics
% - Weight analysis and visualization
% - Improved numerical stability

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

%% Training Parameters
options = struct();
options.maxEpochs = 500;
options.miniBatchSize = 32;
options.learningRate = 0.001;
options.lambda = 0.03; % Stability penalty weight
options.gradClipThreshold = 1.0; % Gradient clipping threshold
num_hidden_units = 10; % Increased for MIMO system

%% Initialize Network
net = initializeMIMOLSTM(size(X,1), num_hidden_units, num_outputs);

%% Training Loop
num_samples = size(X, 2);
num_batches = ceil(num_samples / options.miniBatchSize);

train_loss_history = zeros(1, options.maxEpochs);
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

for epoch = 1:options.maxEpochs
    % Learning rate scheduling
    if epoch > 100 && mod(epoch, 50) == 0
        options.learningRate = options.learningRate * 0.9;
    end
    learning_rates(epoch) = options.learningRate;
    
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
        [loss, grads, states] = lstmForwardBackward(net, X_batch, T_batch, 2, options.lambda); % max input scale is 2 for [-1,1]
        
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
        net = updateWeightsWithStability(net, grads, options.learningRate, 2); % max input scale is 2 for [-1,1]
        
        epoch_loss = epoch_loss + loss * (end_idx - start_idx + 1) / num_samples;
    end
    
    % Check and record stability
    isStable = checkStability(net, 2); % max input scale is 2 for [-1,1]
    stability_history(epoch) = isStable;
    
    % Store training loss
    train_loss_history(epoch) = epoch_loss;
    
    % Calculate test metrics
    test_pred_scaled = predictStableLSTM(net, X_test);
    test_loss = mean(mean((test_pred_scaled - Y_test).^2));
    test_loss_history(epoch) = test_loss;
    
    % Unscale predictions for metrics calculation
    test_pred = zeros(size(test_pred_scaled));
    for i = 1:num_outputs
        test_pred(i,:) = (test_pred_scaled(i,:) + 1) ./ 2 .* (y_max(i) - y_min(i)) + y_min(i);
    end
    
    % Compute metrics for each output
    for i = 1:num_outputs
        metrics_test = computeMetrics(y_test_un(valid_start:end,i), test_pred(i,:)');
        fit_history(i, epoch) = metrics_test.FIT;
        r2_history(i, epoch) = metrics_test.R2;
        mae_history(i, epoch) = metrics_test.MAE;
        rmse_history(i, epoch) = metrics_test.RMSE;
    end
    
    % Early stopping based on validation loss
    if test_loss < best_val_loss
        best_val_loss = test_loss;
        patience_counter = 0;
        best_net = net; % Save best model
    else
        patience_counter = patience_counter + 1;
    end
    
    % Display progress
    if mod(epoch, 1) == 0 || epoch == 1
        fprintf('Epoch %d/%d - Loss: %.4f | Test MSE: %.4f | ', ...
                epoch, options.maxEpochs, epoch_loss, test_loss);
        fprintf('FIT: [');
        fprintf('%.2f ', fit_history(:, epoch));
        fprintf('] | R²: [');
        fprintf('%.4f ', r2_history(:, epoch));
        fprintf('] | Stable: %d | LR: %.6f\n', isStable, options.learningRate);
    end
    
    % Early stopping if patience exceeded
    if patience_counter >= patience
        fprintf('Early stopping at epoch %d\n', epoch);
        net = best_net; % Restore best model
        break;
    end
end

output_names = {'Tank 1 Level', 'Tank 2 Level', 'Tank 3 Level', 'Tank 4 Level'};

%% Final Evaluation with best model
train_pred_scaled = predictStableLSTM(net, X);
test_pred_scaled = predictStableLSTM(net, X_test);

% Unscale predictions
train_pred = zeros(size(train_pred_scaled));
test_pred = zeros(size(test_pred_scaled));
for i = 1:num_outputs
    train_pred(i,:) = (train_pred_scaled(i,:) + 1) ./ 2 .* (y_max(i) - y_min(i)) + y_min(i);
    test_pred(i,:) = (test_pred_scaled(i,:) + 1) ./ 2 .* (y_max(i) - y_min(i)) + y_min(i);
end

% Compute metrics
metrics_train = cell(1, num_outputs);
metrics_test = cell(1, num_outputs);
for i = 1:num_outputs
    metrics_train{i} = computeMetrics(y_train_un(valid_start:end,i), train_pred(i,:)');
    metrics_test{i} = computeMetrics(y_test_un(valid_start:end,i), test_pred(i,:)');
    
    fprintf('\n%s - Training:\n', output_names{i});
    fprintf('  FIT: %.2f%%, R²: %.4f, MAE: %.4f, RMSE: %.4f\n', ...
            metrics_train{i}.FIT, metrics_train{i}.R2, metrics_train{i}.MAE, metrics_train{i}.RMSE);
    fprintf('%s - Testing:\n', output_names{i});
    fprintf('  FIT: %.2f%%, R²: %.4f, MAE: %.4f, RMSE: %.4f\n', ...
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
     'u_min', 'u_max', 'y_min', 'y_max', 'metrics_train', 'metrics_test', ...
     'train_loss_history', 'test_loss_history', 'stability_history', ...
     'learning_rates', '-v7.3');

%% Plot Results
output_names = {'Tank 1 Level', 'Tank 2 Level', 'Tank 3 Level', 'Tank 4 Level'};

% Prediction vs Actual - Training Data
figure(1);
set(gcf, 'Position', [100, 100, 1200, 800]);
for i = 1:num_outputs
    subplot(2, 2, i);
    plot(time_train, y_train_un(valid_start:end,i), 'r-', 'LineWidth', 1.5); hold on;
    plot(time_train, train_pred(i,1:length(time_train)), 'b--', 'LineWidth', 1.5);
    xlabel('Time (s)'); 
    ylabel(output_names{i}); 
    title(['Training Data - ' output_names{i}]);
    legend('Actual', 'Predicted', 'Location', 'best'); 
    grid on;
end
sgtitle('Training Data: Actual vs Predicted');

% Prediction vs Actual - Test Data
figure(2);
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
figure(3);
set(gcf, 'Position', [100, 100, 1200, 1000]);
subplot(4,1,1);
plot(1:epoch, train_loss_history(1:epoch), 'b-', 'LineWidth', 1.5); hold on;
plot(1:epoch, test_loss_history(1:epoch), 'r-', 'LineWidth', 1.5);
xlabel('Epoch'); ylabel('Loss (MSE)'); title('Training Progress');
legend('Train Loss', 'Test Loss', 'Location', 'best'); grid on;

subplot(4,1,2);
colors = ['r', 'g', 'b', 'm'];
for i = 1:num_outputs
    plot(1:epoch, fit_history(i,1:epoch), [colors(i) '-'], 'LineWidth', 1.5); hold on;
end
xlabel('Epoch'); ylabel('FIT Index'); title('FIT Index Over Time'); 
legend(output_names, 'Location', 'best');
grid on;

subplot(4,1,3);
for i = 1:num_outputs
    plot(1:epoch, r2_history(i,1:epoch), [colors(i) '-'], 'LineWidth', 1.5); hold on;
end
xlabel('Epoch'); ylabel('R²'); title('R² Over Time');
legend(output_names, 'Location', 'best');
grid on;

subplot(4,1,4);
stairs(1:epoch, stability_history(1:epoch), 'k-', 'LineWidth', 1.5);
xlabel('Epoch'); ylabel('Stable (1/0)'); 
title('Stability Over Time'); grid on;
ylim([-0.1 1.1]);
sgtitle('Training Metrics and Stability');

% Learning Rate Schedule
figure(4);
plot(1:epoch, learning_rates(1:epoch), 'm-', 'LineWidth', 2);
xlabel('Epoch'); ylabel('Learning Rate'); 
title('Learning Rate Schedule'); grid on;

% Weight Visualization
figure(5);
set(gcf, 'Position', [100, 100, 1200, 800]);
subplot(2,2,1);
imagesc(Wu1); colorbar; title('Input Weights (All Gates)');
xlabel('Input Dimension'); ylabel('Hidden Units');

subplot(2,2,2);
imagesc(WR1); colorbar; title('Recurrent Weights (All Gates)');
xlabel('Hidden Units'); ylabel('Hidden Units');

subplot(2,2,3);
bar([norm(net.Wi,'fro'), norm(net.Wf,'fro'), norm(net.Wc,'fro'), norm(net.Wo,'fro')]);
title('Frobenius Norm of Input Weight Matrices');
xticklabels({'Input Gate', 'Forget Gate', 'Cell State', 'Output Gate'});
grid on;

subplot(2,2,4);
bar([norm(net.Ui,'fro'), norm(net.Uf,'fro'), norm(net.Uc,'fro'), norm(net.Uo,'fro')]);
title('Frobenius Norm of Recurrent Weight Matrices');
xticklabels({'Input Gate', 'Forget Gate', 'Cell State', 'Output Gate'});
grid on;
sgtitle('Weight Analysis');

% Output Weight Visualization
figure(6);
set(gcf, 'Position', [100, 100, 1200, 400]);
subplot(1,2,1);
imagesc(Wy); colorbar; 
title('Output Weights');
xlabel('Hidden Units'); ylabel('Outputs');
set(gca, 'YTick', 1:num_outputs, 'YTickLabel', output_names);

subplot(1,2,2);
bar(diag(Wy * Wy')); % Show output weight magnitudes
title('Output Weight Magnitudes');
xlabel('Output Index');
ylabel('Weight Magnitude');
set(gca, 'XTick', 1:num_outputs, 'XTickLabel', output_names);
grid on;
sgtitle('Output Weight Analysis');

% Error Distribution
figure(7);
set(gcf, 'Position', [100, 100, 1200, 800]);
for i = 1:num_outputs
    subplot(2, 2, i);
    train_errors = y_train_un(valid_start:end,i) - train_pred(i,:)';
    histogram(train_errors, 50, 'Normalization', 'probability');
    xlabel('Prediction Error'); 
    ylabel('Probability');
    title([output_names{i} ' - Error Distribution']);
    grid on;
end
sgtitle('Training Error Distributions');

% Test Error Distribution
figure(8);
set(gcf, 'Position', [100, 100, 1200, 800]);
for i = 1:num_outputs
    subplot(2, 2, i);
    test_errors = y_test_un(valid_start:end,i) - test_pred(i,:)';
    histogram(test_errors, 50, 'Normalization', 'probability');
    xlabel('Prediction Error'); 
    ylabel('Probability');
    title([output_names{i} ' - Test Error Distribution']);
    grid on;
end
sgtitle('Test Error Distributions');

% Metrics Comparison
figure(9);
set(gcf, 'Position', [100, 100, 1200, 800]);
metrics_names = {'FIT', 'R²', 'MAE', 'RMSE'};
train_metrics = zeros(num_outputs, 4);
test_metrics = zeros(num_outputs, 4);

for i = 1:num_outputs
    train_metrics(i, 1) = metrics_train{i}.FIT;
    train_metrics(i, 2) = metrics_train{i}.R2;
    train_metrics(i, 3) = metrics_train{i}.MAE;
    train_metrics(i, 4) = metrics_train{i}.RMSE;
    
    test_metrics(i, 1) = metrics_test{i}.FIT;
    test_metrics(i, 2) = metrics_test{i}.R2;
    test_metrics(i, 3) = metrics_test{i}.MAE;
    test_metrics(i, 4) = metrics_test{i}.RMSE;
end

for i = 1:4
    subplot(2, 2, i);
    bar([train_metrics(:, i), test_metrics(:, i)]);
    set(gca, 'XTick', 1:num_outputs, 'XTickLabel', output_names);
    ylabel(metrics_names{i});
    title([metrics_names{i} ' - Train vs Test']);
    legend('Train', 'Test', 'Location', 'best');
    grid on;
end
sgtitle('Performance Metrics Comparison');

%% Stability Verification
if checkStability(net, 2) % max input scale is 2 for [-1,1]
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

function net = updateWeightsWithStability(net, grads, lr, input_scale)
    % Update weights with gradient descent
    fields = fieldnames(grads);
    for k = 1:numel(fields)
        field = fields{k};
        if isfield(net, field) && ~isempty(grads.(field))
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

function y = scale_input2(x, xmin, xmax, ymin, ymax)
    % Min-max scaling function
    y = ymin + ((x - xmin) * (ymax - ymin)) / (xmax - xmin);
end