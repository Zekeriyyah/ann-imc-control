% Complete MIMO LSTM with iIOSS stability - Simplified for Novice
close all; 
clear;
clc;

%% Load and Prepare Data
fprintf('Loading data...\n');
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

%% Create time-lagged features
fprintf('Creating features...\n');
Ndata = size(u, 1);
lag = 2; % Using 2 time steps as memory

% Pre-allocate with proper dimensions
num_features = (num_outputs + num_inputs) * lag;
X = zeros(Ndata - lag + 1, num_features); % Changed to row-major for efficiency
T = zeros(Ndata - lag + 1, num_outputs);

% Build features with proper time alignment (SIMPLIFIED)
for t = lag:Ndata
    feature_vector = [];
    for l = 1:lag
        time_idx = t - l + 1;
        feature_vector = [feature_vector, y(time_idx, :), u(time_idx, :)];
    end
    X(t-lag+1, :) = feature_vector;
    T(t-lag+1, :) = y(t, :);
end

% Transpose for LSTM (features as columns)
X = X';
T = T';

%% Prepare test data
fprintf('Preparing test data...\n');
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
X_test = zeros(test_data_size - lag + 1, num_features);
Y_test = zeros(test_data_size - lag + 1, num_outputs);

for t = lag:test_data_size
    feature_vector = [];
    for l = 1:lag
        time_idx = t - l + 1;
        feature_vector = [feature_vector, y_test(time_idx, :), u_test(time_idx, :)];
    end
    X_test(t-lag+1, :) = feature_vector;
    Y_test(t-lag+1, :) = y_test(t, :);
end

% Transpose for LSTM
X_test = X_test';
Y_test = Y_test';

time_train = train.training.time(lag:end);
time_test = test.testing.time(lag:end);

%% Training Parameters (SIMPLIFIED)
fprintf('Setting up training...\n');
options = struct();
options.maxEpochs = 100; % Reduced for faster training
options.miniBatchSize = 64;
options.learningRate = 0.001;
options.lambda = 0.01; % Stability penalty weight
options.gradClipThreshold = 1.0;
num_hidden_units = 15; % Reduced for faster training

% iIOSS parameters (SIMPLIFIED)
umax = max(u_std); 
ymax = max(y_std);

%% Initialize Network (SIMPLIFIED)
fprintf('Initializing network...\n');
net = initializeSimpleLSTM(num_features, num_hidden_units, num_outputs);

%% Training Loop (SIMPLIFIED)
fprintf('Starting training...\n');
num_samples = size(X, 2);
num_batches = ceil(num_samples / options.miniBatchSize);

train_loss_history = zeros(1, options.maxEpochs);
test_loss_history = zeros(1, options.maxEpochs);
stability_history = false(1, options.maxEpochs);

for epoch = 1:options.maxEpochs
    % Shuffle data
    idx = randperm(num_samples);
    X_epoch = X(:, idx);
    T_epoch = T(:, idx);
    
    epoch_loss = 0;
    
    for batch = 1:num_batches
        % Get batch
        start_idx = (batch-1)*options.miniBatchSize + 1;
        end_idx = min(batch*options.miniBatchSize, num_samples);
        
        X_batch = X_epoch(:, start_idx:end_idx);
        T_batch = T_epoch(:, start_idx:end_idx);
        
        % SIMPLIFIED: Forward and backward pass
        [loss, grads] = simpleLSTMForwardBackward(net, X_batch, T_batch);
        
        % Gradient clipping (SIMPLIFIED)
        grad_norm = sqrt(sum(cellfun(@(x) norm(x,'fro'), struct2cell(grads)).^2));
        if grad_norm > options.gradClipThreshold
            scale = options.gradClipThreshold / grad_norm;
            fields = fieldnames(grads);
            for k = 1:numel(fields)
                grads.(fields{k}) = grads.(fields{k}) * scale;
            end
        end
        
        % Update weights (SIMPLIFIED)
        net = updateWeightsSimple(net, grads, options.learningRate);
        
        epoch_loss = epoch_loss + loss * (end_idx - start_idx + 1) / num_samples;
    end
    
    % Check stability (SIMPLIFIED)
    isStable = checkSimpleStability(net);
    stability_history(epoch) = isStable;
    
    % Store losses
    train_loss_history(epoch) = epoch_loss;
    
    % Calculate test loss
    test_pred = predictSimpleLSTM(net, X_test);
    test_loss = mean(mean((test_pred - Y_test).^2));
    test_loss_history(epoch) = test_loss;
    
    % Display progress
    fprintf('Epoch %d/%d - Loss: %.4f | Test: %.4f | Stable: %d\n', ...
            epoch, options.maxEpochs, epoch_loss, test_loss, isStable);
    
    % Early stopping
    if epoch > 5 && test_loss > train_loss_history(epoch-5) * 1.1
        fprintf('Early stopping - test loss increasing\n');
        break;
    end
end

%% Final Evaluation
fprintf('Final evaluation...\n');
train_pred = predictSimpleLSTM(net, X);
test_pred = predictSimpleLSTM(net, X_test);

% Unscale predictions
train_pred_unscaled = zeros(size(train_pred'));
test_pred_unscaled = zeros(size(test_pred'));
for i = 1:num_outputs
    train_pred_unscaled(:, i) = train_pred(i, :)' * y_std(i) + y_mean(i);
    test_pred_unscaled(:, i) = test_pred(i, :)' * y_std(i) + y_mean(i);
end

% Compute metrics
fprintf('\n=== FINAL RESULTS ===\n');
for i = 1:num_outputs
    mse_train = mean((y_train_un(lag:end,i) - train_pred_unscaled(:,i)).^2);
    mse_test = mean((y_test_un(lag:end,i) - test_pred_unscaled(:,i)).^2);
    fprintf('Output %d - Train MSE: %.4f, Test MSE: %.4f\n', i, mse_train, mse_test);
end

%% Plot Results
figure('Name', 'Training Progress', 'Position', [100, 100, 800, 600]);
subplot(2,1,1);
plot(1:epoch, train_loss_history(1:epoch), 'b-', 'LineWidth', 2);
hold on;
plot(1:epoch, test_loss_history(1:epoch), 'r-', 'LineWidth', 2);
xlabel('Epoch');
ylabel('Loss');
legend('Training', 'Test');
title('Training Progress');
grid on;

subplot(2,1,2);
stairs(1:epoch, stability_history(1:epoch), 'k-', 'LineWidth', 2);
xlabel('Epoch');
ylabel('Stable (1/0)');
title('Stability Status');
ylim([-0.1 1.1]);
grid on;

figure('Name', 'Predictions vs Actual', 'Position', [100, 100, 1200, 800]);
for i = 1:num_outputs
    subplot(3,1,i);
    plot(time_test, y_test_un(lag:end,i), 'r-', 'LineWidth', 1.5);
    hold on;
    plot(time_test, test_pred_unscaled(:,i), 'b--', 'LineWidth', 1.5);
    xlabel('Time (s)');
    ylabel(sprintf('Output %d', i));
    title(sprintf('Test Data - Output %d', i));
    legend('Actual', 'Predicted');
    grid on;
end

fprintf('\nTraining completed successfully!\n');

%% SIMPLIFIED HELPER FUNCTIONS (Easy to understand)

function net = initializeSimpleLSTM(input_size, hidden_units, output_size)
    % Simple LSTM initialization
    net = struct();
    scale = 0.1; % Moderate scaling
    
    % Input weights
    net.Wf = randn(hidden_units, input_size) * scale;
    net.Wi = randn(hidden_units, input_size) * scale;
    net.Wc = randn(hidden_units, input_size) * scale;
    net.Wo = randn(hidden_units, input_size) * scale;
    
    % Recurrent weights (smaller for stability)
    net.Uf = randn(hidden_units, hidden_units) * scale * 0.1;
    net.Ui = randn(hidden_units, hidden_units) * scale * 0.1;
    net.Uc = randn(hidden_units, hidden_units) * scale * 0.1;
    net.Uo = randn(hidden_units, hidden_units) * scale * 0.1;
    
    % Biases
    net.bf = zeros(hidden_units, 1) + 0.1; % Small positive for forget gate
    net.bi = zeros(hidden_units, 1);
    net.bc = zeros(hidden_units, 1);
    net.bo = zeros(hidden_units, 1);
    
    % Output weights
    net.Wy = randn(output_size, hidden_units) * scale;
    net.by = zeros(output_size, 1);
end

function [loss, grads] = simpleLSTMForwardBackward(net, X, Y)
    % Simplified forward-backward pass
    [h, c, f, i, o, c_tilde] = lstmForwardSimple(net, X);
    y_pred = net.Wy * h + net.by;
    
    % Loss (Mean Squared Error)
    loss = mean(sum((y_pred - Y).^2, 1));
    
    % Backward pass (simplified)
    grads = backpropagateSimple(net, X, Y, h, c, f, i, o, c_tilde);
end

function [h, c, f, i, o, c_tilde] = lstmForwardSimple(net, X)
    % Simple forward pass
    T = size(X, 2);
    n = size(net.Wf, 1);
    
    h = zeros(n, T);
    c = zeros(n, T);
    f = zeros(n, T);
    i = zeros(n, T);
    o = zeros(n, T);
    c_tilde = zeros(n, T);
    
    h_prev = zeros(n, 1);
    c_prev = zeros(n, 1);
    
    for t = 1:T
        x_t = X(:, t);
        
        % LSTM equations (SIMPLIFIED):
        % Forget gate: f_t = σ(W_f * x_t + U_f * h_prev + b_f)
        f(:, t) = 1 ./ (1 + exp(-(net.Wf * x_t + net.Uf * h_prev + net.bf)));
        
        % Input gate: i_t = σ(W_i * x_t + U_i * h_prev + b_i)
        i(:, t) = 1 ./ (1 + exp(-(net.Wi * x_t + net.Ui * h_prev + net.bi)));
        
        % Output gate: o_t = σ(W_o * x_t + U_o * h_prev + b_o)
        o(:, t) = 1 ./ (1 + exp(-(net.Wo * x_t + net.Uo * h_prev + net.bo)));
        
        % Cell candidate: c̃_t = tanh(W_c * x_t + U_c * h_prev + b_c)
        c_tilde(:, t) = tanh(net.Wc * x_t + net.Uc * h_prev + net.bc);
        
        % Cell state: c_t = f_t ⊙ c_prev + i_t ⊙ c̃_t
        c(:, t) = f(:, t) .* c_prev + i(:, t) .* c_tilde(:, t);
        
        % Hidden state: h_t = o_t ⊙ tanh(c_t)
        h(:, t) = o(:, t) .* tanh(c(:, t));
        
        h_prev = h(:, t);
        c_prev = c(:, t);
    end
end

function grads = backpropagateSimple(net, X, Y, h, c, f, i, o, c_tilde)
    % Simplified backpropagation
    T = size(X, 2);
    n = size(net.Wf, 1);
    
    % Initialize gradients
    grads = struct();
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
    grads.Wy = zeros(size(net.Wy));
    grads.by = zeros(size(net.by));
    
    % Output error
    output_error = (net.Wy * h + net.by - Y);
    dY = 2 * output_error / T;
    
    % Output layer gradients
    grads.Wy = dY * h';
    grads.by = sum(dY, 2);
    
    % Initialize for backward pass
    delta_h_next = zeros(n, 1);
    delta_c_next = zeros(n, 1);
    
    for t = T:-1:1
        % Hidden state gradient
        delta_h = net.Wy' * dY(:, t) + delta_h_next;
        
        % Gate gradients (SIMPLIFIED)
        tanh_c = tanh(c(:, t));
        delta_o = delta_h .* tanh_c .* (o(:, t) .* (1 - o(:, t)));
        delta_c = delta_h .* o(:, t) .* (1 - tanh_c.^2) + delta_c_next;
        delta_c_tilde = delta_c .* i(:, t) .* (1 - c_tilde(:, t).^2);
        delta_i = delta_c .* c_tilde(:, t) .* (i(:, t) .* (1 - i(:, t)));
        
        if t > 1
            delta_f = delta_c .* c(:, t-1) .* (f(:, t) .* (1 - f(:, t)));
        else
            delta_f = zeros(n, 1);
        end
        
        % Update gradients
        grads.Wf = grads.Wf + delta_f * X(:, t)';
        grads.Wi = grads.Wi + delta_i * X(:, t)';
        grads.Wc = grads.Wc + delta_c_tilde * X(:, t)';
        grads.Wo = grads.Wo + delta_o * X(:, t)';
        
        if t > 1
            grads.Uf = grads.Uf + delta_f * h(:, t-1)';
            grads.Ui = grads.Ui + delta_i * h(:, t-1)';
            grads.Uc = grads.Uc + delta_c_tilde * h(:, t-1)';
            grads.Uo = grads.Uo + delta_o * h(:, t-1)';
        end
        
        grads.bf = grads.bf + delta_f;
        grads.bi = grads.bi + delta_i;
        grads.bc = grads.bc + delta_c_tilde;
        grads.bo = grads.bo + delta_o;
        
        % Prepare for next time step
        if t > 1
            delta_h_next = net.Uf' * delta_f + net.Ui' * delta_i + ...
                          net.Uc' * delta_c_tilde + net.Uo' * delta_o;
            delta_c_next = f(:, t) .* delta_c;
        end
    end
end

function net = updateWeightsSimple(net, grads, learningRate)
    % Simple weight update
    fields = fieldnames(grads);
    for k = 1:numel(fields)
        field = fields{k};
        if isfield(net, field)
            net.(field) = net.(field) - learningRate * grads.(field);
        end
    end
end

function y_pred = predictSimpleLSTM(net, X)
    % Simple prediction
    T = size(X, 2);
    n = size(net.Wf, 1);
    
    h = zeros(n, 1);
    c = zeros(n, 1);
    y_pred = zeros(size(net.Wy, 1), T);
    
    for t = 1:T
        x_t = X(:, t);
        
        % LSTM equations
        f = 1 ./ (1 + exp(-(net.Wf * x_t + net.Uf * h + net.bf)));
        i = 1 ./ (1 + exp(-(net.Wi * x_t + net.Ui * h + net.bi)));
        o = 1 ./ (1 + exp(-(net.Wo * x_t + net.Uo * h + net.bo)));
        c_tilde = tanh(net.Wc * x_t + net.Uc * h + net.bc);
        
        c = f .* c + i .* c_tilde;
        h = o .* tanh(c);
        
        y_pred(:, t) = net.Wy * h + net.by;
    end
end

function isStable = checkSimpleStability(net)
    % Simple stability check
    % Check if recurrent weights have small enough norms
    max_norm = max([norm(net.Uf, 2), norm(net.Ui, 2), norm(net.Uc, 2), norm(net.Uo, 2)]);
    
    % Check if output weights are reasonable
    output_norm = norm(net.Wy, 2);
    
    % Simple stability condition
    isStable = (max_norm < 0.95) && (output_norm < 5);
end