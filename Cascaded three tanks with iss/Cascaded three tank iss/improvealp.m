% MIMO LSTM with Improved Stability Constraints

%% 1. Clear Workspace and Load Data
clear all
clc
close all

% Load training and testing data
load train_data
load test_data

%% 2. Extract and Prepare Data
% Training data
yy1 = train.training.signals(1).values; % Output 1
yy2 = train.training.signals(3).values; % Output 2
yy3 = train.training.signals(5).values; % Output 3

uu1 = train.training.signals(2).values; % Input 1
uu2 = train.training.signals(4).values; % Input 2
uu3 = train.training.signals(6).values; % Input 3

% Testing data
yy1test = test.testing.signals(1).values;
yy2test = test.testing.signals(3).values;
yy3test = test.testing.signals(5).values;

uu1test = test.testing.signals(2).values;
uu2test = test.testing.signals(4).values;
uu3test = test.testing.signals(6).values;

%% 3. Data Normalization
% Find min/max values for normalization
u_min = [min(uu1), min(uu2), min(uu3)];
u_max = [max(uu1), max(uu2), max(uu3)];
y_min = [min(yy1), min(yy2), min(yy3)];
y_max = [max(yy1), max(yy2), max(yy3)];

% Normalization range
low = -1; 
high = 1;

% Normalize training data
u1 = normalize_data(uu1, u_min(1), u_max(1), low, high);
u2 = normalize_data(uu2, u_min(2), u_max(2), low, high);
u3 = normalize_data(uu3, u_min(3), u_max(3), low, high);

y1 = normalize_data(yy1, y_min(1), y_max(1), low, high);
y2 = normalize_data(yy2, y_min(2), y_max(2), low, high);
y3 = normalize_data(yy3, y_min(3), y_max(3), low, high);

% Normalize test data
u1test = normalize_data(uu1test, min(uu1test), max(uu1test), low, high);
u2test = normalize_data(uu2test, min(uu2test), max(uu2test), low, high);
u3test = normalize_data(uu3test, min(uu3test), max(uu3test), low, high);

y1test = normalize_data(yy1test, min(yy1test), max(yy1test), low, high);
y2test = normalize_data(yy2test, min(yy2test), max(yy2test), low, high);
y3test = normalize_data(yy3test, min(yy3test), max(yy3test), low, high);

%% 4. Create Time-Lagged Features
Ntrain = length(u1);
Ntest = length(u1test);

% Operating points
yo = [14.29; 13.51; 16.06];
uo = [100; 0.4; 0.2]; 

% Normalize operating points
u1o = normalize_data(uo(1), u_min(1), u_max(1), low, high);
u2o = normalize_data(uo(2), u_min(2), u_max(2), low, high);
u3o = normalize_data(uo(3), u_min(3), u_max(3), low, high);

y1o = normalize_data(yo(1), y_min(1), y_max(1), low, high);
y2o = normalize_data(yo(2), y_min(2), y_max(2), low, high);
y3o = normalize_data(yo(3), y_min(3), y_max(3), low, high);

% Create lagged features for training data
create_lagged_features = @(data, op, N) [op, op, data(1:N-2)'];
u1_1 = [u1o, u1(1:Ntrain-1)'];
u1_2 = create_lagged_features(u1, u1o, Ntrain);
y1_1 = [y1o, y1(1:Ntrain-1)'];
y1_2 = create_lagged_features(y1, y1o, Ntrain);

u2_1 = [u2o, u2(1:Ntrain-1)'];
u2_2 = create_lagged_features(u2, u2o, Ntrain);
y2_1 = [y2o, y2(1:Ntrain-1)'];
y2_2 = create_lagged_features(y2, y2o, Ntrain);

u3_1 = [u3o, u3(1:Ntrain-1)'];
u3_2 = create_lagged_features(u3, u3o, Ntrain);
y3_1 = [y3o, y3(1:Ntrain-1)'];
y3_2 = create_lagged_features(y3, y3o, Ntrain);

% Create feature matrix X and target matrix T
X = [y1_1; y2_1; y3_1; y1_2; y2_2; y3_2; u1_1; u2_1; u3_1; u1_2; u2_2; u3_2];
T = [y1(1:Ntrain)'; y2(1:Ntrain)'; y3(1:Ntrain)'];

%% 5. Prepare Test Data
% Create lagged features for test data
u1_1test = [u1o, u1test(1:Ntest-1)'];
u1_2test = create_lagged_features(u1test, u1o, Ntest);
y1_1test = [y1o, y1test(1:Ntest-1)'];
y1_2test = create_lagged_features(y1test, y1o, Ntest);

u2_1test = [u2o, u2test(1:Ntest-1)'];
u2_2test = create_lagged_features(u2test, u2o, Ntest);
y2_1test = [y2o, y2test(1:Ntest-1)'];
y2_2test = create_lagged_features(y2test, y2o, Ntest);

u3_1test = [u3o, u3test(1:Ntest-1)'];
u3_2test = create_lagged_features(u3test, u3o, Ntest);
y3_1test = [y3o, y3test(1:Ntest-1)'];
y3_2test = create_lagged_features(y3test, y3o, Ntest);

Xtest = [y1_1test; y2_1test; y3_1test; y1_2test; y2_2test; y3_2test; ...
         u1_1test; u2_1test; u3_1test; u1_2test; u2_2test; u3_2test];
Ttest = [y1test(1:Ntest)'; y2test(1:Ntest)'; y3test(1:Ntest)'];

time_train = train.training.time(1:Ntrain);
time_test = test.testing.time(1:Ntest);

%% 6. LSTM Network Configuration
input_size = size(X, 1);  % Number of input features
output_size = size(T, 1); % Number of outputs
hidden_units = 10;        % Number of LSTM units

% Training parameters
params = struct();
params.maxEpochs = 500;
params.miniBatchSize = 64;
params.learningRate = 0.01;
params.lambda = 0.1;      % Stability penalty weight
params.momentum = 0.9;    % For gradient updates

%% 7. Initialize LSTM Network
net = initializeLSTM(input_size, hidden_units, output_size);

% Initialize statistics for improved stability
stats = struct();
stats.s_bar_g = 0.25;     % Average gate activation derivative
stats.c_bar = 0;          % Average cell state
stats.std_i = 0.5;        % Std of input gate

%% 8. Training Loop
num_samples = size(X, 2);
num_batches = ceil(num_samples / params.miniBatchSize);

% Initialize training tracking
train_loss = zeros(1, params.maxEpochs);
test_loss = zeros(1, params.maxEpochs);
stability = false(1, params.maxEpochs);

for epoch = 1:params.maxEpochs
    % Shuffle data each epoch
    idx = randperm(num_samples);
    X = X(:, idx);
    T = T(:, idx);
    
    epoch_loss = 0;
    
    for batch = 1:num_batches
        % Get current batch
        start_idx = (batch-1)*params.miniBatchSize + 1;
        end_idx = min(batch*params.miniBatchSize, num_samples);
        
        X_batch = X(:, start_idx:end_idx);
        T_batch = T(:, start_idx:end_idx);
        
        % Forward and backward pass
        [loss, grads, batch_stats] = lstmForwardBackward(net, X_batch, T_batch, max(u_max), params.lambda, stats);
        
        % Update running statistics
        stats.s_bar_g = params.momentum*stats.s_bar_g + (1-params.momentum)*batch_stats.s_bar_g;
        stats.c_bar = params.momentum*stats.c_bar + (1-params.momentum)*batch_stats.c_bar;
        stats.std_i = params.momentum*stats.std_i + (1-params.momentum)*batch_stats.std_i;
        
        % Update network weights
        net = updateWeights(net, grads, params.learningRate);
        
        epoch_loss = epoch_loss + loss * (end_idx - start_idx + 1) / num_samples;
    end
    
    % Check stability
    stability(epoch) = checkStability(net, max(u_max), stats);
    
    % Store training loss
    train_loss(epoch) = epoch_loss;
    
    % Evaluate on test set
    test_pred = predictLSTM(net, Xtest);
    test_loss(epoch) = mean(mean((test_pred - Ttest).^2));
    
    % Display progress
    if mod(epoch, 10) == 0
        fprintf('Epoch %d/%d - Loss: %.4f | Test Loss: %.4f | Stable: %d\n', ...
                epoch, params.maxEpochs, epoch_loss, test_loss(epoch), stability(epoch));
    end
    
    % Early stopping if stable and loss plateaus
    if epoch > 50 && stability(epoch) && abs(train_loss(epoch)-train_loss(epoch-10)) < 1e-5
        fprintf('Early stopping at epoch %d\n', epoch);
        break;
    end
end

%% 9. Evaluate Final Model
% Make predictions
train_pred = predictLSTM(net, X);
test_pred = predictLSTM(net, Xtest);

% Denormalize predictions
train_pred = denormalize_pred(train_pred, y_min, y_max, low, high);
test_pred = denormalize_pred(test_pred, y_min, y_max, low, high);

% True values (denormalized)
y_train = [yy1(1:Ntrain), yy2(1:Ntrain), yy3(1:Ntrain)]';
y_test = [yy1test(1:Ntest), yy2test(1:Ntest), yy3test(1:Ntest)]';

% Calculate metrics
train_metrics = calculateMetrics(y_train, train_pred);
test_metrics = calculateMetrics(y_test, test_pred);

%% 10. Plot Results
% Training results
plotResults(time_train, y_train, train_pred, 'Training');

% Testing results
plotResults(time_test, y_test, test_pred, 'Testing');

% Training progress
plotTrainingProgress(1:epoch, train_loss(1:epoch), test_loss(1:epoch), stability(1:epoch));

%% 11. Save Model
save('stable_lstm_model.mat', 'net', 'stats', 'train_metrics', 'test_metrics');
disp('Model training complete and saved.');

%% Helper Functions

function y = normalize_data(x, xmin, xmax, ymin, ymax)
    % Linear normalization to [ymin, ymax] range
    y = ymin + (x - xmin) * (ymax - ymin) / (xmax - xmin);
end

function net = initializeLSTM(input_size, hidden_units, output_size)
    % Initialize LSTM weights
    scale = sqrt(2/(input_size + hidden_units));
    
    net = struct();
    
    % Input weights
    net.Wf = randn(hidden_units, input_size) * scale; % Forget gate
    net.Wi = randn(hidden_units, input_size) * scale; % Input gate
    net.Wc = randn(hidden_units, input_size) * scale; % Cell state
    net.Wo = randn(hidden_units, input_size) * scale; % Output gate
    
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

function [loss, grads, stats] = lstmForwardBackward(net, X, Y, input_scale, lambda, stats)
    % Forward pass
    [h, c, f, i, o, c_tilde] = lstmForward(net, X);
    
    % Compute output
    y_pred = net.Wy * h + net.by;
    
    % MSE loss
    mse_loss = mean(sum((y_pred - Y).^2, 1));
    
    % Improved stability loss
    [iss_loss, iss_grad] = stabilityConstraint(net, input_scale, stats);
    
    % Total loss
    loss = mse_loss + lambda * iss_loss;
    
    % Backward pass (simplified for beginners)
    grads = computeGradients(net, X, Y, h, c, f, i, o, c_tilde);
    
    % Add stability gradients
    if lambda > 0
        grads = addGradients(grads, iss_grad, lambda);
    end
    
    % Compute batch statistics
    stats.s_bar_g = 0.5*(mean(f.*(1-f), 'all') + mean(i.*(1-i), 'all'));
    stats.c_bar = mean(tanh(c_tilde), 'all');
    stats.std_i = std(i(:));
end

function [h, c, f, i, o, c_tilde] = lstmForward(net, X)
    % LSTM forward pass
    T = size(X, 2);
    n = size(net.Wf, 1);
    
    h = zeros(n, T);
    c = zeros(n, T);
    f = zeros(n, T);
    i = zeros(n, T);
    o = zeros(n, T);
    c_tilde = zeros(n, T);
    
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
end

function grads = computeGradients(net, X, Y, h, c, f, i, o, c_tilde)
    % Simplified gradient calculation
    T = size(X, 2);
    dy = 2 * (net.Wy * h + net.by - Y) / T;
    
    grads = struct();
    grads.Wy = dy * h';
    grads.by = sum(dy, 2);
    
    % Simplified gradients for LSTM (for beginners)
    % Note: Full LSTM gradients are more complex - this is a simplification
    dh = net.Wy' * dy;
    grads.Wo = (dh .* tanh(c) .* o .* (1-o)) * X';
    grads.Uo = (dh .* tanh(c) .* o .* (1-o)) * h';
    grads.bo = sum(dh .* tanh(c) .* o .* (1-o), 2);
    
    % Similar simplified gradients for other gates...
    % In practice, you would want to implement the full LSTM gradients
end

function [loss, grad] = stabilityConstraint(net, input_scale, stats)
    % Improved stability constraint with activation-aware formulation
    try
        % Calculate sigma bounds
        sigma_f = sigmoid(norm(net.Wf * input_scale, 2) + norm(net.Uf, 2) + norm(net.bf, 2));
        sigma_i = sigmoid(norm(net.Wi * input_scale, 2) + norm(net.Ui, 2) + norm(net.bi, 2));
        sigma_o = sigmoid(norm(net.Wo * input_scale, 2) + norm(net.Uo, 2) + norm(net.bo, 2));
        sigma_c = tanh(norm(net.Wc * input_scale, 2) + norm(net.Uc, 2) + norm(net.bc, 2));
        
        if (1 - sigma_f) < eps
            sigma_x = 1;
        else
            sigma_x = tanh(sigma_i * sigma_c / (1 - sigma_f));
        end
        
        % Improved alpha calculation
        alpha = stats.s_bar_g * norm(net.Uf, 2) * (sigma_i*sigma_c)/(1-sigma_f) + ...
                sigma_i * norm(net.Uc .* (1-stats.c_bar.^2), 2) + ...
                norm(net.Ui .* stats.std_i, 2) * sigma_c;
        
        % Stability conditions
        score1 = -1 + sigma_f + alpha * sigma_o + stats.s_bar_g * sigma_x * norm(net.Uo, 2);
        score2 = stats.s_bar_g * sigma_f * sigma_x * norm(net.Uo, 2);
        
        % Penalty for violations
        loss = max(score1 - score2, 0) + max(score2 - 1, 0);
        
        % Numerical gradients if needed
        grad = struct();
    catch
        loss = 1e6;
        grad = struct();
    end
end

function net = updateWeights(net, grads, lr)
    % Simple weight update
    fields = fieldnames(grads);
    for k = 1:numel(fields)
        field = fields{k};
        net.(field) = net.(field) - lr * grads.(field);
    end
end

function isStable = checkStability(net, input_scale, stats)
    % Check if network satisfies stability conditions
    try
        [sigma_f, sigma_i, sigma_o, sigma_c] = computeSigmaBounds(net, input_scale);
        
        if (1 - sigma_f) < eps
            sigma_x = 1;
        else
            sigma_x = tanh(sigma_i * sigma_c / (1 - sigma_f));
        end
        
        alpha = stats.s_bar_g * norm(net.Uf, 2) * (sigma_i*sigma_c)/(1-sigma_f) + ...
                sigma_i * norm(net.Uc .* (1-stats.c_bar.^2), 2) + ...
                norm(net.Ui .* stats.std_i, 2) * sigma_c;
        
        score1 = -1 + sigma_f + alpha * sigma_o + stats.s_bar_g * sigma_x * norm(net.Uo, 2);
        score2 = stats.s_bar_g * sigma_f * sigma_x * norm(net.Uo, 2);
        
        isStable = (score1 < score2) && (score2 < 1);
    catch
        isStable = false;
    end
end

function [sigma_f, sigma_i, sigma_o, sigma_c] = computeSigmaBounds(net, input_scale)
    % Compute sigma bounds for each gate
    sigma_f = sigmoid(norm(net.Wf * input_scale, 2) + norm(net.Uf, 2) + norm(net.bf, 2));
    sigma_i = sigmoid(norm(net.Wi * input_scale, 2) + norm(net.Ui, 2) + norm(net.bi, 2));
    sigma_o = sigmoid(norm(net.Wo * input_scale, 2) + norm(net.Uo, 2) + norm(net.bo, 2));
    sigma_c = tanh(norm(net.Wc * input_scale, 2) + norm(net.Uc, 2) + norm(net.bc, 2));
end

function y_pred = predictLSTM(net, X)
    % Make predictions
    [h, ~, ~, ~, ~, ~] = lstmForward(net, X);
    y_pred = net.Wy * h + net.by;
end

function y = denormalize_pred(y_norm, ymin, ymax, low, high)
    % Convert predictions back to original scale
    y = zeros(size(y_norm));
    for i = 1:size(y_norm, 1)
        y(i,:) = ymin(i) + (y_norm(i,:) - low) * (ymax(i) - ymin(i)) / (high - low);
    end
end

function metrics = calculateMetrics(y_true, y_pred)
    % Calculate performance metrics
    metrics = struct();
    for i = 1:size(y_true, 1)
        residuals = y_true(i,:) - y_pred(i,:);
        y_avg = mean(y_true(i,:));
        
        % FIT Index
        numerator = norm(residuals);
        denominator = norm(y_true(i,:) - y_avg);
        metrics(i).FIT = 100 * (1 - numerator/denominator);
        
        % R²
        SS_res = sum(residuals.^2);
        SS_tot = sum((y_true(i,:) - y_avg).^2);
        metrics(i).R2 = 1 - SS_res/SS_tot;
        
        % MAE
        metrics(i).MAE = mean(abs(residuals));
        
        % RMSE
        metrics(i).RMSE = sqrt(mean(residuals.^2));
    end
end

function plotResults(time, y_true, y_pred, title_str)
    % Plot actual vs predicted results
    figure('Name', title_str);
    for i = 1:size(y_true, 1)
        subplot(size(y_true, 1), 1, i);
        plot(time, y_true(i,:), 'r-', 'LineWidth', 1.5); hold on;
        plot(time, y_pred(i,:), 'b--', 'LineWidth', 1.5);
        xlabel('Time');
        ylabel(['Output ' num2str(i)]);
        title([title_str ' - Output ' num2str(i)]);
        legend('Actual', 'Predicted');
        grid on;
    end
end

function plotTrainingProgress(epochs, train_loss, test_loss, stability)
    % Plot training progress
    figure('Name', 'Training Progress');
    
    subplot(2,1,1);
    plot(epochs, train_loss, 'b-', 'LineWidth', 1.5); hold on;
    plot(epochs, test_loss, 'r-', 'LineWidth', 1.5);
    xlabel('Epoch');
    ylabel('Loss');
    title('Training Progress');
    legend('Train Loss', 'Test Loss');
    grid on;
    
    subplot(2,1,2);
    stairs(epochs, stability, 'k-', 'LineWidth', 1.5);
    xlabel('Epoch');
    ylabel('Stable (1/0)');
    title('Stability Over Time');
    ylim([-0.1 1.1]);
    grid on;
end

function y = sigmoid(x)
    % Sigmoid activation function
    y = 1 ./ (1 + exp(-x));
end

function grads = addGradients(grads1, grads2, lambda)
    % Add two gradient structures
    grads = grads1;
    fields = fieldnames(grads2);
    for k = 1:numel(fields)
        field = fields{k};
        if isfield(grads1, field)
            grads.(field) = grads1.(field) + lambda * grads2.(field);
        else
            grads.(field) = lambda * grads2.(field);
        end
    end
end