%% Stable LSTM Inverse Model with Training Monitoring
% Clear workspace and command window
clear all;
clc;
close all;

%% 1. Load and Prepare Data
fprintf('Loading data...\n');
load('train_data.mat');
load('test_data.mat');

% Extract training signals
yy1 = train.training.signals(1).values; % Output 1
yy2 = train.training.signals(3).values; % Output 2
yy3 = train.training.signals(5).values; % Output 3

uu1 = train.training.signals(2).values; % Input 1
uu2 = train.training.signals(4).values; % Input 2
uu3 = train.training.signals(6).values; % Input 3

% Extract test signals
yy1test = test.testing.signals(1).values;
yy2test = test.testing.signals(3).values;
yy3test = test.testing.signals(5).values;

uu1test = test.testing.signals(2).values;
uu2test = test.testing.signals(4).values;
uu3test = test.testing.signals(6).values;

%% 2. Data Normalization (-1 to 1 range)
fprintf('Normalizing data...\n');
low = -1; high = 1; % Normalization range

% Training data min/max
u1_min = min(uu1); u1_max = max(uu1);
u2_min = min(uu2); u2_max = max(uu2);
u3_min = min(uu3); u3_max = max(uu3);

y1_min = min(yy1); y1_max = max(yy1);
y2_min = min(yy2); y2_max = max(yy2);
y3_min = min(yy3); y3_max = max(yy3);

% Normalize training data
u1 = normalize(uu1, u1_min, u1_max, low, high);
u2 = normalize(uu2, u2_min, u2_max, low, high);
u3 = normalize(uu3, u3_min, u3_max, low, high);

y1 = normalize(yy1, y1_min, y1_max, low, high);
y2 = normalize(yy2, y2_min, y2_max, low, high);
y3 = normalize(yy3, y3_min, y3_max, low, high);

% Normalize test data (using training min/max)
u1test = normalize(uu1test, u1_min, u1_max, low, high);
u2test = normalize(uu2test, u2_min, u2_max, low, high);
u3test = normalize(uu3test, u3_min, u3_max, low, high);

y1test = normalize(yy1test, y1_min, y1_max, low, high);
y2test = normalize(yy2test, y2_min, y2_max, low, high);
y3test = normalize(yy3test, y3_min, y3_max, low, high);

%% 3. Prepare Time-Series Data for LSTM
fprintf('Preparing time-series data...\n');
Ntrain = length(u1);
Ntest = length(u1test);

% Steady-state values (normalized)
yo = [14.29; 13.51; 16.06];
uo = [100; 0.4; 0.2];

y1o = normalize(yo(1), y1_min, y1_max, low, high);
y2o = normalize(yo(2), y2_min, y2_max, low, high);
y3o = normalize(yo(3), y3_min, y3_max, low, high);

u1o = normalize(uo(1), u1_min, u1_max, low, high);
u2o = normalize(uo(2), u2_min, u2_max, low, high);
u3o = normalize(uo(3), u3_min, u3_max, low, high);

% Create time-lagged features for training data
% Current outputs
y1_k = y1(1:Ntrain-1)';
y2_k = y2(1:Ntrain-1)';
y3_k = y3(1:Ntrain-1)';

% Past outputs (k-1)
y1_km1 = [y1o, y1(1:Ntrain-2)'];
y2_km1 = [y2o, y2(1:Ntrain-2)'];
y3_km1 = [y3o, y3(1:Ntrain-2)'];

% Past outputs (k-2)
y1_km2 = [y1o, y1o, y1(1:Ntrain-3)'];
y2_km2 = [y2o, y2o, y2(1:Ntrain-3)'];
y3_km2 = [y3o, y3o, y3(1:Ntrain-3)'];

% Future outputs (k+1)
y1_kp1 = y1(2:Ntrain)';
y2_kp1 = y2(2:Ntrain)';
y3_kp1 = y3(2:Ntrain)';

% Past inputs (k-1)
u1_km1 = [u1o, u1(1:Ntrain-2)'];
u2_km1 = [u2o, u2(1:Ntrain-2)'];
u3_km1 = [u3o, u3(1:Ntrain-2)'];

% Past inputs (k-2)
u1_km2 = [u1o, u1o, u1(1:Ntrain-3)'];
u2_km2 = [u2o, u2o, u2(1:Ntrain-3)'];
u3_km2 = [u3o, u3o, u3(1:Ntrain-3)'];

% Current inputs (targets)
u1_k = u1(1:Ntrain-1)';
u2_k = u2(1:Ntrain-1)';
u3_k = u3(1:Ntrain-1)';

% Create input (X) and target (T) matrices for training
X = [y1_kp1; y2_kp1; y3_kp1;  % Future outputs (k+1)
     y1_k; y2_k; y3_k;        % Current outputs (k)
     y1_km1; y2_km1; y3_km1;  % Past outputs (k-1)
     y1_km2; y2_km2; y3_km2;  % Past outputs (k-2)
     u1_km1; u2_km1; u3_km1;  % Past inputs (k-1)
     u1_km2; u2_km2; u3_km2]; % Past inputs (k-2)

T = [u1_k; u2_k; u3_k];  % Current inputs to predict

% Create test data (same structure)
y1_k_test = y1test(1:Ntest-1)';
y2_k_test = y2test(1:Ntest-1)';
y3_k_test = y3test(1:Ntest-1)';

y1_km1_test = [y1o, y1test(1:Ntest-2)'];
y2_km1_test = [y2o, y2test(1:Ntest-2)'];
y3_km1_test = [y3o, y3test(1:Ntest-2)'];

y1_km2_test = [y1o, y1o, y1test(1:Ntest-3)'];
y2_km2_test = [y2o, y2o, y2test(1:Ntest-3)'];
y3_km2_test = [y3o, y3o, y3test(1:Ntest-3)'];

y1_kp1_test = y1test(2:Ntest)';
y2_kp1_test = y2test(2:Ntest)';
y3_kp1_test = y3test(2:Ntest)';

u1_km1_test = [u1o, u1test(1:Ntest-2)'];
u2_km1_test = [u2o, u2test(1:Ntest-2)'];
u3_km1_test = [u3o, u3test(1:Ntest-2)'];

u1_km2_test = [u1o, u1o, u1test(1:Ntest-3)'];
u2_km2_test = [u2o, u2o, u2test(1:Ntest-3)'];
u3_km2_test = [u3o, u3o, u3test(1:Ntest-3)'];

u1_k_test = u1test(1:Ntest-1)';
u2_k_test = u2test(1:Ntest-1)';
u3_k_test = u3test(1:Ntest-1)';

Xtest = [y1_kp1_test; y2_kp1_test; y3_kp1_test;
         y1_k_test; y2_k_test; y3_k_test;
         y1_km1_test; y2_km1_test; y3_km1_test;
         y1_km2_test; y2_km2_test; y3_km2_test;
         u1_km1_test; u2_km1_test; u3_km1_test;
         u1_km2_test; u2_km2_test; u3_km2_test];

Ttest = [u1_k_test; u2_k_test; u3_k_test];

%% 4. Initialize LSTM Network
fprintf('Initializing LSTM network...\n');
input_size = size(X, 1);  % Number of input features
output_size = size(T, 1); % Number of outputs
hidden_units = 20;        % Number of LSTM units

% Initialize network weights
net = struct();

% Xavier/Glorot initialization
scale = sqrt(2/(input_size + hidden_units));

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

%% 5. Training Parameters
options = struct();
options.maxEpochs = 500;       % Maximum training epochs
options.miniBatchSize = 64;    % Batch size
options.learningRate = 0.001;  % Learning rate
options.lambda = 0.01;         % Stability penalty weight
options.patience = 20;         % Early stopping patience
options.stabilityThreshold = 0.9; % Stability margin
options.gradClipThreshold = 1.0; % Gradient clipping threshold [ADDED THIS LINE]

%% 6. Train the LSTM Network
fprintf('Starting training...\n\n');
num_samples = size(X, 2);
num_batches = ceil(num_samples / options.miniBatchSize);

% Initialize training tracking
train_loss_history = zeros(1, options.maxEpochs);
test_loss_history = zeros(1, options.maxEpochs);
stability_history = false(1, options.maxEpochs);
spectral_radius_history = zeros(1, options.maxEpochs);
fit_history = zeros(3, options.maxEpochs);
r2_history = zeros(3, options.maxEpochs);

best_loss = inf;
patience_counter = 0;
best_net = net;

for epoch = 1:options.maxEpochs
    % Shuffle data each epoch
    idx = randperm(num_samples);
    X = X(:, idx);
    T = T(:, idx);
    
    epoch_loss = 0;
    
    % Mini-batch training
    for batch = 1:num_batches
        % Get current batch
        start_idx = (batch-1)*options.miniBatchSize + 1;
        end_idx = min(batch*options.miniBatchSize, num_samples);
        X_batch = X(:, start_idx:end_idx);
        T_batch = T(:, start_idx:end_idx);
        
        % Forward pass
        [outputs, cache] = lstmForward(net, X_batch);
        
        % Compute loss (MSE + stability penalty)
        [loss, dy] = computeLoss(outputs, T_batch, net, options.lambda, high);
        
        % Backward pass
        grads = lstmBackward(net, dy, cache, options);
        
        % Gradient clipping
        grads = clipGradients(grads, options.gradClipThreshold);
        
        % Update parameters with stability projection
        net = updateWeights(net, grads, options.learningRate, high, options.stabilityThreshold);
        
        epoch_loss = epoch_loss + loss;
    end
    
    % Store training loss
    train_loss_history(epoch) = epoch_loss / num_batches;
    
    % Evaluate on test set
    test_outputs = predictLSTM(net, Xtest);
    test_loss = computeMSE(test_outputs, Ttest);
    test_loss_history(epoch) = test_loss;
    
    % Calculate metrics
    [current_fit, current_r2] = calculateAllMetrics(test_outputs, Ttest);
    fit_history(:, epoch) = current_fit;
    r2_history(:, epoch) = current_r2;
    
    % Calculate stability and spectral radius
    isStable = checkLSTMStability(net, high, options.stabilityThreshold);
    stability_history(epoch) = isStable;
    spectral_radius = calculateSpectralRadius(net);
    spectral_radius_history(epoch) = spectral_radius;
    
    % Early stopping check
    current_loss = test_loss_history(epoch);
    if current_loss < best_loss
        best_loss = current_loss;
        best_net = net;
        patience_counter = 0;
    else
        patience_counter = patience_counter + 1;
        if patience_counter >= options.patience
            fprintf('Early stopping at epoch %d\n', epoch);
            break;
        end
    end
    
    % Display detailed epoch information
    fprintf('Epoch %d/%d - Loss: %.4f | Test MSE: %.4f | FIT: [%.2f, %.2f, %.2f] | R²: [%.4f, %.4f, %.4f] | Stable: %d | Spectral Radius: %.4f\n', ...
            epoch, options.maxEpochs, ...
            train_loss_history(epoch), ...
            test_loss_history(epoch), ...
            current_fit(1), current_fit(2), current_fit(3), ...
            current_r2(1), current_r2(2), current_r2(3), ...
            isStable, ...
            spectral_radius);
end

% Return best network
net = best_net;
fprintf('\nTraining complete!\n');

%% 7. Evaluate on Training Data
fprintf('\nEvaluating on training data...\n');
train_pred = predictLSTM(net, X);

% Unnormalize predictions
train_pred_u1 = denormalize(train_pred(1,:), low, high, u1_min, u1_max);
train_pred_u2 = denormalize(train_pred(2,:), low, high, u2_min, u2_max);
train_pred_u3 = denormalize(train_pred(3,:), low, high, u3_min, u3_max);

% Calculate metrics
metrics_u1 = computeMetrics(uu1(1:Ntrain-1), train_pred_u1);
metrics_u2 = computeMetrics(uu2(1:Ntrain-1), train_pred_u2);
metrics_u3 = computeMetrics(uu3(1:Ntrain-1), train_pred_u3);

% Display results
fprintf('\nTraining Performance:\n');
fprintf('Input 1 - FIT: %.2f, R²: %.4f, MAE: %.4f, RMSE: %.4f\n', ...
        metrics_u1.FIT, metrics_u1.R2, metrics_u1.MAE, metrics_u1.RMSE);
fprintf('Input 2 - FIT: %.2f, R²: %.4f, MAE: %.4f, RMSE: %.4f\n', ...
        metrics_u2.FIT, metrics_u2.R2, metrics_u2.MAE, metrics_u2.RMSE);
fprintf('Input 3 - FIT: %.2f, R²: %.4f, MAE: %.4f, RMSE: %.4f\n', ...
        metrics_u3.FIT, metrics_u3.R2, metrics_u3.MAE, metrics_u3.RMSE);

%% 8. Plot Results
fprintf('\nGenerating plots...\n');
time_train = train.training.time(1:Ntrain-1);

figure('Name', 'Training Results', 'Position', [100 100 900 600]);
subplot(3,1,1);
plot(time_train, uu1(1:Ntrain-1), 'b', 'LineWidth', 1.5); hold on;
plot(time_train, train_pred_u1, 'r--', 'LineWidth', 1);
title('Input 1 Prediction'); xlabel('Time'); ylabel('Value');
legend('Actual', 'Predicted', 'Location', 'best');
grid on;

subplot(3,1,2);
plot(time_train, uu2(1:Ntrain-1), 'b', 'LineWidth', 1.5); hold on;
plot(time_train, train_pred_u2, 'r--', 'LineWidth', 1);
title('Input 2 Prediction'); xlabel('Time'); ylabel('Value');
grid on;

subplot(3,1,3);
plot(time_train, uu3(1:Ntrain-1), 'b', 'LineWidth', 1.5); hold on;
plot(time_train, train_pred_u3, 'r--', 'LineWidth', 1);
title('Input 3 Prediction'); xlabel('Time'); ylabel('Value');
grid on;

% Plot training loss
figure('Name', 'Training Progress');
plot(1:epoch, train_loss_history(1:epoch), 'LineWidth', 1.5);
title('Training Loss'); xlabel('Epoch'); ylabel('Loss');
grid on;

% Plot spectral radius
figure('Name', 'Spectral Radius');
plot(1:epoch, spectral_radius_history(1:epoch), 'LineWidth', 1.5);
title('Spectral Radius of Recurrent Weights');
xlabel('Epoch'); ylabel('Spectral Radius');
grid on;

%% 9. Save the Model
fprintf('\nSaving model...\n');
save('stable_lstm_model.mat', 'net', 'u1_min', 'u1_max', 'u2_min', 'u2_max', 'u3_min', 'u3_max', ...
     'y1_min', 'y1_max', 'y2_min', 'y2_max', 'y3_min', 'y3_max', 'low', 'high');

fprintf('\nAll done! Model saved as stable_lstm_model.mat\n');

%% Helper Functions [REST OF THE HELPER FUNCTIONS REMAIN THE SAME AS BEFORE]

function y_norm = normalize(y, ymin, ymax, low, high)
    % Normalize data to [low, high] range
    y_norm = low + (y - ymin) * (high - low) / (ymax - ymin);
    y_norm = max(min(y_norm, high), low); % Clip to bounds
end

function y = denormalize(y_norm, low, high, ymin, ymax)
    % Denormalize data from [low, high] to original range
    y = ymin + (y_norm - low) * (ymax - ymin) / (high - low);
end

function [outputs, cache] = lstmForward(net, X)
    % LSTM forward pass
    hidden_size = size(net.Wf, 1);
    seq_length = size(X, 2);
    
    % Initialize states
    h_prev = zeros(hidden_size, 1);
    c_prev = zeros(hidden_size, 1);
    
    outputs = zeros(size(net.Wy, 1), seq_length);
    cache = cell(1, seq_length);
    
    for t = 1:seq_length
        % LSTM gates
        ft = sigmoid(net.Wf * X(:, t) + net.Uf * h_prev + net.bf);
        it = sigmoid(net.Wi * X(:, t) + net.Ui * h_prev + net.bi);
        ot = sigmoid(net.Wo * X(:, t) + net.Uo * h_prev + net.bo);
        ct_tilde = tanh(net.Wc * X(:, t) + net.Uc * h_prev + net.bc);
        
        % Cell state
        ct = ft .* c_prev + it .* ct_tilde;
        
        % Hidden state
        ht = ot .* tanh(ct);
        
        % Output
        outputs(:, t) = net.Wy * ht + net.by;
        
        % Store for backward pass
        cache{t} = struct('ft', ft, 'it', it, 'ot', ot, 'ct_tilde', ct_tilde, ...
                         'ct', ct, 'ht', ht, 'c_prev', c_prev, 'h_prev', h_prev, 'Xt', X(:, t));
        
        % Update for next time step
        h_prev = ht;
        c_prev = ct;
    end
end

function [loss, dy] = computeLoss(outputs, targets, net, lambda, input_scale)
    % Compute MSE loss with stability penalty
    error = outputs - targets;
    mse_loss = 0.5 * mean(sum(error.^2, 1));
    
    % Stability penalty
    [iss_penalty, ~] = checkStability(net, input_scale);
    
    % Total loss
    loss = mse_loss + lambda * iss_penalty;
    
    % Gradient of loss w.r.t. outputs
    dy = error / size(outputs, 2);
end

function grads = lstmBackward(net, dy, cache, options)
    % LSTM backward pass
    hidden_size = size(net.Wf, 1);
    seq_length = length(cache);
    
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
    
    % Initialize hidden and cell gradients
    dh_next = zeros(hidden_size, 1);
    dc_next = zeros(hidden_size, 1);
    
    % Backpropagate through time
    for t = seq_length:-1:1
        data = cache{t};
        
        % Output layer gradients
        dWy = dy(:, t) * data.ht';
        dby = dy(:, t);
        dh = net.Wy' * dy(:, t) + dh_next;
        
        % LSTM gradients
        do = dh .* tanh(data.ct) .* data.ot .* (1 - data.ot);
        dc = dh .* data.ot .* (1 - tanh(data.ct).^2) + dc_next;
        di = dc .* data.ct_tilde .* data.it .* (1 - data.it);
        df = dc .* data.c_prev .* data.ft .* (1 - data.ft);
        dc_tilde = dc .* data.it .* (1 - data.ct_tilde.^2);
        
        % Input gradients
        dXf = net.Wf' * df;
        dXi = net.Wi' * di;
        dXc = net.Wc' * dc_tilde;
        dXo = net.Wo' * do;
        
        % Recurrent gradients
        dUf = df * data.h_prev';
        dUi = di * data.h_prev';
        dUc = dc_tilde * data.h_prev';
        dUo = do * data.h_prev';
        
        % Weight gradients
        grads.Wf = grads.Wf + df * data.Xt';
        grads.Wi = grads.Wi + di * data.Xt';
        grads.Wc = grads.Wc + dc_tilde * data.Xt';
        grads.Wo = grads.Wo + do * data.Xt';
        
        grads.Uf = grads.Uf + dUf;
        grads.Ui = grads.Ui + dUi;
        grads.Uc = grads.Uc + dUc;
        grads.Uo = grads.Uo + dUo;
        
        % Bias gradients
        grads.bf = grads.bf + sum(df, 2);
        grads.bi = grads.bi + sum(di, 2);
        grads.bc = grads.bc + sum(dc_tilde, 2);
        grads.bo = grads.bo + sum(do, 2);
        
        % Output layer gradients
        grads.Wy = grads.Wy + dWy;
        grads.by = grads.by + sum(dby, 2);
        
        % Update hidden and cell gradients
        dh_next = net.Uf' * df + net.Ui' * di + net.Uc' * dc_tilde + net.Uo' * do;
        dc_next = dc .* data.ft;
    end
    
    % Add L2 regularization
    fields = fieldnames(grads);
    for i = 1:length(fields)
        field = fields{i};
        if startsWith(field, 'W') || startsWith(field, 'U')
            grads.(field) = grads.(field) + net.(field) * options.lambda;
        end
    end
end

function grads = clipGradients(grads, threshold)
    % Clip gradients to prevent exploding gradients
    fields = fieldnames(grads);
    for i = 1:length(fields)
        field = fields{i};
        grad_norm = norm(grads.(field)(:));
        if grad_norm > threshold
            grads.(field) = grads.(field) * (threshold/grad_norm);
        end
    end
end

function net = updateWeights(net, grads, lr, input_scale, threshold)
    % Update weights with stability projection
    fields = fieldnames(grads);
    for i = 1:length(fields)
        field = fields{i};
        net.(field) = net.(field) - lr * grads.(field);
    end
    
    % Check stability and project if needed
    if ~checkLSTMStability(net, input_scale, threshold)
        % Simple projection: scale weights down
        scale = 0.95; % Conservative scaling factor
        
        net.Wf = net.Wf * scale;
        net.Wi = net.Wi * scale;
        net.Wc = net.Wc * scale;
        net.Wo = net.Wo * scale;
        
        net.Uf = net.Uf * scale;
        net.Ui = net.Ui * scale;
        net.Uc = net.Uc * scale;
        net.Uo = net.Uo * scale;
    end
end

function [penalty, isStable] = checkStability(net, input_scale, threshold)
    % Check δISS stability conditions
    penalty = 0;
    isStable = false;
    
    try
        % Calculate gate activations
        sigma_f = sigmoid(norm([net.Wf * input_scale, net.Uf, net.bf], 'fro'));
        sigma_i = sigmoid(norm([net.Wi * input_scale, net.Ui, net.bi], 'fro'));
        sigma_o = sigmoid(norm([net.Wo * input_scale, net.Uo, net.bo], 'fro'));
        sigma_c = tanh(norm([net.Wc * input_scale, net.Uc, net.bc], 'fro'));
        
        % Intermediate terms
        if (1 - sigma_f) < eps
            sigma_x = 1;
        else
            sigma_x = tanh(sigma_i * sigma_c / (1 - sigma_f));
        end
        
        % Calculate alpha term
        term1 = 0.25 * norm(net.Uf, 'fro') * sigma_i * sigma_c;
        term2 = sigma_i * norm(net.Uc, 'fro');
        term3 = 0.25 * norm(net.Ui, 'fro') * sigma_c;
        
        if (1 - sigma_f) < eps
            alpha = term2 + term3;
        else
            alpha = term1/(1 - sigma_f) + term2 + term3;
        end
        
        % Stability conditions
        score1 = -1 + sigma_f + alpha * sigma_o + 0.25 * sigma_x * norm(net.Uo, 'fro');
        score2 = 0.25 * sigma_f * sigma_x * norm(net.Uo, 'fro');
        
        % Check conditions with threshold margin
        isStable = (score1 < score2 * threshold) && (score2 < threshold);
        
        % Calculate penalty if unstable
        if ~isStable
            penalty = max(score1 - score2, 0) + max(score2 - threshold, 0);
        end
    catch
        penalty = 1e6; % Large penalty if calculation fails
        isStable = false;
    end
end

function isStable = checkLSTMStability(net, input_scale, threshold)
    % Wrapper for checkStability that only returns stability flag
    [~, isStable] = checkStability(net, input_scale, threshold);
end

function radius = calculateSpectralRadius(net)
    % Calculate spectral radius of the combined recurrent weights
    % Create the combined recurrent weight matrix
    W_rec = [net.Uf; net.Ui; net.Uc; net.Uo];
    
    % Calculate eigenvalues
    e = eig(W_rec);
    
    % Spectral radius is the maximum absolute eigenvalue
    radius = max(abs(e));
end

function predictions = predictLSTM(net, X)
    % Make predictions with trained LSTM
    hidden_size = size(net.Wf, 1);
    seq_length = size(X, 2);
    
    % Initialize states
    h_prev = zeros(hidden_size, 1);
    c_prev = zeros(hidden_size, 1);
    
    predictions = zeros(size(net.Wy, 1), seq_length);
    
    for t = 1:seq_length
        % LSTM gates
        ft = sigmoid(net.Wf * X(:, t) + net.Uf * h_prev + net.bf);
        it = sigmoid(net.Wi * X(:, t) + net.Ui * h_prev + net.bi);
        ot = sigmoid(net.Wo * X(:, t) + net.Uo * h_prev + net.bo);
        ct_tilde = tanh(net.Wc * X(:, t) + net.Uc * h_prev + net.bc);
        
        % Cell state
        ct = ft .* c_prev + it .* ct_tilde;
        
        % Hidden state
        ht = ot .* tanh(ct);
        
        % Output
        predictions(:, t) = net.Wy * ht + net.by;
        
        % Update for next time step
        h_prev = ht;
        c_prev = ct;
    end
end

function [fit_values, r2_values] = calculateAllMetrics(predictions, targets)
    % Calculate FIT and R² for all three outputs
    fit_values = zeros(3, 1);
    r2_values = zeros(3, 1);
    
    for i = 1:3
        y_true = targets(i, :)';
        y_pred = predictions(i, :)';
        valid_idx = ~isnan(y_true) & ~isnan(y_pred);
        y_true = y_true(valid_idx);
        y_pred = y_pred(valid_idx);
        
        % Calculate FIT
        residuals = y_true - y_pred;
        y_mean = mean(y_true);
        fit_values(i) = 100 * (1 - norm(residuals)/norm(y_true - y_mean));
        
        % Calculate R²
        SS_res = sum(residuals.^2);
        SS_tot = sum((y_true - y_mean).^2);
        if SS_tot > 0
            r2_values(i) = 1 - (SS_res/SS_tot);
        else
            r2_values(i) = NaN;
        end
    end
end

function mse = computeMSE(predictions, targets)
    % Calculate mean squared error
    error = predictions - targets;
    mse = mean(error(:).^2);
end

function metrics = computeMetrics(y_true, y_pred)
    % Calculate performance metrics
    y_true = y_true(:);
    y_pred = y_pred(:);
    
    % Remove NaN values
    valid_idx = ~isnan(y_true) & ~isnan(y_pred);
    y_true = y_true(valid_idx);
    y_pred = y_pred(valid_idx);
    
    % Calculate metrics
    residuals = y_true - y_pred;
    y_mean = mean(y_true);
    
    % FIT index (percentage)
    if norm(y_true - y_mean) > 0
        metrics.FIT = 100 * (1 - norm(residuals)/norm(y_true - y_mean));
    else
        metrics.FIT = NaN;
    end
    
    % R-squared
    SS_res = sum(residuals.^2);
    SS_tot = sum((y_true - y_mean).^2);
    if SS_tot > 0
        metrics.R2 = 1 - (SS_res/SS_tot);
    else
        metrics.R2 = NaN;
    end
    
    % Mean Absolute Error
    metrics.MAE = mean(abs(residuals));
    
    % Root Mean Squared Error
    metrics.RMSE = sqrt(mean(residuals.^2));
end

function y = sigmoid(x)
    % Sigmoid activation function
    y = 1./(1 + exp(-x));
end