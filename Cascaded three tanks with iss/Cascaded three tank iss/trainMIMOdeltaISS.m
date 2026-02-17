% MIMO_LSTM_Complete.m
% Complete MIMO LSTM implementation with specified data preprocessing
% 3 inputs, 3 outputs system with stability constraints

clear all; clc;

%% Load and Prepare Data
load train_data;
load test_data;

% Extract training data
yy1 = train.training.signals(1).values;
yy2 = train.training.signals(3).values;
yy3 = train.training.signals(5).values;

uu1 = train.training.signals(2).values;
uu2 = train.training.signals(4).values;
uu3 = train.training.signals(6).values;

% Extract test data
yy1test = test.testing.signals(1).values;
yy2test = test.testing.signals(3).values;
yy3test = test.testing.signals(5).values;

uu1test = test.testing.signals(2).values;
uu2test = test.testing.signals(4).values;
uu3test = test.testing.signals(6).values;

%% Calculate min/max for scaling
u1_min = min(uu1); u2_min = min(uu2); u3_min = min(uu3);
u1_max = max(uu1); u2_max = max(uu2); u3_max = max(uu3);

y1_min = min(yy1); y2_min = min(yy2); y3_min = min(yy3);
y1_max = max(yy1); y2_max = max(yy2); y3_max = max(yy3);

%% Scale data to [-1, 1] range
low = -1; high = 1;

% Training data scaling
u1 = linear_interpolation(uu1, u1_min, u1_max, low, high);
u2 = linear_interpolation(uu2, u2_min, u2_max, low, high);
u3 = linear_interpolation(uu3, u3_min, u3_max, low, high);

y1 = linear_interpolation(yy1, y1_min, y1_max, low, high);
y2 = linear_interpolation(yy2, y2_min, y2_max, low, high);
y3 = linear_interpolation(yy3, y3_min, y3_max, low, high);

% Test data scaling
u1test = linear_interpolation(uu1test, min(uu1test), max(uu1test), low, high);
u2test = linear_interpolation(uu2test, min(uu2test), max(uu2test), low, high);
u3test = linear_interpolation(uu3test, min(uu3test), max(uu3test), low, high);

y1test = linear_interpolation(yy1test, min(yy1test), max(yy1test), low, high);
y2test = linear_interpolation(yy2test, min(yy2test), max(yy2test), low, high);
y3test = linear_interpolation(yy3test, min(yy3test), max(yy3test), low, high);

%% Get dataset sizes
Ntrain = length(u1);
Ntest = length(u1test);

%% Define operating points
yo = [14.29; 13.51; 16.06];
uo = [100; 0.4; 0.2]; 

% Scale operating points
u1o = linear_interpolation(uo(1), u1_min, u1_max, low, high);
u2o = linear_interpolation(uo(2), u2_min, u2_max, low, high);
u3o = linear_interpolation(uo(3), u3_min, u3_max, low, high);

y1o = linear_interpolation(yo(1), y1_min, y1_max, low, high);
y2o = linear_interpolation(yo(2), y2_min, y2_max, low, high);
y3o = linear_interpolation(yo(3), y3_min, y3_max, low, high);

%% Create regressed inputs and outputs
% For output 1
u1_2 = [u1o, u1o, u1(1:Ntrain-2)'];  
u1_1 = [u1o, u1(1:Ntrain-1)'];
y1_2 = [y1o, y1o, y1(1:Ntrain-2)'];
y1_1 = [y1o, y1(1:Ntrain-1)'];

% For output 2
u2_2 = [u2o, u2o, u2(1:Ntrain-2)'];  
u2_1 = [u2o, u2(1:Ntrain-1)'];
y2_2 = [y2o, y2o, y2(1:Ntrain-2)'];
y2_1 = [y2o, y2(1:Ntrain-1)'];

% For output 3
u3_2 = [u3o, u3o, u3(1:Ntrain-2)'];  
u3_1 = [u3o, u3(1:Ntrain-1)'];
y3_2 = [y3o, y3o, y3(1:Ntrain-2)'];
y3_1 = [y3o, y3(1:Ntrain-1)'];

%% Create input/output matrices for training
X = [y1_1; y2_1; y3_1; y1_2; y2_2; y3_2; u1_1; u2_1; u3_1; u1_2; u2_2; u3_2];
T = [y1(1:Ntrain)'; y2(1:Ntrain)'; y3(1:Ntrain)'];

%% Create test data regressors
% For output 1
u1_2test = [u1o, u1o, u1test(1:Ntest-2)'];  
u1_1test = [u1o, u1test(1:Ntest-1)'];
y1_2test = [y1o, y1o, y1test(1:Ntest-2)'];
y1_1test = [y1o, y1test(1:Ntest-1)'];

% For output 2
u2_2test = [u2o, u2o, u2test(1:Ntest-2)'];  
u2_1test = [u2o, u2test(1:Ntest-1)'];
y2_2test = [y2o, y2o, y2test(1:Ntest-2)'];
y2_1test = [y2o, y2test(1:Ntest-1)'];

% For output 3
u3_2test = [u3o, u3o, u3test(1:Ntest-2)'];  
u3_1test = [u3o, u3test(1:Ntest-1)'];
y3_2test = [y3o, y3o, y3test(1:Ntest-2)'];
y3_1test = [y3o, y3test(1:Ntest-1)'];

%% Create input/output matrices for testing
X_test = [y1_1test; y2_1test; y3_1test; y1_2test; y2_2test; y3_2test; ...
          u1_1test; u2_1test; u3_1test; u1_2test; u2_2test; u3_2test];
Y_test = [y1test(1:Ntest)'; y2test(1:Ntest)'; y3test(1:Ntest)'];

%% Training Parameters
options = struct();
options.maxEpochs = 10;
options.miniBatchSize = 64;
options.learningRate = 0.001;
options.lambda = 0.01; % Stability penalty weight
num_hidden_units = 20;

%% Initialize Network
net = initializeMIMOLSTM(size(X,1), num_hidden_units, size(T,1));

%% Training Loop
num_samples = size(X, 2);
num_batches = ceil(num_samples / options.miniBatchSize);

train_loss_history = zeros(1, options.maxEpochs);
test_loss_history = zeros(1, options.maxEpochs);
fit_history = zeros(size(T,1), options.maxEpochs);
r2_history = zeros(size(T,1), options.maxEpochs);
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
        [loss, grads, ~] = lstmForwardBackward(net, X_batch, T_batch, max([u1_max, u2_max, u3_max]), options.lambda);
        epoch_loss = epoch_loss + loss * (end_idx - start_idx + 1) / num_samples;
        
        % Update weights with stability projection
        net = updateWeightsWithStability(net, grads, options.learningRate, max([u1_max, u2_max, u3_max]));
    end
    
    % Check and record stability
    isStable = checkStability(net, max([u1_max, u2_max, u3_max]));
    stability_history(epoch) = isStable;
    
    % Store training loss
    train_loss_history(epoch) = epoch_loss;
    
    % Calculate test metrics
    test_pred_scaled = predictStableLSTM(net, X_test);
    
    % Unscale predictions
    test_pred = zeros(size(test_pred_scaled));
    test_pred(1,:) = y1_min + (test_pred_scaled(1,:) - (-1)) * (y1_max - y1_min)/2;
    test_pred(2,:) = y2_min + (test_pred_scaled(2,:) - (-1)) * (y2_max - y2_min)/2;
    test_pred(3,:) = y3_min + (test_pred_scaled(3,:) - (-1)) * (y3_max - y3_min)/2;
    
    % Compute metrics for each output
    for i = 1:size(T,1)
        metrics_test = computeMetrics(Y_test(i,:)', test_pred(i,:)');
        fit_history(i, epoch) = metrics_test.FIT;
        r2_history(i, epoch) = metrics_test.R2;
    end
    
    % Store test loss
    test_loss_history(epoch) = mean(mean((test_pred_scaled - Y_test).^2));
    
    % Display progress
    if mod(epoch, 1) == 0 || epoch == 1
        fprintf('Epoch %d/%d - Loss: %.4f | Test MSE: %.4f | ', ...
                epoch, options.maxEpochs, epoch_loss, test_loss_history(epoch));
        fprintf('FIT: [%.2f, %.2f, %.2f] | ', fit_history(1, epoch), fit_history(2, epoch), fit_history(3, epoch));
        fprintf('R²: [%.4f, %.4f, %.4f] | Stable: %d\n', ...
                r2_history(1, epoch), r2_history(2, epoch), r2_history(3, epoch), isStable);
    end
    
    % Early stopping if stable and loss plateaus
    if epoch > 10 && isStable && abs(train_loss_history(epoch)-train_loss_history(epoch-10)) < 1e-5
        fprintf('Early stopping at epoch %d\n', epoch);
        break;
    end
end

%% Final Evaluation
train_pred_scaled = predictStableLSTM(net, X);
test_pred_scaled = predictStableLSTM(net, X_test);

% Unscale predictions
train_pred = zeros(size(train_pred_scaled));
train_pred(1,:) = y1_min + (train_pred_scaled(1,:) - (-1)) * (y1_max - y1_min)/2;
train_pred(2,:) = y2_min + (train_pred_scaled(2,:) - (-1)) * (y2_max - y2_min)/2;
train_pred(3,:) = y3_min + (train_pred_scaled(3,:) - (-1)) * (y3_max - y3_min)/2;

test_pred = zeros(size(test_pred_scaled));
test_pred(1,:) = y1_min + (test_pred_scaled(1,:) - (-1)) * (y1_max - y1_min)/2;
test_pred(2,:) = y2_min + (test_pred_scaled(2,:) - (-1)) * (y2_max - y2_min)/2;
test_pred(3,:) = y3_min + (test_pred_scaled(3,:) - (-1)) * (y3_max - y3_min)/2;

% Compute metrics
metrics_train = cell(1, size(T,1));
metrics_test = cell(1, size(T,1));
for i = 1:size(T,1)
    metrics_train{i} = computeMetrics(T(i,:)', train_pred(i,:)');
    metrics_test{i} = computeMetrics(Y_test(i,:)', test_pred(i,:)');
end

%% Plot Results
% Prediction vs Actual - Training Data
figure(1);
subplot(3,1,1);
plot(yy1, 'r-', 'LineWidth', 1.5); hold on;
plot(train_pred(1,:), 'b--', 'LineWidth', 1.5);
title('Training Data - Output 1');
legend('Actual', 'Predicted', 'Location', 'best'); grid on;

subplot(3,1,2);
plot(yy2, 'r-', 'LineWidth', 1.5); hold on;
plot(train_pred(2,:), 'b--', 'LineWidth', 1.5);
title('Training Data - Output 2');
legend('Actual', 'Predicted', 'Location', 'best'); grid on;

subplot(3,1,3);
plot(yy3, 'r-', 'LineWidth', 1.5); hold on;
plot(train_pred(3,:), 'b--', 'LineWidth', 1.5);
title('Training Data - Output 3');
legend('Actual', 'Predicted', 'Location', 'best'); grid on;

% Prediction vs Actual - Test Data
figure(2);
subplot(3,1,1);
plot(yy1test, 'r-', 'LineWidth', 1.5); hold on;
plot(test_pred(1,:), 'b--', 'LineWidth', 1.5);
title('Test Data - Output 1');
legend('Actual', 'Predicted', 'Location', 'best'); grid on;

subplot(3,1,2);
plot(yy2test, 'r-', 'LineWidth', 1.5); hold on;
plot(test_pred(2,:), 'b--', 'LineWidth', 1.5);
title('Test Data - Output 2');
legend('Actual', 'Predicted', 'Location', 'best'); grid on;

subplot(3,1,3);
plot(yy3test, 'r-', 'LineWidth', 1.5); hold on;
plot(test_pred(3,:), 'b--', 'LineWidth', 1.5);
title('Test Data - Output 3');
legend('Actual', 'Predicted', 'Location', 'best'); grid on;

% Training Progress
figure(3);
subplot(2,1,1);
plot(1:epoch, train_loss_history(1:epoch), 'b-', 'LineWidth', 1.5); hold on;
plot(1:epoch, test_loss_history(1:epoch), 'r-', 'LineWidth', 1.5);
xlabel('Epoch'); ylabel('Loss (MSE)'); title('Training Progress');
legend('Train Loss', 'Test Loss', 'Location', 'best'); grid on;

subplot(2,1,2);
stairs(1:epoch, stability_history(1:epoch), 'k-', 'LineWidth', 1.5);
xlabel('Epoch'); ylabel('Stable (1/0)'); 
title('Stability Over Time'); grid on;
ylim([-0.1 1.1]);

%% Save Model
save('mimo_lstm_model.mat', 'net', 'u1_min', 'u1_max', 'u2_min', 'u2_max', 'u3_min', 'u3_max', ...
     'y1_min', 'y1_max', 'y2_min', 'y2_max', 'y3_min', 'y3_max', 'metrics_train', 'metrics_test');

%% Helper Functions
function scaled = linear_interpolation(x, xmin, xmax, ymin, ymax)
    scaled = ymin + (ymax-ymin)*(x-xmin)/(xmax-xmin);
end

function net = initializeMIMOLSTM(input_size, hidden_units, output_size)
    % Initialize MIMO LSTM network
    net = struct();
    
    % Input weights
    net.Wf = randn(hidden_units, input_size) * 0.01;
    net.Wi = randn(hidden_units, input_size) * 0.01;
    net.Wc = randn(hidden_units, input_size) * 0.01;
    net.Wo = randn(hidden_units, input_size) * 0.01;
    
    % Recurrent weights
    net.Uf = randn(hidden_units, hidden_units) * 0.01;
    net.Ui = randn(hidden_units, hidden_units) * 0.01;
    net.Uc = randn(hidden_units, hidden_units) * 0.01;
    net.Uo = randn(hidden_units, hidden_units) * 0.01;
    
    % Biases
    net.bf = zeros(hidden_units, 1);
    net.bi = zeros(hidden_units, 1);
    net.bc = zeros(hidden_units, 1);
    net.bo = zeros(hidden_units, 1);
    
    % Output weights
    net.Wy = randn(output_size, hidden_units) * 0.01;
    net.by = zeros(output_size, 1);
end

function metrics = computeMetrics(y_true, y_pred)
    y_true = y_true(:);
    y_pred = y_pred(:);
    
    residuals = y_true - y_pred;
    y_avg = mean(y_true);
    
    % FIT Index
    numerator = norm(y_true - y_pred);
    denominator = norm(y_true - y_avg);
    metrics.FIT = 100 * (1 - numerator/denominator);
    
    % R²
    SS_res = sum(residuals.^2);
    SS_tot = sum((y_true - y_avg).^2);
    metrics.R2 = 1 - SS_res/SS_tot;
    
    % MAE
    metrics.MAE = mean(abs(residuals));
    
    % RMSE
    metrics.RMSE = sqrt(mean(residuals.^2));
    
    % MSE
    metrics.MSE = mean(residuals.^2);
end

function [loss, grads, states] = lstmForwardBackward(net, X, Y, umax, lambda)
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
    
    % MSE loss
    mse_loss = mean(sum((y_pred - Y).^2, 1));
    
    % δISS constraint loss
    [iss_loss, iss_grad] = issConstraint(net, umax);
    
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
    fields = fieldnames(iss_grad);
    for k = 1:numel(fields)
        field = fields{k};
        grads.(field) = grads.(field) + lambda * iss_grad.(field);
    end
    
    states.h = h;
    states.c = c;
end

function net = updateWeightsWithStability(net, grads, lr, umax)
    % Update weights with gradient descent
    fields = fieldnames(grads);
    for k = 1:numel(fields)
        field = fields{k};
        net.(field) = net.(field) - lr * grads.(field);
    end
    
    % Project weights to satisfy δISS constraints if needed
    if ~checkStability(net, umax)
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

function isStable = checkStability(net, umax)
    % Check δISS condition
    sigma_f = sigmoid(norm([net.Wf * umax, net.Uf, net.bf], 'inf'));
    sigma_i = sigmoid(norm([net.Wi * umax, net.Ui, net.bi], 'inf'));
    sigma_o = sigmoid(norm([net.Wo * umax, net.Uo, net.bo], 'inf'));
    sigma_c = tanh(norm([net.Wc * umax, net.Uc, net.bc], 'inf'));
    
    sigma_x = tanh(sigma_i * sigma_c / (1 - sigma_f));
    
    alpha = 0.25 * norm(net.Uf) * sigma_i * sigma_c / (1 - sigma_f) + ...
            sigma_i * norm(net.Uc) + ...
            0.25 * norm(net.Ui) * sigma_c;
    
    score1 = -1 + sigma_f + alpha * sigma_o + 0.25 * sigma_x * norm(net.Uo);
    score2 = 0.25 * sigma_f * sigma_x * norm(net.Uo);
    
    isStable = (score1 < score2) && (score2 < 1);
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

function [loss, grad] = issConstraint(net, umax)
    % Calculate δISS condition with memory optimization
    
    % Break down the calculation into smaller steps
    try
        % Calculate input term norms separately
        Wf_term = norm(net.Wf * umax, 'inf');
        Uf_term = norm(net.Uf, 'inf');
        bf_term = norm(net.bf, 'inf');
        sigma_f = sigmoid(Wf_term + Uf_term + bf_term);
        
        Wi_term = norm(net.Wi * umax, 'inf');
        Ui_term = norm(net.Ui, 'inf');
        bi_term = norm(net.bi, 'inf');
        sigma_i = sigmoid(Wi_term + Ui_term + bi_term);
        
        Wo_term = norm(net.Wo * umax, 'inf');
        Uo_term = norm(net.Uo, 'inf');
        bo_term = norm(net.bo, 'inf');
        sigma_o = sigmoid(Wo_term + Uo_term + bo_term);
        
        Wc_term = norm(net.Wc * umax, 'inf');
        Uc_term = norm(net.Uc, 'inf');
        bc_term = norm(net.bc, 'inf');
        sigma_c = tanh(Wc_term + Uc_term + bc_term);
        
        % Calculate intermediate terms with bounds checking
        if (1 - sigma_f) < eps
            sigma_x = 1; % Avoid division by zero
        else
            sigma_x = tanh(sigma_i * sigma_c / (1 - sigma_f));
        end
        
        % Calculate alpha with bounds checking
        term1 = 0.25 * norm(net.Uf, 'inf') * sigma_i * sigma_c;
        term2 = sigma_i * norm(net.Uc, 'inf');
        term3 = 0.25 * norm(net.Ui, 'inf') * sigma_c;
        
        if (1 - sigma_f) < eps
            alpha = term2 + term3; % Skip first term to avoid division issues
        else
            alpha = term1/(1 - sigma_f) + term2 + term3;
        end
        
        % Calculate scores with bounds checking
        score1 = -1 + sigma_f + alpha * sigma_o + 0.25 * sigma_x * norm(net.Uo, 'inf');
        score2 = 0.25 * sigma_f * sigma_x * norm(net.Uo, 'inf');
        
        % Penalize violations with clipping
        loss = max(score1 - score2, 0) + max(score2 - 1, 0);
        
        % Initialize empty gradients (we'll use numerical gradients if needed)
        grad = struct();
        grad.Wf = [];
        grad.Wi = [];
        grad.Wc = [];
        grad.Wo = [];
        grad.Uf = [];
        grad.Ui = [];
        grad.Uc = [];
        grad.Uo = [];
        grad.bf = [];
        grad.bi = [];
        grad.bc = [];
        grad.bo = [];
        
        % Only compute gradients if constraint is violated and loss > 0
        if loss > 0
            % Use more memory-efficient numerical gradients
            grad = computeNumericalGradients(net, umax);
        end
        
    catch ME
        % If we still get memory errors, return conservative values
        warning('Stability constraint calculation failed: %s', ME.message);
        loss = 1e6; % Large penalty to drive the network toward stability
        grad = struct();
    end
end

function grad = computeNumericalGradients(net, umax)
    % More memory-efficient numerical gradient calculation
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
                loss_plus = issConstraintSimple(net, umax);
                
                % Negative perturbation
                net.(param)(i) = temp - epsilon;
                loss_minus = issConstraintSimple(net, umax);
                
                % Central difference
                grad.(param)(i) = (loss_plus - loss_minus) / (2 * epsilon);
                
                % Reset parameter
                net.(param)(i) = temp;
            end
        end
    end
end

function loss = issConstraintSimple(net, umax)
    % Simplified version for numerical gradients that only returns the loss
    
    % Calculate input term norms separately
    Wf_term = norm(net.Wf * umax, 'inf');
    Uf_term = norm(net.Uf, 'inf');
    bf_term = norm(net.bf, 'inf');
    sigma_f = sigmoid(Wf_term + Uf_term + bf_term);
    
    Wi_term = norm(net.Wi * umax, 'inf');
    Ui_term = norm(net.Ui, 'inf');
    bi_term = norm(net.bi, 'inf');
    sigma_i = sigmoid(Wi_term + Ui_term + bi_term);
    
    Wo_term = norm(net.Wo * umax, 'inf');
    Uo_term = norm(net.Uo, 'inf');
    bo_term = norm(net.bo, 'inf');
    sigma_o = sigmoid(Wo_term + Uo_term + bo_term);
    
    Wc_term = norm(net.Wc * umax, 'inf');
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
end

function y = sigmoid(x)
    y = 1 ./ (1 + exp(-x));
end