
% MIMO_LSTM_MODEL - Complete implementation with structured data preparation
% Features:
% 1. Linear interpolation normalization as requested
% 2. Separate lag values for inputs and outputs
% 3. Stability constraints
% 4. Comprehensive training metrics and visualization

%% Data Preparation (Structured as requested)
clear all
clc
close all
load train_data
load test_data

% Extract training data
yy1 = train.training.signals(1).values;
yy2 = train.training.signals(3).values;
yy3 = train.training.signals(5).values;

uu1 = train.training.signals(2).values;
uu2 = train.training.signals(4).values;
uu3 = train.training.signals(6).values;

% Extract testing data
yy1test = test.testing.signals(1).values;
yy2test = test.testing.signals(3).values;
yy3test = test.testing.signals(5).values;

uu1test = test.testing.signals(2).values;
uu2test = test.testing.signals(4).values;
uu3test = test.testing.signals(6).values;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Calculate min/max for normalization
u1_min = min(uu1); u2_min = min(uu2); u3_min = min(uu3);
u1_max = max(uu1); u2_max = max(uu2); u3_max = max(uu3);

y1_min = min(yy1); y2_min = min(yy2); y3_min = min(yy3);
y1_max = max(yy1); y2_max = max(yy2); y3_max = max(yy3);
%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Normalization parameters
low = -1; 
high = 1;

% Normalize training data
u1 = linear_interpolation(uu1, u1_min, u1_max, low, high);
u2 = linear_interpolation(uu2, u2_min, u2_max, low, high);
u3 = linear_interpolation(uu3, u3_min, u3_max, low, high);

y1 = linear_interpolation(yy1, y1_min, y1_max, low, high);
y2 = linear_interpolation(yy2, y2_min, y2_max, low, high);
y3 = linear_interpolation(yy3, y3_min, y3_max, low, high);

% Normalize test data
u1test = linear_interpolation(uu1test, min(uu1test), max(uu1test), low, high);
u2test = linear_interpolation(uu2test, min(uu2test), max(uu2test), low, high);
u3test = linear_interpolation(uu3test, min(uu3test), max(uu3test), low, high);

y1test = linear_interpolation(yy1test, min(yy1test), max(yy1test), low, high);
y2test = linear_interpolation(yy2test, min(yy2test), max(yy2test), low, high);
y3test = linear_interpolation(yy3test, min(yy3test), max(yy3test), low, high);
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Data lengths
Ntrain = length(u1);
Ntest = length(u1test);

% Operating points
yo = [14.29; 13.51; 16.06];
uo = [100; 0.4; 0.2]; 

% Normalize operating points
u1o = linear_interpolation(uo(1), u1_min, u1_max, low, high);
u2o = linear_interpolation(uo(2), u2_min, u2_max, low, high);
u3o = linear_interpolation(uo(3), u3_min, u3_max, low, high);

y1o = linear_interpolation(yo(1), y1_min, y1_max, low, high);
y2o = linear_interpolation(yo(2), y2_min, y2_max, low, high);
y3o = linear_interpolation(yo(3), y3_min, y3_max, low, high);

% Create time-lagged features
% REGRESSED INPUTS AND OUTPUTS FOR 1
u1_2 = [u1o, u1o, u1(1:Ntrain-2)'];  
u1_1 = [u1o, u1(1:Ntrain-1)'];

y1_2 = [y1o, y1o, y1(1:Ntrain-2)'];
y1_1 = [y1o, y1(1:Ntrain-1)'];

% REGRESSED INPUTS AND OUTPUTS FOR 2
u2_2 = [u2o, u2o, u2(1:Ntrain-2)'];  
u2_1 = [u2o, u2(1:Ntrain-1)'];

y2_2 = [y2o, y2o, y2(1:Ntrain-2)'];
y2_1 = [y2o, y2(1:Ntrain-1)'];

% REGRESSED INPUTS AND OUTPUTS FOR 3
u3_2 = [u3o, u3o, u3(1:Ntrain-2)'];  
u3_1 = [u3o, u3(1:Ntrain-1)'];

y3_2 = [y3o, y3o, y3(1:Ntrain-2)'];
y3_1 = [y3o, y3(1:Ntrain-1)'];

% Create feature matrix X and target matrix T
X = [y1_1; y2_1; y3_1; y1_2; y2_2; y3_2; u1_1; u2_1; u3_1; u1_2; u2_2; u3_2];
T = [y1(1:Ntrain)'; y2(1:Ntrain)'; y3(1:Ntrain)'];

%% Prepare test data
u1_2test = [u1o, u1o, u1test(1:Ntest-2)'];  
u1_1test = [u1o, u1test(1:Ntest-1)'];

y1_2test = [y1o, y1o, y1test(1:Ntest-2)'];
y1_1test = [y1o, y1test(1:Ntest-1)'];

u2_2test = [u2o, u2o, u2test(1:Ntest-2)'];  
u2_1test = [u2o, u2test(1:Ntest-1)'];

y2_2test = [y2o, y2o, y2test(1:Ntest-2)'];
y2_1test = [y2o, y2test(1:Ntest-1)'];

u3_2test = [u3o, u3o, u3test(1:Ntest-2)'];  
u3_1test = [u3o, u3test(1:Ntest-1)'];

y3_2test = [y3o, y3o, y3test(1:Ntest-2)'];
y3_1test = [y3o, y3test(1:Ntest-1)'];

Xtest = [y1_1test; y2_1test; y3_1test; y1_2test; y2_2test; y3_2test; ...
         u1_1test; u2_1test; u3_1test; u1_2test; u2_2test; u3_2test];
Ttest = [y1test(1:Ntest)'; y2test(1:Ntest)'; y3test(1:Ntest)'];

time_train = train.training.time(1:Ntrain);
time_test = test.testing.time(1:Ntest);

%% LSTM Network Configuration
train_data_u_dim = size(X);
train_data_y_dim = size(T);

net_inputs = train_data_u_dim(1);
net_outputs = train_data_y_dim(1);
num_hidden_units = 10;

% Training Parameters
options = struct();
options.maxEpochs = 1000;
options.miniBatchSize = 32;
options.learningRate = 0.001;
options.lambda = 0.1; % Stability penalty weight
options.gradClipThreshold = 1.0; % Gradient clipping threshold

%% Initialize Network
net = initializeMIMOLSTM(net_inputs, num_hidden_units, net_outputs);

%% Training Loop
num_samples = size(X, 2);
num_batches = ceil(num_samples / options.miniBatchSize);

% Initialize training tracking variables
train_loss_history = zeros(1, options.maxEpochs);
test_loss_history = zeros(1, options.maxEpochs);
fit_history = zeros(net_outputs, options.maxEpochs);
r2_history = zeros(net_outputs, options.maxEpochs);
mae_history = zeros(net_outputs, options.maxEpochs);
rmse_history = zeros(net_outputs, options.maxEpochs);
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
        [loss, grads, states] = lstmForwardBackward(net, X_batch, T_batch, max([u1_max, u2_max, u3_max]), options.lambda);
        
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
        net = updateWeightsWithStability(net, grads, options.learningRate, max([u1_max, u2_max, u3_max]));
        
        epoch_loss = epoch_loss + loss * (end_idx - start_idx + 1) / num_samples;
    end
    
    % Check and record stability
    isStable = checkStability(net, max([u1_max, u2_max, u3_max]));
    stability_history(epoch) = isStable;
    
    % Store training loss
    train_loss_history(epoch) = epoch_loss;
    
    % Calculate test metrics
    test_pred_scaled = predictStableLSTM(net, Xtest);
    
    % Unscale predictions (reverse linear interpolation)
    test_pred = zeros(size(test_pred_scaled));
    for i = 1:net_outputs
        y_min = [y1_min, y2_min, y3_min];
        y_max = [y1_max, y2_max, y3_max];
        test_pred(i,:) = linear_interpolation(test_pred_scaled(i,:), low, high, y_min(i), y_max(i));
    end
    
    % Compute metrics for each output
    y_test_un = [yy1test, yy2test, yy3test]';
    for i = 1:net_outputs
        metrics_test = computeMetrics(y_test_un(i,:)', test_pred(i,:)');
        fit_history(i, epoch) = metrics_test.FIT;
        r2_history(i, epoch) = metrics_test.R2;
        mae_history(i, epoch) = metrics_test.MAE;
        rmse_history(i, epoch) = metrics_test.RMSE;
    end
    
    % Store test loss
    test_loss_history(epoch) = mean(mean((test_pred_scaled - Ttest).^2));
    
    % Display progress
    if mod(epoch, 1) == 0 || epoch == 1
        fprintf('Epoch %d/%d - Loss: %.4f | Test MSE: %.4f | ', ...
                epoch, options.maxEpochs, epoch_loss, test_loss_history(epoch));
        fprintf('FIT: [');
        fprintf('%.2f ', fit_history(:, epoch));
        fprintf('] | R²: [');
        fprintf('%.4f ', r2_history(:, epoch));
        fprintf('] | Stable: %d\n', isStable);
    end
    
    % Early stopping if stable and loss plateaus
    if epoch > 10 && isStable && abs(train_loss_history(epoch)-train_loss_history(epoch-10)) < 1e-5
        fprintf('Early stopping at epoch %d\n', epoch);
        break;
    end
end

%% Final Evaluation and Plotting
train_pred_scaled = predictStableLSTM(net, X);
test_pred_scaled = predictStableLSTM(net, Xtest);

% Unscale predictions (reverse linear interpolation)
train_pred = zeros(size(train_pred_scaled));
test_pred = zeros(size(test_pred_scaled));
for i = 1:net_outputs
    y_min = [y1_min, y2_min, y3_min];
    y_max = [y1_max, y2_max, y3_max];
    train_pred(i,:) = linear_interpolation(train_pred_scaled(i,:), low, high, y_min(i), y_max(i));
    test_pred(i,:) = linear_interpolation(test_pred_scaled(i,:), low, high, y_min(i), y_max(i));
end

% Compute final metrics
metrics_train = cell(1, net_outputs);
y_train_un = [yy1, yy2, yy3]';
for i = 1:net_outputs
    metrics_train{i} = computeMetrics(y_train_un(i,1:Ntrain)', train_pred(i,:)');
end

metrics_test = cell(1, net_outputs);
for i = 1:net_outputs
    metrics_test{i} = computeMetrics(y_test_un(i,:)', test_pred(i,:)');
end

%% Plot Results
% Training results
figure('Name', 'Training Results', 'Position', [100, 100, 900, 600]);
for i = 1:net_outputs
    subplot(net_outputs, 1, i);
    plot(time_train, y_train_un(i,1:Ntrain), 'r-', 'LineWidth', 1.5); hold on;
    plot(time_train, train_pred(i,:), 'b--', 'LineWidth', 1.5);
    xlabel('Time (s)'); 
    ylabel(['Output ' num2str(i)]); 
    title(['Training Data - Output ' num2str(i)]);
    legend('Actual', 'Predicted', 'Location', 'best'); 
    grid on;
end

% Testing results
figure('Name', 'Testing Results', 'Position', [200, 200, 900, 600]);
for i = 1:net_outputs
    subplot(net_outputs, 1, i);
    plot(time_test, y_test_un(i,:), 'r-', 'LineWidth', 1.5); hold on;
    plot(time_test, test_pred(i,:), 'b--', 'LineWidth', 1.5);
    xlabel('Time (s)'); 
    ylabel(['Height ' num2str(i)]); 
    title(['Test Data - Output ' num2str(i)]);
    legend('Actual', 'Predicted', 'Location', 'best'); 
    grid on;
end

% Training progress
figure('Name', 'Training Progress', 'Position', [300, 300, 900, 600]);
subplot(4,1,1);
plot(1:epoch, train_loss_history(1:epoch), 'b-', 'LineWidth', 1.5); hold on;
plot(1:epoch, test_loss_history(1:epoch), 'r-', 'LineWidth', 1.5);
xlabel('Epoch'); ylabel('Loss (MSE)'); title('Training Progress');
legend('Train Loss', 'Test Loss', 'Location', 'best'); grid on;

subplot(4,1,2);
plot(1:epoch, fit_history(1,1:epoch), 'r-', 'LineWidth', 1.5); hold on;
plot(1:epoch, fit_history(2,1:epoch), 'g-', 'LineWidth', 1.5);
plot(1:epoch, fit_history(3,1:epoch), 'b-', 'LineWidth', 1.5);
xlabel('Epoch'); ylabel('FIT Index'); title('FIT Index Over Time'); 
legend('Output 1', 'Output 2', 'Output 3', 'Location', 'best');
grid on;

subplot(4,1,3);
plot(1:epoch, r2_history(1,1:epoch), 'r-', 'LineWidth', 1.5); hold on;
plot(1:epoch, r2_history(2,1:epoch), 'g-', 'LineWidth', 1.5);
plot(1:epoch, r2_history(3,1:epoch), 'b-', 'LineWidth', 1.5);
xlabel('Epoch'); ylabel('R²'); title('R² Over Time');
legend('Output 1', 'Output 2', 'Output 3', 'Location', 'best');
grid on;

subplot(4,1,4);
stairs(1:epoch, stability_history(1:epoch), 'k-', 'LineWidth', 1.5);
xlabel('Epoch'); ylabel('Stable (1/0)'); 
title('Stability Over Time'); grid on;
ylim([-0.1 1.1]);

%% Save Model and Results
model_info = struct();
model_info.net = net;
model_info.u_min = [u1_min, u2_min, u3_min];
model_info.u_max = [u1_max, u2_max, u3_max];
model_info.y_min = [y1_min, y2_min, y3_min];
model_info.y_max = [y1_max, y2_max, y3_max];
model_info.low = low;
model_info.high = high;
model_info.num_inputs = 3;
model_info.num_outputs = 3;
model_info.metrics_train = metrics_train;
model_info.metrics_test = metrics_test;
model_info.train_loss_history = train_loss_history(1:epoch);
model_info.test_loss_history = test_loss_history(1:epoch);
model_info.stability_history = stability_history(1:epoch);

save('mimo_lstm_model.mat', '-struct', 'model_info');
disp('Model training complete and saved to mimo_lstm_model.mat');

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

function y = linear_interpolation(x, xmin, xmax, ymin, ymax)
    % Linear interpolation/normalization function
    y = ymin + (x - xmin) * (ymax - ymin) / (xmax - xmin);
end
