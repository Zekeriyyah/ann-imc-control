
% Complete MIMO LSTM implementation for  with:
% - Multiple inputs and outputs (3x3 system)
% - Comprehensive training metrics and visualization
% - Stability constraints and verification
% - Weight analysis and export features

close all; clear all; clc;

%% Load and Prepare Data
% Load training and testing data (modify with your actual data files)
load train_data
load test_data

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

% Calculate min/max for scaling
umin = min(u_train_un); umax = max(u_train_un);
ymin = min(y_train_un); ymax = max(y_train_un);

% Scale data to [-1, 1] range
uo = zeros(1, num_inputs);
yo = zeros(1, num_outputs);
for i = 1:num_inputs
    uo(i) = scale_input(init_ss(i), umin(i), umax(i), -1, 1);
end
for i = 1:num_outputs
    yo(i) = scale_input(init_ss(num_inputs+i), ymin(i), ymax(i), -1, 1);
end

u = zeros(size(u_train_un));
y = zeros(size(y_train_un));
for i = 1:num_inputs
    u(:,i) = scale_input(u_train_un(:,i), umin(i), umax(i), -1, 1);
end
for i = 1:num_outputs
    y(:,i) = scale_input(y_train_un(:,i), ymin(i), ymax(i), -1, 1);
end

%% Create time-lagged features for MIMO system
Ndata = size(u, 1);
lag = 2; % Using 2 time steps as in the original example

% Initialize regressor matrices
X = [];
T = [];

% Create lagged features for each output
for out_idx = 1:num_outputs
    for l = 1:lag
        % Create lagged outputs
        if l == 1
            y_lagged = [yo(out_idx), y(1:Ndata-1,out_idx)'];
        else
            y_lagged = [yo(out_idx)*ones(1,l-1), y(1:Ndata-l+1,out_idx)'];
        end
        X = [X; y_lagged];
        
        % Create lagged inputs (same for all outputs)
        for in_idx = 1:num_inputs
            if l == 1
                u_lagged = [uo(in_idx), u(1:Ndata-1,in_idx)'];
            else
                u_lagged = [uo(in_idx)*ones(1,l-1), u(1:Ndata-l+1,in_idx)'];
            end
            X = [X; u_lagged];
        end
    end
end

% Target is current outputs
T = y(1:Ndata,:)';

%% Prepare test data
y_test_un = [test.testing.signals(1).values, ... % output 1
              test.testing.signals(3).values, ... % output 2
              test.testing.signals(5).values];    % output 3
              
u_test_un = [test.testing.signals(2).values, ... % Input 1
              test.testing.signals(4).values, ... % Input 2
              test.testing.signals(6).values];    % Input 3

test_data_size = size(u_test_un, 1);
u_test = zeros(size(u_test_un));
y_test = zeros(size(y_test_un));

for i = 1:num_inputs
    u_test(:,i) = scale_input(u_test_un(:,i), umin(i), umax(i), -1, 1);
end
for i = 1:num_outputs
    y_test(:,i) = scale_input(y_test_un(:,i), ymin(i), ymax(i), -1, 1);
end

% Create test regressors
X_test = [];
for out_idx = 1:num_outputs
    for l = 1:lag
        % Create lagged outputs
        if l == 1
            y_lagged = [yo(out_idx), y_test(1:test_data_size-1,out_idx)'];
        else
            y_lagged = [yo(out_idx)*ones(1,l-1), y_test(1:test_data_size-l+1,out_idx)'];
        end
        X_test = [X_test; y_lagged];
        
        % Create lagged inputs
        for in_idx = 1:num_inputs
            if l == 1
                u_lagged = [uo(in_idx), u_test(1:test_data_size-1,in_idx)'];
            else
                u_lagged = [uo(in_idx)*ones(1,l-1), u_test(1:test_data_size-l+1,in_idx)'];
            end
            X_test = [X_test; u_lagged];
        end
    end
end

Y_test = y_test(1:end,:)';

time = test.testing.time;
time_test = test.testing.time;

%% Training Parameters
options = struct();
options.maxEpochs = 2;
options.miniBatchSize = 64;
options.learningRate = 0.001;
options.lambda = 0.01; % Stability penalty weight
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
        [loss, grads, ~] = lstmForwardBackward(net, X_batch, T_batch, max(umax), options.lambda);
        epoch_loss = epoch_loss + loss * (end_idx - start_idx + 1) / num_samples;
        
        % Update weights with stability projection
        net = updateWeightsWithStability(net, grads, options.learningRate, max(umax));
    end
    
    % Check and record stability
    isStable = checkStability(net, max(umax));
    stability_history(epoch) = isStable;
    
    % Store training loss
    train_loss_history(epoch) = epoch_loss;
    
    % Calculate test metrics
    test_pred_scaled = predictStableLSTM(net, X_test);
    
    % Unscale predictions
    test_pred = zeros(size(test_pred_scaled));
    for i = 1:num_outputs
        test_pred(i,:) = ymin(i) + (test_pred_scaled(i,:) - (-1)) * (ymax(i) - ymin(i))/2;
    end
    
    % Compute metrics for each output
    for i = 1:num_outputs
        metrics_test = computeMetrics(y_test_un(:,i), test_pred(i,:)');
        fit_history(i, epoch) = metrics_test.FIT;
        r2_history(i, epoch) = metrics_test.R2;
        mae_history(i, epoch) = metrics_test.MAE;
        rmse_history(i, epoch) = metrics_test.RMSE;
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
test_pred = zeros(size(test_pred_scaled));
for i = 1:num_outputs
    train_pred(i,:) = ymin(i) + (train_pred_scaled(i,:) - (-1)) * (ymax(i) - ymin(i))/2;
    test_pred(i,:) = ymin(i) + (test_pred_scaled(i,:) - (-1)) * (ymax(i) - ymin(i))/2;
end

% Compute metrics
metrics_train = cell(1, num_outputs);
metrics_test = cell(1, num_outputs);
for i = 1:num_outputs
    metrics_train{i} = computeMetrics(y_train_un(:,i), train_pred(i,:)');
    metrics_test{i} = computeMetrics(y_test_un(:,i), test_pred(i,:)');
end

%% Weight Analysis and Export
% Extract weights for analysis
Wu1 = [net.Wi; net.Wf; net.Wc; net.Wo];  % Combined input weights
WR1 = [net.Ui; net.Uf; net.Uc; net.Uo];  % Combined recurrent weights
b1 = [net.bi; net.bf; net.bc; net.bo];   % Combined biases
Wy = net.Wy;  % Output weights
by = net.by;  % Output bias

% Save all variables
save('mimo_lstm_ph_model.mat', 'net', 'Wu1', 'WR1', 'b1', 'Wy', 'by', ...
     'umin', 'umax', 'ymin', 'ymax', 'metrics_train', 'metrics_test', ...
     'train_loss_history', 'test_loss_history', 'stability_history', '-v7.3');

%% Plot Results
% Prediction vs Actual - Training Data
%% Plot Results - Update this section
figure(1);
for i = 1:num_outputs
    subplot(num_outputs, 1, i);
    plot(time(1:size(y_train_un,1)), y_train_un(:,i), 'r-', 'LineWidth', 1.5); 
    hold on;
    plot(time(1:size(train_pred,2)), train_pred(i,:), 'b--', 'LineWidth', 1.5);
    xlabel('Time (s)'); 
    ylabel(['Output ' num2str(i)]); 
    title(['Training Data - Output ' num2str(i)]);
    legend('Actual', 'Predicted', 'Location', 'best'); 
    grid on;
end

% Prediction vs Actual - Test Data
figure(2);
for i = 1:num_outputs
    subplot(num_outputs, 1, i);
    plot(time_test, y_test_un(:,i), 'r-', 'LineWidth', 1.5); hold on;
    plot(time_test, test_pred(i,:), 'b--', 'LineWidth', 1.5);
    xlabel('Time (s)'); 
    ylabel(['Output ' num2str(i)]); 
    title(['Test Data - Output ' num2str(i)]);
    legend('Actual', 'Predicted', 'Location', 'best'); 
    grid on;
end

% Training Progress
figure(3);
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

% Weight Visualization
figure(4);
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

subplot(2,2,4);
bar([norm(net.Ui,'fro'), norm(net.Uf,'fro'), norm(net.Uc,'fro'), norm(net.Uo,'fro')]);
title('Frobenius Norm of Recurrent Weight Matrices');
xticklabels({'Input Gate', 'Forget Gate', 'Cell State', 'Output Gate'});

%% Stability Verification
if checkStability(net, max(umax))
    disp('Network is δISS stable!');
    % Additional stability analysis
    sigma_f = sigmoid(norm([net.Wf * max(umax), net.Uf, net.bf], 'inf'));
    sigma_i = sigmoid(norm([net.Wi * max(umax), net.Ui, net.bi], 'inf'));
    sigma_o = sigmoid(norm([net.Wo * max(umax), net.Uo, net.bo], 'inf'));
    sigma_c = tanh(norm([net.Wc * max(umax), net.Uc, net.bc], 'inf'));
    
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

function scaled = scale_input(x, xmin, xmax, ymin, ymax)
    scaled = ymin + (ymax-ymin)*(x-xmin)/(xmax-xmin);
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