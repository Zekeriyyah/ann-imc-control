% Complete MIMO LSTM implementation with ALL functions included:
% - Multiple inputs and outputs (3x3 system)
% - Comprehensive training metrics and visualization
% - Enhanced stability constraints with improved alpha calculation
% - Weight analysis and export features
% - Z-score normalization
% - NaN protection and numerical stability enhancements

close all; clear all; clc;

%% Load and Prepare Data
% Load training and testing data 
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

%% Create time-lagged features for MIMO system
Ndata = size(u, 1);
lag = 2; % Using 2 time steps as in the original example

% Pre-allocate with proper dimensions
num_features = (num_outputs + num_inputs) * lag;
X = zeros(num_features, Ndata - lag + 1);
T = zeros(num_outputs, Ndata - lag + 1);

% Build features with proper time alignment
for t = lag:Ndata
    feature_vector = [];
    for l = 1:lag
        time_idx = t - l + 1;
        feature_vector = [feature_vector; y(time_idx, :)'; u(time_idx, :)'];
    end
    X(:, t-lag+1) = feature_vector;
    T(:, t-lag+1) = y(t, :)';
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

% Create test regressors
X_test = zeros(num_features, test_data_size - lag + 1);
Y_test = zeros(num_outputs, test_data_size - lag + 1);

for t = lag:test_data_size
    feature_vector = [];
    for l = 1:lag
        time_idx = t - l + 1;
        feature_vector = [feature_vector; y_test(time_idx, :)'; u_test(time_idx, :)'];
    end
    X_test(:, t-lag+1) = feature_vector;
    Y_test(:, t-lag+1) = y_test(t, :)';
end

time_train = train.training.time(lag:end);
time_test = test.testing.time(lag:end);

%% Training Parameters
options = struct();
options.maxEpochs = 1000;
options.miniBatchSize = 64;
options.learningRate = 0.001;
options.lambda = 0.01; % Stability penalty weight
options.gradClipThreshold = 1.0; % Gradient clipping threshold
options.learningRateDecay = 0.995; % Learning rate decay
options.learningRateDecayEpoch = 25; % Decay every 25 epochs
num_hidden_units = 20; % Increased for MIMO system

%% Initialize Network with more conservative initialization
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
    % Learning rate decay
    if mod(epoch, options.learningRateDecayEpoch) == 0
        options.learningRate = options.learningRate * options.learningRateDecay;
        fprintf('Learning rate decayed to: %.6f\n', options.learningRate);
    end
    
    % Shuffle data
    idx = randperm(num_samples);
    X_epoch = X(:, idx);
    T_epoch = T(:, idx);
    
    epoch_loss = 0;
    nan_detected = false;
    
    for batch = 1:num_batches
        % Get batch
        start_idx = (batch-1)*options.miniBatchSize + 1;
        end_idx = min(batch*options.miniBatchSize, num_samples);
        
        X_batch = X_epoch(:, start_idx:end_idx);
        T_batch = T_epoch(:, start_idx:end_idx);
        
        try
            % Forward and backward pass with NaN protection
            [loss, grads, states] = lstmForwardBackward(net, X_batch, T_batch, max(u_std), options.lambda);
            
            % Check for NaN in gradients
            if any(structfun(@(x) any(isnan(x(:))), grads))
                warning('NaN detected in gradients at epoch %d, batch %d', epoch, batch);
                continue; % Skip this batch
            end
            
            % Gradient clipping
            fields = fieldnames(grads);
            for k = 1:numel(fields)
                field = fields{k};
                if ~isempty(grads.(field))
                    grad_norm = norm(grads.(field)(:));
                    if grad_norm > options.gradClipThreshold
                        grads.(field) = grads.(field) * (options.gradClipThreshold/grad_norm);
                    end
                end
            end
            
            % Update weights with stability projection
            net = updateWeightsWithStability(net, grads, options.learningRate, max(u_std));
            
            epoch_loss = epoch_loss + loss * (end_idx - start_idx + 1) / num_samples;
            
        catch ME
            if contains(ME.message, 'NaN detected')
                nan_detected = true;
                fprintf('NaN detected in batch %d, skipping...\n', batch);
                continue;
            else
                rethrow(ME);
            end
        end
    end
    
    if nan_detected
        fprintf('NaN detected in epoch %d, reducing learning rate...\n', epoch);
        options.learningRate = options.learningRate * 0.5;
    end
    
    % Check and record stability
    isStable = checkStability(net, max(u_std));
    stability_history(epoch) = isStable;
    
    % Store training loss
    train_loss_history(epoch) = epoch_loss;
    
    % Calculate test metrics
    test_pred_scaled = predictStableLSTM(net, X_test);
    
    % Check for NaN in predictions
    if any(isnan(test_pred_scaled(:)))
        fprintf('NaN in test predictions at epoch %d\n', epoch);
        test_loss_history(epoch) = NaN;
        continue;
    end
    
    % Unscale predictions
    test_pred = zeros(size(test_pred_scaled));
    for i = 1:num_outputs
        test_pred(i,:) = test_pred_scaled(i,:) * y_std(i) + y_mean(i);
    end
    
    % Compute metrics for each output
    for i = 1:num_outputs
        metrics_test = computeMetrics(y_test_un(lag:end,i), test_pred(i,:)');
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
    
    % Additional early stopping if loss becomes unstable
    if epoch > 20 && (isnan(epoch_loss) || epoch_loss > 1e6)
        fprintf('Unstable training, stopping at epoch %d\n', epoch);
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
    train_pred(i,:) = train_pred_scaled(i,:) * y_std(i) + y_mean(i);
    test_pred(i,:) = test_pred_scaled(i,:) * y_std(i) + y_mean(i);
end

% Compute metrics
metrics_train = cell(1, num_outputs);
metrics_test = cell(1, num_outputs);
for i = 1:num_outputs
    metrics_train{i} = computeMetrics(y_train_un(lag:end,i), train_pred(i,:)');
    metrics_test{i} = computeMetrics(y_test_un(lag:end,i), test_pred(i,:)');
end

%% Weight Analysis and Export
% Extract weights for analysis
Wu1 = [net.Wi; net.Wf; net.Wc; net.Wo];  % Combined input weights
WR1 = [net.Ui; net.Uf; net.Uc; net.Uo];  % Combined recurrent weights
b1 = [net.bi; net.bf; net.bc; net.bo];   % Combined biases
Wy = net.Wy;  % Output weights
by = net.by;  % Output bias

% Save all variables
save('mimo_lstm_3Tankimp_model.mat', 'net', 'Wu1', 'WR1', 'b1', 'Wy', 'by', ...
     'u_mean', 'u_std', 'y_mean', 'y_std', 'metrics_train', 'metrics_test', ...
     'train_loss_history', 'test_loss_history', 'stability_history', '-v7.3');

%% Plot Results
% Prediction vs Actual - Training Data
figure(1);
for i = 1:num_outputs
    subplot(num_outputs, 1, i);
    plot(time_train, y_train_un(lag:end,i), 'r-', 'LineWidth', 1.5); hold on;
    plot(time_train, train_pred(i,:), 'b--', 'LineWidth', 1.5);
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
    plot(time_test, y_test_un(lag:end,i), 'r-', 'LineWidth', 1.5); hold on;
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
if checkStability(net, max(u_std))
    disp('Network is δISS stable!');
    % Additional stability analysis
    [sigma_f, sigma_i, sigma_o, sigma_c] = compute_sigma_bounds(net, max(u_std));
    fprintf('Stability parameters:\n');
    fprintf('  σ_f: %.4f\n', sigma_f);
    fprintf('  σ_i: %.4f\n', sigma_i);
    fprintf('  σ_o: %.4f\n', sigma_o);
    fprintf('  σ_c: %.4f\n', sigma_c);
else
    disp('Network is not δISS stable.');
end

%% Helper Functions with NaN protection
function net = initializeMIMOLSTM(input_size, hidden_units, output_size)
    % Initialize MIMO LSTM network with more conservative initialization
    net = struct();
    scale = 0.01; % More conservative scaling to prevent NaN
    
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
    
    % Biases - initialize with small positive values for forget gate
    net.bf = ones(hidden_units, 1) * 0.1; % Positive bias for forget gate
    net.bi = zeros(hidden_units, 1);
    net.bc = zeros(hidden_units, 1);
    net.bo = zeros(hidden_units, 1);
    
    % Output weights
    net.Wy = randn(output_size, hidden_units) * scale;
    net.by = zeros(output_size, 1);
end

function [loss, grads, states] = lstmForwardBackward(net, X, Y, input_scale, lambda)
    % Forward pass with NaN protection
    T = size(X, 2);
    n = size(net.Wf, 1);
    
    % Initialize states
    h = zeros(n, T);
    c = zeros(n, T);
    f = zeros(n, T);
    i = zeros(n, T);
    o = zeros(n, T);
    c_tilde = zeros(n, T);
    
    % Forward pass through time with NaN checking
    for t = 1:T
        if t == 1
            h_prev = zeros(n, 1);
            c_prev = zeros(n, 1);
        else
            h_prev = h(:, t-1);
            c_prev = c(:, t-1);
        end
        
        % LSTM gates with numerical stability
        f(:, t) = sigmoid(net.Wf * X(:, t) + net.Uf * h_prev + net.bf);
        i(:, t) = sigmoid(net.Wi * X(:, t) + net.Ui * h_prev + net.bi);
        o(:, t) = sigmoid(net.Wo * X(:, t) + net.Uo * h_prev + net.bo);
        c_tilde(:, t) = tanh_stable(net.Wc * X(:, t) + net.Uc * h_prev + net.bc);
        
        % Cell state
        c(:, t) = f(:, t) .* c_prev + i(:, t) .* c_tilde(:, t);
        
        % Hidden state
        h(:, t) = o(:, t) .* tanh_stable(c(:, t));
        
        % Check for NaN after each time step
        if any(isnan(h(:, t))) || any(isnan(c(:, t)))
            error('NaN detected in hidden states');
        end
    end
    
    % Output
    y_pred = net.Wy * h + net.by;
    
    % Check for NaNs in predictions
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
        do = dh .* tanh_stable(c(:, t));
        d_o = do .* o(:, t) .* dsigmoid(o(:, t));
        
        % Cell state gradient
        dc = dh .* o(:, t) .* (1 - tanh_stable(c(:, t)).^2) + dc_next;
        
        % Forget gate
        if t > 1
            df = dc .* c(:, t-1);
        else
            df = dc .* zeros(size(c(:, 1)));
        end
        d_f = df .* f(:, t) .* dsigmoid(f(:, t));
        
        % Input gate
        di = dc .* c_tilde(:, t);
        d_i = di .* i(:, t) .* dsigmoid(i(:, t));
        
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

function isStable = checkStability(net, umax)
    % Check δISS condition with improved alpha calculation
    try
        [sigma_f, sigma_i, sigma_o, sigma_c] = compute_sigma_bounds(net, umax);
        sigma_x = tanh(sigma_i * sigma_c / (1 - sigma_f));
        
        % Improved alpha calculation 
        J_f = norm(net.Uf, 2);
        J_i = norm(net.Ui, 2);
        J_c = norm(net.Uc, 2);
        alpha = J_f * (sigma_i * sigma_c) / (1 - sigma_f) + ...
                sigma_i * J_c + ...
                J_i * sigma_c;
        
        score1 = -1 + sigma_f + alpha * sigma_o + 0.25 * sigma_x * norm(net.Uo, 2);
        score2 = 0.25 * sigma_f * sigma_x * norm(net.Uo, 2);
        
        isStable = (score1 < score2) && (score2 < 1);
    catch
        isStable = false;
    end
end

function [loss, grad] = issConstraint(net, umax)
    % Calculate constraint loss without recursion
    loss = constraintLoss(net, umax);
    
    % Initialize gradients
    grad = struct();
    fields = {'Wf', 'Wi', 'Wc', 'Wo', 'Uf', 'Ui', 'Uc', 'Uo', 'bf', 'bi', 'bc', 'bo'};
    for k = 1:length(fields)
        grad.(fields{k}) = zeros(size(net.(fields{k})));
    end
    
    % Only compute gradients if constraint is violated
    if loss > 0
        epsilon = 1e-5;
        for k = 1:length(fields)
            param = fields{k};
            original_value = net.(param);
            grad_param = zeros(size(original_value));
            
            for idx = 1:numel(original_value)
                % Positive perturbation
                net.(param)(idx) = original_value(idx) + epsilon;
                loss_plus = constraintLoss(net, umax);
                
                % Negative perturbation
                net.(param)(idx) = original_value(idx) - epsilon;
                loss_minus = constraintLoss(net, umax);
                
                % Central difference
                grad_param(idx) = (loss_plus - loss_minus) / (2 * epsilon);
                
                % Reset parameter
                net.(param) = original_value;
            end
            grad.(param) = grad_param;
        end
    end
end

function loss = constraintLoss(net, umax)
    % Calculate δISS condition without gradient computation
    [sigma_f, sigma_i, sigma_o, sigma_c] = compute_sigma_bounds(net, umax);
    sigma_x = tanh(sigma_i * sigma_c / (1 - sigma_f));
    
    % Compute alpha with improved calculation
    J_f = norm(net.Uf, 2);
    J_i = norm(net.Ui, 2);
    J_c = norm(net.Uc, 2);
    alpha = J_f * (sigma_i * sigma_c) / (1 - sigma_f) + ...
            sigma_i * J_c + ...
            J_i * sigma_c;
    
    % Stability conditions
    score1 = -1 + sigma_f + alpha * sigma_o + 0.25 * sigma_x * norm(net.Uo, 2);
    score2 = 0.25 * sigma_f * sigma_x * norm(net.Uo, 2);
    
    % Penalize violations
    loss = max(score1 - score2, 0) + max(score2 - 1, 0);
end

function [sigma_f, sigma_i, sigma_o, sigma_c] = compute_sigma_bounds(net, umax)
    % Input bound (max of input and hidden state bounds)
    input_bound = max(umax, 1);
    
    % Compute gate bounds using infinity norm
    sigma_f = sigmoid(norm([net.Wf, net.Uf], inf) * input_bound + norm(net.bf, inf));
    sigma_i = sigmoid(norm([net.Wi, net.Ui], inf) * input_bound + norm(net.bi, inf));
    sigma_o = sigmoid(norm([net.Wo, net.Uo], inf) * input_bound + norm(net.bo, inf));
    sigma_c = tanh(norm([net.Wc, net.Uc], inf) * input_bound + norm(net.bc, inf));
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
        c_tilde = tanh_stable(net.Wc * X(:, t) + net.Uc * h + net.bc);
        
        % Cell state
        c = f .* c + i .* c_tilde;
        
        % Hidden state
        h = o .* tanh_stable(c);
        
        % Output
        y_pred(:,t) = net.Wy * h + net.by;
    end
end

function y = tanh_stable(x)
    % Numerically stable tanh implementation
    y = tanh(x);
    
    % Handle extreme values
    nan_mask = isnan(y);
    inf_mask = isinf(y);
    
    % Replace NaN with 0
    y(nan_mask) = 0;
    
    % Replace Inf based on the sign of x
    y(inf_mask & x > 0) = 1;
    y(inf_mask & x <= 0) = -1;
end
function dy = dsigmoid(x)
    % Derivative of sigmoid with numerical stability
    y = sigmoid(x);
    dy = y .* (1 - y);
    dy(isnan(dy)) = 0;
end

function y = sigmoid(x)
    % Numerically stable sigmoid
    y = 1 ./ (1 + exp(-x));
    
    % Handle NaN and Inf values
    nan_mask = isnan(y);
    inf_mask = isinf(y);
    pos_inf_mask = inf_mask & (x > 0);
    neg_inf_mask = inf_mask & (x <= 0);
    
    % Replace NaN with 0.5
    y(nan_mask) = 0.5;
    
    % Replace positive Inf with 1, negative Inf with 0
    y(pos_inf_mask) = 1;
    y(neg_inf_mask) = 0;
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