function mimo_lstm_optimized()
% MIMO LSTM with stability constraints - Optimized Implementation
% Follows exact data processing pattern while maintaining original features

%% Clear workspace
close all; clearvars; clc;

%% Load Data (following your exact pattern)
load train_data.mat
load test_data.mat

%% Data Extraction
% Training data
yy1 = train.training.signals(1).values;
yy2 = train.training.signals(3).values;
yy3 = train.training.signals(5).values;

uu1 = train.training.signals(2).values;
uu2 = train.training.signals(4).values;
uu3 = train.training.signals(6).values;

% Test data
yy1test = test.testing.signals(1).values;
yy2test = test.testing.signals(3).values;
yy3test = test.testing.signals(5).values;

uu1test = test.testing.signals(2).values;
uu2test = test.testing.signals(4).values;
uu3test = test.testing.signals(6).values;

%% Normalization Parameters
low = -1; high = 1;

% Find min/max for normalization
u1_min = min(uu1); u2_min = min(uu2); u3_min = min(uu3);
u1_max = max(uu1); u2_max = max(uu2); u3_max = max(uu3);

y1_min = min(yy1); y2_min = min(yy2); y3_min = min(yy3);
y1_max = max(yy1); y2_max = max(yy2); y3_max = max(yy3);

%% Normalize Data
% Training data
u1 = linear_interpolation(uu1, u1_min, u1_max, low, high);
u2 = linear_interpolation(uu2, u2_min, u2_max, low, high);
u3 = linear_interpolation(uu3, u3_min, u3_max, low, high);

y1 = linear_interpolation(yy1, y1_min, y1_max, low, high);
y2 = linear_interpolation(yy2, y2_min, y2_max, low, high);
y3 = linear_interpolation(yy3, y3_min, y3_max, low, high);

% Test data
u1test = linear_interpolation(uu1test, min(uu1test), max(uu1test), low, high);
u2test = linear_interpolation(uu2test, min(uu2test), max(uu2test), low, high);
u3test = linear_interpolation(uu3test, min(uu3test), max(uu3test), low, high);

y1test = linear_interpolation(yy1test, min(yy1test), max(yy1test), low, high);
y2test = linear_interpolation(yy2test, min(yy2test), max(yy2test), low, high);
y3test = linear_interpolation(yy3test, min(yy3test), max(yy3test), low, high);

%% Time Vectors
time_train = train.training.time(1:length(yy1));
time_test = test.testing.time(1:length(yy1test));

%% Initial Conditions (normalized)
yo = [14.29; 13.51; 16.06];
uo = [100; 0.4; 0.2];

u1o = linear_interpolation(uo(1), u1_min, u1_max, low, high);
u2o = linear_interpolation(uo(2), u2_min, u2_max, low, high);
u3o = linear_interpolation(uo(3), u3_min, u3_max, low, high);

y1o = linear_interpolation(yo(1), y1_min, y1_max, low, high);
y2o = linear_interpolation(yo(2), y2_min, y2_max, low, high);
y3o = linear_interpolation(yo(3), y3_min, y3_max, low, high);

%% Create Lagged Features (optimized)
lag = 2; % Using 2 time steps
Ntrain = length(u1);
Ntest = length(u1test);

% Training features
X = zeros(6*lag, Ntrain-lag); % 3 outputs * 2 lags + 3 inputs * 2 lags
T = zeros(3, Ntrain-lag); % 3 outputs

for t = (lag+1):Ntrain
    % Current outputs (targets)
    T(:,t-lag) = [y1(t); y2(t); y3(t)];
    
    % Lagged features
    X(1:6,t-lag) = [y1(t-1); y2(t-1); y3(t-1);  % Lag 1 outputs
                   y1(max(1,t-2)); y2(max(1,t-2)); y3(max(1,t-2))]; % Lag 2 outputs
               
    X(7:12,t-lag) = [u1(t-1); u2(t-1); u3(t-1);  % Lag 1 inputs
                    u1(max(1,t-2)); u2(max(1,t-2)); u3(max(1,t-2))]; % Lag 2 inputs
end

% Test features
X_test = zeros(size(X,1), Ntest-lag);
Y_test = zeros(3, Ntest-lag);

for t = (lag+1):Ntest
    Y_test(:,t-lag) = [y1test(t); y2test(t); y3test(t)];
    
    X_test(1:6,t-lag) = [y1test(t-1); y2test(t-1); y3test(t-1);
                        y1test(max(1,t-2)); y2test(max(1,t-2)); y3test(max(1,t-2))];
    
    X_test(7:12,t-lag) = [u1test(t-1); u2test(t-1); u3test(t-1);
                         u1test(max(1,t-2)); u2test(max(1,t-2)); u3test(max(1,t-2))];
end

%% Training Parameters
options = struct();
options.maxEpochs = 500;
options.miniBatchSize = 128;
options.learningRate = 0.005;
options.lambda = 0.01; % Stability penalty weight
options.gradClipThreshold = 1.0;
options.verbose = true;
options.patience = 20; % Early stopping patience

num_hidden_units = 20; % As specified

%% Initialize Network
net = initializeMIMOLSTM(size(X,1), num_hidden_units, size(T,1));

%% Train LSTM Network
[net, train_loss, test_loss, stability, fit_history, r2_history, mae_history, rmse_history] = ...
    trainLSTM(net, X, T, X_test, Y_test, options, high, ...
             {y1_min,y2_min,y3_min}, {y1_max,y2_max,y3_max}, ...
             low, high, time_train, time_test);

%% Final Predictions
% Training predictions
train_pred_scaled = predictStableLSTM(net, X);
train_pred = zeros(size(train_pred_scaled));
for i = 1:3
    train_pred(i,:) = linear_interpolation(train_pred_scaled(i,:), low, high, ...
                     eval(['y' num2str(i) '_min']), eval(['y' num2str(i) '_max']));
end

% Test predictions
test_pred_scaled = predictStableLSTM(net, X_test);
test_pred = zeros(size(test_pred_scaled));
for i = 1:3
    test_pred(i,:) = linear_interpolation(test_pred_scaled(i,:), low, high, ...
                    eval(['y' num2str(i) '_min']), eval(['y' num2str(i) '_max']));
end

%% Compute Metrics
metrics_train = cell(1,3);
metrics_test = cell(1,3);
for i = 1:3
    metrics_train{i} = computeMetrics(eval(['yy' num2str(i) '(lag+1:end)']), train_pred(i,:)');
    metrics_test{i} = computeMetrics(eval(['yy' num2str(i) 'test(lag+1:end)']), test_pred(i,:)');
end

%% Visualize Results
plotTrainingResults(time_train, time_test, lag, yy1, yy2, yy3, ...
                   yy1test, yy2test, yy3test, train_pred, test_pred, ...
                   train_loss, test_loss, fit_history, r2_history, stability);

%% Stability Analysis
analyzeStability(net, high);

%% Save Model
saveModel(net, u1_min, u1_max, u2_min, u2_max, u3_min, u3_max, ...
          y1_min, y1_max, y2_min, y2_max, y3_min, y3_max, ...
          low, high, metrics_train, metrics_test, ...
          train_loss, test_loss, stability);

%% Helper Functions
function y = linear_interpolation(x, xmin, xmax, ymin, ymax)
    y = ymin + (ymax - ymin) * (x - xmin) / (xmax - xmin);
end

function net = initializeMIMOLSTM(input_size, hidden_units, output_size)
    % Xavier/Glorot initialization
    scale = sqrt(2/(input_size + hidden_units));
    
    net = struct();
    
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

function [net, train_loss, test_loss, stability, fit_history, r2_history, mae_history, rmse_history] = ...
    trainLSTM(net, X, T, X_test, Y_test, options, input_scale, y_mins, y_maxs, low, high, time_train, time_test)
    
    num_samples = size(X, 2);
    num_batches = ceil(num_samples / options.miniBatchSize);
    
    % Initialize tracking variables
    train_loss = zeros(1, options.maxEpochs);
    test_loss = zeros(1, options.maxEpochs);
    stability = false(1, options.maxEpochs);
    
    fit_history = zeros(3, options.maxEpochs);
    r2_history = zeros(3, options.maxEpochs);
    mae_history = zeros(3, options.maxEpochs);
    rmse_history = zeros(3, options.maxEpochs);
    
    best_loss = inf;
    patience_counter = 0;
    best_net = net;
    
    for epoch = 1:options.maxEpochs
        % Shuffle data
        idx = randperm(num_samples);
        X = X(:, idx);
        T = T(:, idx);
        
        epoch_loss = 0;
        
        % Mini-batch processing
        for batch = 1:num_batches
            batch_idx = (batch-1)*options.miniBatchSize + 1 : min(batch*options.miniBatchSize, num_samples);
            X_batch = X(:, batch_idx);
            T_batch = T(:, batch_idx);
            
            [loss, grads] = lstmForwardBackward(net, X_batch, T_batch, input_scale, options.lambda);
            
            % Gradient clipping
            fields = fieldnames(grads);
            for k = 1:numel(fields)
                field = fields{k};
                grad_norm = norm(grads.(field)(:));
                if grad_norm > options.gradClipThreshold
                    grads.(field) = grads.(field) * (options.gradClipThreshold/grad_norm);
                end
            end
            
            % Update weights
            net = updateWeights(net, grads, options.learningRate);
            
            epoch_loss = epoch_loss + loss * length(batch_idx) / num_samples;
        end
        
        % Check stability
        stability(epoch) = checkStability(net, input_scale);
        train_loss(epoch) = epoch_loss;
        
        % Test evaluation
        test_pred = predictStableLSTM(net, X_test);
        test_loss(epoch) = mean(mean((test_pred - Y_test).^2));
        
        % Calculate metrics
        for i = 1:3
            pred = linear_interpolation(test_pred(i,:), low, high, y_mins{i}, y_maxs{i});
            true = linear_interpolation(Y_test(i,:), low, high, y_mins{i}, y_maxs{i});
            metrics = computeMetrics(true(:), pred(:));
            
            fit_history(i, epoch) = metrics.FIT;
            r2_history(i, epoch) = metrics.R2;
            mae_history(i, epoch) = metrics.MAE;
            rmse_history(i, epoch) = metrics.RMSE;
        end
        
        % Early stopping check
        if test_loss(epoch) < best_loss
            best_loss = test_loss(epoch);
            patience_counter = 0;
            best_net = net;
        else
            patience_counter = patience_counter + 1;
            if patience_counter >= options.patience
                if options.verbose
                    fprintf('Early stopping at epoch %d\n', epoch);
                end
                net = best_net;
                break;
            end
        end
        
        % Display progress
        if options.verbose && (mod(epoch, 10) == 0 || epoch == 1)
            fprintf('Epoch %d/%d - Loss: %.4f | Test MSE: %.4f | ', ...
                    epoch, options.maxEpochs, epoch_loss, test_loss(epoch));
            fprintf('FIT: [%.2f, %.2f, %.2f] | ', ...
                    fit_history(1, epoch), fit_history(2, epoch), fit_history(3, epoch));
            fprintf('R²: [%.4f, %.4f, %.4f] | Stable: %d\n', ...
                    r2_history(1, epoch), r2_history(2, epoch), r2_history(3, epoch), stability(epoch));
        end
    end
    
    % Trim unused epochs if early stopping occurred
    if epoch < options.maxEpochs
        train_loss = train_loss(1:epoch);
        test_loss = test_loss(1:epoch);
        stability = stability(1:epoch);
        fit_history = fit_history(:,1:epoch);
        r2_history = r2_history(:,1:epoch);
        mae_history = mae_history(:,1:epoch);
        rmse_history = rmse_history(:,1:epoch);
    end
end

function [loss, grads] = lstmForwardBackward(net, X, Y, input_scale, lambda)
    % Forward pass
    [~, ~, ~, ~, h, ~] = lstmForward(net, X);
    y_pred = net.Wy * h + net.by;
    
    % MSE loss
    mse_loss = mean(sum((y_pred - Y).^2, 1));
    
    % δISS constraint loss
    [iss_loss, iss_grad] = issConstraint(net, input_scale);
    
    % Total loss
    loss = mse_loss + lambda * iss_loss;
    
    % Backward pass
    grads = lstmBackward(net, X, Y, h);
    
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
end

function [f, i, o, c, h, c_tilde] = lstmForward(net, X)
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
end

function grads = lstmBackward(net, X, Y, h)
    T = size(X, 2);
    n = size(net.Wf, 1);
    
    % Initialize gradients
    grads = struct();
    grads.Wy = zeros(size(net.Wy));
    grads.by = zeros(size(net.by));
    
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
    
    % Output gradient
    dy = 2 * (net.Wy * h + net.by - Y) / T;
    grads.Wy = dy * h';
    grads.by = sum(dy, 2);
    
    % Initialize hidden state gradients
    dh_next = zeros(n, 1);
    dc_next = zeros(n, 1);
    
    % Backward pass through time
    for t = T:-1:1
        % Current hidden state gradient
        dh = net.Wy' * dy(:, t) + dh_next;
        
        % Output gate
        do = dh .* tanh(h(:, t));
        d_o = do .* sigmoid_derivative(o(:, t));
        
        % Cell state gradient
        dc = dh .* o(:, t) .* tanh_derivative(c(:, t)) + dc_next;
        
        % Forget gate
        if t > 1
            df = dc .* c(:, t-1);
        else
            df = dc .* zeros(size(c(:, 1)));
        end
        d_f = df .* sigmoid_derivative(f(:, t));
        
        % Input gate
        di = dc .* c_tilde(:, t);
        d_i = di .* sigmoid_derivative(i(:, t));
        
        % Cell input
        dc_tilde = dc .* i(:, t);
        d_c_tilde = dc_tilde .* tanh_derivative(c_tilde(:, t));
        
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
end

function net = updateWeights(net, grads, lr)
    fields = fieldnames(grads);
    for k = 1:numel(fields)
        field = fields{k};
        if ~isempty(grads.(field))
            net.(field) = net.(field) - lr * grads.(field);
        end
    end
end

function isStable = checkStability(net, input_scale)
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
    try
        % Calculate constraint terms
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
        
        % Penalize violations
        loss = max(score1 - score2, 0) + max(score2 - 1, 0);
        
        % Numerical gradients if constraint is violated
        grad = struct();
        if loss > 0
            grad = computeNumericalGradients(net, input_scale);
        end
    catch
        loss = 1e6;
        grad = struct();
    end
end

function grad = computeNumericalGradients(net, input_scale)
    grad = struct();
    epsilon = 1e-6;
    params = {'Wf', 'Wi', 'Wc', 'Wo', 'Uf', 'Ui', 'Uc', 'Uo', 'bf', 'bi', 'bc', 'bo'};
    
    for k = 1:length(params)
        param = params{k};
        original_value = net.(param);
        grad.(param) = zeros(size(original_value));
        
        for i = 1:numel(original_value)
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

function loss = issConstraintSimple(net, input_scale)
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

function y_pred = predictStableLSTM(net, X)
    [~, ~, ~, ~, h, ~] = lstmForward(net, X);
    y_pred = net.Wy * h + net.by;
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
end

function y = sigmoid(x)
    y = 1 ./ (1 + exp(-x));
end

function y = sigmoid_derivative(x)
    y = x .* (1 - x);
end

function y = tanh_derivative(x)
    y = 1 - x.^2;
end

function plotTrainingResults(time_train, time_test, lag, yy1, yy2, yy3, ...
                            yy1test, yy2test, yy3test, train_pred, test_pred, ...
                            train_loss, test_loss, fit_history, r2_history, stability)
    % Prediction vs Actual - Training Data
    figure('Position', [100, 100, 1200, 800]);
    subplot(3,1,1);
    plot(time_train(lag+1:end), yy1(lag+1:end), 'r-', 'LineWidth', 1.5); hold on;
    plot(time_train(lag+1:end), train_pred(1,:), 'b--', 'LineWidth', 1.5);
    xlabel('Time (s)'); ylabel('Output 1'); title('Training Data - Output 1');
    legend('Actual', 'Predicted', 'Location', 'best'); grid on;
    
    subplot(3,1,2);
    plot(time_train(lag+1:end), yy2(lag+1:end), 'r-', 'LineWidth', 1.5); hold on;
    plot(time_train(lag+1:end), train_pred(2,:), 'b--', 'LineWidth', 1.5);
    xlabel('Time (s)'); ylabel('Output 2'); title('Training Data - Output 2');
    legend('Actual', 'Predicted', 'Location', 'best'); grid on;
    
    subplot(3,1,3);
    plot(time_train(lag+1:end), yy3(lag+1:end), 'r-', 'LineWidth', 1.5); hold on;
    plot(time_train(lag+1:end), train_pred(3,:), 'b--', 'LineWidth', 1.5);
    xlabel('Time (s)'); ylabel('Output 3'); title('Training Data - Output 3');
    legend('Actual', 'Predicted', 'Location', 'best'); grid on;
    
    % Prediction vs Actual - Test Data
    figure('Position', [100, 100, 1200, 800]);
    subplot(3,1,1);
    plot(time_test(lag+1:end), yy1test(lag+1:end), 'r-', 'LineWidth', 1.5); hold on;
    plot(time_test(lag+1:end), test_pred(1,:), 'b--', 'LineWidth', 1.5);
    xlabel('Time (s)'); ylabel('Output 1'); title('Test Data - Output 1');
    legend('Actual', 'Predicted', 'Location', 'best'); grid on;
    
    subplot(3,1,2);
    plot(time_test(lag+1:end), yy2test(lag+1:end), 'r-', 'LineWidth', 1.5); hold on;
    plot(time_test(lag+1:end), test_pred(2,:), 'b--', 'LineWidth', 1.5);
    xlabel('Time (s)'); ylabel('Output 2'); title('Test Data - Output 2');
    legend('Actual', 'Predicted', 'Location', 'best'); grid on;
    
    subplot(3,1,3);
    plot(time_test(lag+1:end), yy3test(lag+1:end), 'r-', 'LineWidth', 1.5); hold on;
    plot(time_test(lag+1:end), test_pred(3,:), 'b--', 'LineWidth', 1.5);
    xlabel('Time (s)'); ylabel('Output 3'); title('Test Data - Output 3');
    legend('Actual', 'Predicted', 'Location', 'best'); grid on;
    
    % Training Progress
    figure('Position', [100, 100, 1200, 800]);
    subplot(4,1,1);
    plot(train_loss, 'b-', 'LineWidth', 1.5); hold on;
    plot(test_loss, 'r-', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('Loss (MSE)'); title('Training Progress');
    legend('Train Loss', 'Test Loss', 'Location', 'best'); grid on;
    
    subplot(4,1,2);
    plot(fit_history(1,:), 'r-', 'LineWidth', 1.5); hold on;
    plot(fit_history(2,:), 'g-', 'LineWidth', 1.5);
    plot(fit_history(3,:), 'b-', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('FIT Index'); title('FIT Index Over Time'); 
    legend('Output 1', 'Output 2', 'Output 3', 'Location', 'best'); grid on;
    
    subplot(4,1,3);
    plot(r2_history(1,:), 'r-', 'LineWidth', 1.5); hold on;
    plot(r2_history(2,:), 'g-', 'LineWidth', 1.5);
    plot(r2_history(3,:), 'b-', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('R²'); title('R² Over Time');
    legend('Output 1', 'Output 2', 'Output 3', 'Location', 'best'); grid on;
    
    subplot(4,1,4);
    stairs(stability, 'k-', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('Stable (1/0)'); title('Stability Over Time'); 
    grid on; ylim([-0.1 1.1]);
end

function analyzeStability(net, input_scale)
    if checkStability(net, input_scale)
        disp('Network is δISS stable!');
        
        % Calculate stability parameters
        sigma_f = sigmoid(norm([net.Wf * input_scale, net.Uf, net.bf], 'inf'));
        sigma_i = sigmoid(norm([net.Wi * input_scale, net.Ui, net.bi], 'inf'));
        sigma_o = sigmoid(norm([net.Wo * input_scale, net.Uo, net.bo], 'inf'));
        sigma_c = tanh(norm([net.Wc * input_scale, net.Uc, net.bc], 'inf'));
        
        fprintf('Stability parameters:\n');
        fprintf('  σ_f: %.4f\n', sigma_f);
        fprintf('  σ_i: %.4f\n', sigma_i);
        fprintf('  σ_o: %.4f\n', sigma_o);
        fprintf('  σ_c: %.4f\n', sigma_c);
        
        % Weight visualization
        figure('Position', [100, 100, 1200, 800]);
        subplot(2,2,1);
        imagesc([net.Wi; net.Wf; net.Wc; net.Wo]); 
        colorbar; title('Input Weights (All Gates)');
        xlabel('Input Dimension'); ylabel('Hidden Units');
        
        subplot(2,2,2);
        imagesc([net.Ui; net.Uf; net.Uc; net.Uo]); 
        colorbar; title('Recurrent Weights (All Gates)');
        xlabel('Hidden Units'); ylabel('Hidden Units');
        
        subplot(2,2,3);
        bar([norm(net.Wi,'fro'), norm(net.Wf,'fro'), norm(net.Wc,'fro'), norm(net.Wo,'fro')]);
        title('Frobenius Norm of Input Weight Matrices');
        xticklabels({'Input Gate', 'Forget Gate', 'Cell State', 'Output Gate'});
        
        subplot(2,2,4);
        bar([norm(net.Ui,'fro'), norm(net.Uf,'fro'), norm(net.Uc,'fro'), norm(net.Uo,'fro')]);
        title('Frobenius Norm of Recurrent Weight Matrices');
        xticklabels({'Input Gate', 'Forget Gate', 'Cell State', 'Output Gate'});
    else
        disp('Network is not δISS stable.');
    end
end

function saveModel(net, u1_min, u1_max, u2_min, u2_max, u3_min, u3_max, ...
                  y1_min, y1_max, y2_min, y2_max, y3_min, y3_max, ...
                  low, high, metrics_train, metrics_test, ...
                  train_loss, test_loss, stability)
    % Extract weights for analysis
    Wu1 = [net.Wi; net.Wf; net.Wc; net.Wo];  % Combined input weights
    WR1 = [net.Ui; net.Uf; net.Uc; net.Uo];  % Combined recurrent weights
    b1 = [net.bi; net.bf; net.bc; net.bo];   % Combined biases
    Wy = net.Wy;  % Output weights
    by = net.by;  % Output bias
    
    % Save all variables
    save('mimo_lstm_optimized_model.mat', 'net', 'Wu1', 'WR1', 'b1', 'Wy', 'by', ...
         'u1_min', 'u1_max', 'u2_min', 'u2_max', 'u3_min', 'u3_max', ...
         'y1_min', 'y1_max', 'y2_min', 'y2_max', 'y3_min', 'y3_max', ...
         'low', 'high', 'metrics_train', 'metrics_test', ...
         'train_loss', 'test_loss', 'stability', '-v7.3');
    
    disp('Model saved as "mimo_lstm_optimized_model.mat"');
end
end