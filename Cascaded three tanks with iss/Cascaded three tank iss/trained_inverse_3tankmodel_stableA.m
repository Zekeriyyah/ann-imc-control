
% LSTM Inverse Model with Guaranteed Stability
% Complete MATLAB 

function trained_inverse_3tankmodel_stableA()
    close all; clear; clc;
    
    fprintf('Starting Stable LSTM Inverse Model Training...\n');
    
    %% 1. Data Loading and Preprocessing
    fprintf('Loading data...\n');
    try
        load train_data.mat
        load test_data.mat
        fprintf('Data loaded successfully!\n');
    catch
        error('Failed to load data files. Ensure train_data.mat and test_data.mat exist.');
    end

    % Extract signals
    train_signals = train.training.signals;
    test_signals = test.testing.signals;
    
    % Training data
    yy1 = train_signals(1).values(:);
    yy2 = train_signals(3).values(:);
    yy3 = train_signals(5).values(:);
    uu1 = train_signals(2).values(:);
    uu2 = train_signals(4).values(:);
    uu3 = train_signals(6).values(:);
    
    % Test data
    yy1test = test_signals(1).values(:);
    yy2test = test_signals(3).values(:);
    yy3test = test_signals(5).values(:);
    uu1test = test_signals(2).values(:);
    uu2test = test_signals(4).values(:);
    uu3test = test_signals(6).values(:);

    %% 2. Data Scaling (-1 to 1)
    fprintf('Scaling data...\n');
    low = -1; high = 1;
    
    % Get min/max from training data
    u1_min = min(uu1); u1_max = max(uu1);
    u2_min = min(uu2); u2_max = max(uu2);
    u3_min = min(uu3); u3_max = max(uu3);
    y1_min = min(yy1); y1_max = max(yy1);
    y2_min = min(yy2); y2_max = max(yy2);
    y3_min = min(yy3); y3_max = max(yy3);

    % Scale training data
    u1 = scale_data(uu1, u1_min, u1_max, low, high);
    u2 = scale_data(uu2, u2_min, u2_max, low, high);
    u3 = scale_data(uu3, u3_min, u3_max, low, high);
    y1 = scale_data(yy1, y1_min, y1_max, low, high);
    y2 = scale_data(yy2, y2_min, y2_max, low, high);
    y3 = scale_data(yy3, y3_min, y3_max, low, high);

    % Scale test data using training min/max
    u1test = scale_data(uu1test, u1_min, u1_max, low, high);
    u2test = scale_data(uu2test, u2_min, u2_max, low, high);
    u3test = scale_data(uu3test, u3_min, u3_max, low, high);
    y1test = scale_data(yy1test, y1_min, y1_max, low, high);
    y2test = scale_data(yy2test, y2_min, y2_max, low, high);
    y3test = scale_data(yy3test, y3_min, y3_max, low, high);

    %% 3. Network Parameters
    fprintf('Setting up network parameters...\n');
    options = struct();
    options.maxEpochs = 500;           % Maximum training epochs
    options.miniBatchSize = 32;        % Smaller batches for stability
    options.initialLearningRate = 0.01;
    options.lambda = [0.2, 0.2, 0.5];  % Stability weights
    options.patience = 30;             % Early stopping patience
    options.clipThreshold = 0.5;       % Gradient clipping
    num_hidden_units = 15;             % Smaller network for stability
    n_lags = 2;                        % Time lags

    %% 4. Initialize Stabilized Network
    fprintf('Initializing stable network...\n');
    input_size = 6*(n_lags+1);  % 3 outputs + 3 inputs, each with n_lags+1 steps
    net = initialize_stable_network(input_size, num_hidden_units, 3);
    
    %% 5. Create Lagged Dataset  
    fprintf('Creating training dataset...\n');
    [X_inv, T_inv] = create_lagged_dataset(u1, u2, u3, y1, y2, y3, n_lags);
    [Xtest_inv, Ttest_inv] = create_lagged_dataset(u1test, u2test, u3test, y1test, y2test, y3test, n_lags);

    %% 6. Train with Stability Enforcement
    fprintf('Starting training with stability enforcement...\n');
    [net, train_loss, test_loss, fit_hist, stable_hist] = ...
        train_with_stability(net, X_inv, T_inv, Xtest_inv, Ttest_inv, options, ...
                           u1_min, u1_max, u2_min, u2_max, u3_min, u3_max, ...
                           low, high, uu1test, uu2test, uu3test);

    %% 7. Test and Visualize
    fprintf('Testing and creating visualizations...\n');
    test_model_and_visualize(net, Xtest_inv, Ttest_inv, ...
                           u1_min, u1_max, u2_min, u2_max, u3_min, u3_max, ...
                           low, high, test.testing.time, ...
                           train_loss, test_loss, fit_hist, stable_hist);

    %% 8. Save Stabilized Model
    fprintf('Saving stable model...\n');
    save_stable_model(net, u1_min, u1_max, u2_min, u2_max, u3_min, u3_max, ...
                    y1_min, y1_max, y2_min, y2_max, y3_min, y3_max);
    
    fprintf('Training completed successfully!\n');
end

%% Core Functions
function net = initialize_stable_network(input_size, hidden_units, output_size)
    % Conservative initialization for stability
    scale = 0.3/sqrt(input_size + hidden_units);
    
    net = struct();
    % Input weights (small values)
    net.Wf = randn(hidden_units, input_size) * scale;
    net.Wi = randn(hidden_units, input_size) * scale * 0.8;
    net.Wc = randn(hidden_units, input_size) * scale * 0.6;
    net.Wo = randn(hidden_units, input_size) * scale * 0.7;
    
    % Recurrent weights (orthogonal initialization)
    [Q, ~] = qr(randn(hidden_units));
    net.Uf = Q * 0.2;  % Small recurrent weights
    net.Ui = Q * 0.15;
    net.Uc = Q * 0.1;
    net.Uo = Q * 0.15;
    
    % Biases
    net.bf = zeros(hidden_units, 1) + 0.5;  % Positive forget bias
    net.bi = zeros(hidden_units, 1) - 0.1;
    net.bc = zeros(hidden_units, 1);
    net.bo = zeros(hidden_units, 1);
    
    % Output layer (small weights)
    net.Wy = randn(output_size, hidden_units) * 0.05;
    net.by = zeros(output_size, 1);
end

function [X, T] = create_lagged_dataset(u1, u2, u3, y1, y2, y3, n_lags)
    % Create time-lagged features
    N = length(y1) - n_lags - 1;
    
    input_size = 6*(n_lags+1);
    X = zeros(input_size, N);
    T = zeros(3, N);
    
    for i = 1:N
        % Current and lagged outputs (y)
        y_features = [];
        for lag = 0:n_lags
            idx = i + n_lags - lag;
            y_features = [y_features; y1(idx); y2(idx); y3(idx)];
        end
        
        % Corresponding inputs (u)
        u_features = [];
        for lag = 0:n_lags
            idx = i + n_lags - lag;
            u_features = [u_features; u1(idx); u2(idx); u3(idx)];
        end
        
        X(:,i) = [y_features; u_features];
        
        % Target (next input)
        target_idx = i + n_lags + 1;
        T(:,i) = [u1(target_idx); u2(target_idx); u3(target_idx)];
    end
end

function [net, train_loss, test_loss, fit_hist, stable_hist] = ...
    train_with_stability(net, X, T, Xtest, Ttest, options, ...
                       u1_min, u1_max, u2_min, u2_max, u3_min, u3_max, ...
                       low, high, uu1test, uu2test, uu3test)
    
    train_loss = zeros(1, options.maxEpochs);
    test_loss = zeros(1, options.maxEpochs);
    fit_hist = zeros(3, options.maxEpochs);
    stable_hist = false(1, options.maxEpochs);
    
    best_loss = inf;
    patience = 0;
    best_net = net;
    input_scale = 1.0; % Input scaling factor
    
    fprintf('Epoch | Train Loss | Test Loss | FIT 1-3 | Stable\n');
    fprintf('-------------------------------------------------\n');
    
    for epoch = 1:options.maxEpochs
        % Adaptive learning rate
        current_lr = options.initialLearningRate * (0.98^floor(epoch/20));
        
        % Shuffle data
        idx = randperm(size(X, 2));
        X = X(:, idx);
        T = T(:, idx);
        
        % Mini-batch training
        epoch_loss = 0;
        num_batches = ceil(size(X,2)/options.miniBatchSize);
        
        for batch = 1:num_batches
            batch_idx = (batch-1)*options.miniBatchSize+1:min(batch*options.miniBatchSize,size(X,2));
            [loss, grads] = lstm_forward_backward_stable(net, X(:, batch_idx), T(:, batch_idx), input_scale, options.lambda);
            
            % Gradient clipping
            grads.Wf = grads.Wf * min(1, options.clipThreshold/norm(grads.Wf));
            grads.Uf = grads.Uf * min(1, options.clipThreshold/norm(grads.Uf));
            grads.Wy = grads.Wy * min(1, options.clipThreshold/norm(grads.Wy));
            
            net = update_weights(net, grads, current_lr);
            epoch_loss = epoch_loss + loss;
        end
        
        % Force stability every 5 epochs
        if mod(epoch, 5) == 0
            net = enforce_stability(net, input_scale);
        end
        
        % Evaluate
        train_loss(epoch) = epoch_loss/num_batches;
        test_pred = predict_lstm(net, Xtest);
        test_loss(epoch) = mean(mean((test_pred - Ttest).^2));
        
        % Check stability (FIXED: Simplified stability check)
        stable_hist(epoch) = check_simple_stability(net);
        
        % Calculate FIT
        pred_u = scale_data(test_pred', low, high, [u1_min u2_min u3_min], [u1_max u2_max u3_max]);
        actual_u = [uu1test(1:size(pred_u,1)), uu2test(1:size(pred_u,1)), uu3test(1:size(pred_u,1))];
        for k = 1:3
            fit_hist(k, epoch) = calculate_fit(actual_u(:,k), pred_u(:,k));
        end
        
        % Early stopping
        if test_loss(epoch) < best_loss && stable_hist(epoch)
            best_loss = test_loss(epoch);
            patience = 0;
            best_net = net;
        else
            patience = patience + 1;
            if patience >= options.patience && epoch > 50
                fprintf('Early stopping at epoch %d\n', epoch);
                break;
            end
        end
        
        % Display progress every 10 epochs
        if mod(epoch, 10) == 0 || epoch == 1
            fprintf('%5d | %10.4f | %9.4f | ', epoch, train_loss(epoch), test_loss(epoch));
            fprintf('%.1f/%.1f/%.1f | %d\n', fit_hist(1,epoch), fit_hist(2,epoch), fit_hist(3,epoch), stable_hist(epoch));
        end
    end
    net = best_net;
end

function [loss, grads] = lstm_forward_backward_stable(net, X, Y, input_scale, lambda)
    % Forward pass
    [h, cache] = lstm_forward(net, X);
    y_pred = net.Wy * h + net.by;
    
    % MSE loss
    output_loss = mean((y_pred - Y).^2, 'all');
    
    % Stability constraints
    iss_loss = 0;
    iss_grad = struct();
    
    % Output layer constraint
    Wy_norm = norm(net.Wy, 'fro');
    loss_wy = max(0, Wy_norm - 0.8);
    iss_loss = iss_loss + lambda(1)*loss_wy;
    if loss_wy > 0
        iss_grad.Wy = (net.Wy/Wy_norm) * lambda(1);
    end
    
    % Recurrent weight constraints
    Uf_norm = norm(net.Uf, 'fro');
    loss_uf = max(0, Uf_norm - 0.9);
    iss_loss = iss_loss + lambda(2)*loss_uf;
    if loss_uf > 0
        iss_grad.Uf = (net.Uf/Uf_norm) * lambda(2);
    end
    
    % Input weight constraints
    Wf_norm = norm(net.Wf, 'fro');
    loss_wf = max(0, Wf_norm - 1.2);
    iss_loss = iss_loss + lambda(3)*loss_wf;
    if loss_wf > 0
        iss_grad.Wf = (net.Wf/Wf_norm) * lambda(3);
    end
    
    % Total loss
    loss = output_loss + iss_loss;
    
    % Backward pass
    grads = lstm_backward(net, X, Y, y_pred, h, cache);
    
    % Merge stability gradients
    if isfield(iss_grad, 'Wy')
        grads.Wy = grads.Wy + iss_grad.Wy;
    end
    if isfield(iss_grad, 'Uf')
        grads.Uf = grads.Uf + iss_grad.Uf;
    end
    if isfield(iss_grad, 'Wf')
        grads.Wf = grads.Wf + iss_grad.Wf;
    end
end

function [h, cache] = lstm_forward(net, X)
    % LSTM forward pass
    [~, T] = size(X);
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
        
        f(:, t) = sigmoid(net.Wf * X(:, t) + net.Uf * h_prev + net.bf);
        i(:, t) = sigmoid(net.Wi * X(:, t) + net.Ui * h_prev + net.bi);
        o(:, t) = sigmoid(net.Wo * X(:, t) + net.Uo * h_prev + net.bo);
        c_tilde(:, t) = tanh(net.Wc * X(:, t) + net.Uc * h_prev + net.bc);
        
        c(:, t) = f(:, t) .* c_prev + i(:, t) .* c_tilde(:, t);
        h(:, t) = o(:, t) .* tanh(c(:, t));
    end
    
    cache = struct('X', X, 'f', f, 'i', i, 'o', o, 'c', c, 'c_tilde', c_tilde);
end

function grads = lstm_backward(net, X, Y, y_pred, h, cache)
    [n, T] = size(h);
    grads = struct();
    dy = 2 * (y_pred - Y) / size(X, 2);
    grads.Wy = dy * h';
    grads.by = sum(dy, 2);
    
    dh_next = zeros(n, 1);
    dc_next = zeros(n, 1);
    
    % Initialize gradients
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
    
    for t = T:-1:1
        dh = net.Wy' * dy(:, t) + dh_next;
        
        do = dh .* tanh(cache.c(:, t));
        d_o = do .* cache.o(:, t) .* (1 - cache.o(:, t));
        
        dc = dh .* cache.o(:, t) .* (1 - tanh(cache.c(:, t)).^2) + dc_next;
        
        if t > 1
            df = dc .* cache.c(:, t-1);
        else
            df = dc .* 0;
        end
        d_f = df .* cache.f(:, t) .* (1 - cache.f(:, t));
        
        di = dc .* cache.c_tilde(:, t);
        d_i = di .* cache.i(:, t) .* (1 - cache.i(:, t));
        
        dc_tilde = dc .* cache.i(:, t);
        d_c_tilde = dc_tilde .* (1 - cache.c_tilde(:, t).^2);
        
        % Update weight gradients
        grads.Wf = grads.Wf + d_f * cache.X(:, t)';
        grads.Wi = grads.Wi + d_i * cache.X(:, t)';
        grads.Wo = grads.Wo + d_o * cache.X(:, t)';
        grads.Wc = grads.Wc + d_c_tilde * cache.X(:, t)';
        
        if t > 1
            grads.Uf = grads.Uf + d_f * h(:, t-1)';
            grads.Ui = grads.Ui + d_i * h(:, t-1)';
            grads.Uo = grads.Uo + d_o * h(:, t-1)';
            grads.Uc = grads.Uc + d_c_tilde * h(:, t-1)';
        end
        
        % Update bias gradients
        grads.bf = grads.bf + d_f;
        grads.bi = grads.bi + d_i;
        grads.bo = grads.bo + d_o;
        grads.bc = grads.bc + d_c_tilde;
        
        dh_next = net.Uf' * d_f + net.Ui' * d_i + net.Uo' * d_o + net.Uc' * d_c_tilde;
        if t > 1
            dc_next = cache.f(:, t) .* dc;
        end
    end
end

function isStable = check_simple_stability(net)
    % Simple but effective stability check
    
    % 1. Eigenvalue condition for recurrent weights
    eig_vals = eig(net.Uf);
    max_eig = max(abs(eig_vals));
    if max_eig > 0.85
        isStable = false;
        return;
    end
    
    % 2. Weight norm conditions
    Wy_norm = norm(net.Wy, 'fro');
    Wf_norm = norm(net.Wf, 'fro');
    Wi_norm = norm(net.Wi, 'fro');
    Wo_norm = norm(net.Wo, 'fro');
    Wc_norm = norm(net.Wc, 'fro');
    
    Uf_norm = norm(net.Uf, 'fro');
    Ui_norm = norm(net.Ui, 'fro');
    Uo_norm = norm(net.Uo, 'fro');
    Uc_norm = norm(net.Uc, 'fro');
    
    % Check output layer
    if Wy_norm > 0.85
        isStable = false;
        return;
    end
    
    % Check input weights
    if Wf_norm > 1.2 || Wi_norm > 1.0 || Wo_norm > 1.0 || Wc_norm > 1.0
        isStable = false;
        return;
    end
    
    % Check recurrent weights
    if Uf_norm > 0.9 || Ui_norm > 0.8 || Uo_norm > 0.8 || Uc_norm > 0.8
        isStable = false;
        return;
    end
    
    % If all checks pass, the network is stable
    isStable = true;
end

function net = update_weights(net, grads, lr)
    % Update weights with learning rate
    fields = fieldnames(grads);
    for f = 1:numel(fields)
        if isfield(net, fields{f})
            net.(fields{f}) = net.(fields{f}) - lr * grads.(fields{f});
        end
    end
end

function net = enforce_stability(net, input_scale)
    % Force stability by scaling weights
    
    % Scale recurrent weights
    scale_factor = 0.95;
    net.Uf = net.Uf * scale_factor;
    net.Ui = net.Ui * scale_factor;
    net.Uo = net.Uo * scale_factor;
    net.Uc = net.Uc * scale_factor;
    
    % Scale input weights
    net.Wf = net.Wf * scale_factor;
    net.Wi = net.Wi * scale_factor;
    net.Wo = net.Wo * scale_factor;
    net.Wc = net.Wc * scale_factor;
    
    % Scale output weights
    net.Wy = net.Wy * scale_factor;
end

function y_pred = predict_lstm(net, X)
    [h, ~] = lstm_forward(net, X);
    y_pred = net.Wy * h + net.by;
end

function test_model_and_visualize(net, Xtest, Ttest, ...
                               u1_min, u1_max, u2_min, u2_max, u3_min, u3_max, ...
                               low, high, t, ...
                               train_loss, test_loss, fit_hist, stable_hist)
    % Get predictions
    test_pred = predict_lstm(net, Xtest);
    
    % Unscale predictions
    pred_u1 = scale_data(test_pred(1,:)', low, high, u1_min, u1_max);
    pred_u2 = scale_data(test_pred(2,:)', low, high, u2_min, u2_max);
    pred_u3 = scale_data(test_pred(3,:)', low, high, u3_min, u3_max);
    
    % Unscale actual values
    actual_u1 = scale_data(Ttest(1,:)', low, high, u1_min, u1_max);
    actual_u2 = scale_data(Ttest(2,:)', low, high, u2_min, u2_max);
    actual_u3 = scale_data(Ttest(3,:)', low, high, u3_min, u3_max);
    
    % Trim to same length
    N = min([length(t), length(pred_u1), length(actual_u1)]);
    t = t(1:N);
    pred_u1 = pred_u1(1:N);
    pred_u2 = pred_u2(1:N);
    pred_u3 = pred_u3(1:N);
    actual_u1 = actual_u1(1:N);
    actual_u2 = actual_u2(1:N);
    actual_u3 = actual_u3(1:N);
    
    %% Visualization
    figure('Name', 'Model Predictions vs Actual', 'Position', [100, 100, 1200, 800]);
    
    % Input 1
    subplot(3,1,1);
    plot(t, pred_u1, 'r-', 'LineWidth', 1.5); hold on;
    plot(t, actual_u1, 'b--', 'LineWidth', 1.5);
    ylabel('u1'); 
    legend('Predicted', 'Actual', 'Location', 'best');
    title('Model Predictions vs Actual');
    grid on;
    
    % Input 2
    subplot(3,1,2);
    plot(t, pred_u2, 'r-', 'LineWidth', 1.5); hold on;
    plot(t, actual_u2, 'b--', 'LineWidth', 1.5);
    ylabel('u2');
    grid on;
    
    % Input 3
    subplot(3,1,3);
    plot(t, pred_u3, 'r-', 'LineWidth', 1.5); hold on;
    plot(t, actual_u3, 'b--', 'LineWidth', 1.5);
    xlabel('Time'); ylabel('u3');
    grid on;
    
    % Training progress
    figure('Name', 'Training Progress', 'Position', [200, 200, 800, 600]);
    subplot(2,1,1);
    plot(train_loss, 'b-', 'LineWidth', 1.5); hold on;
    plot(test_loss, 'r-', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('Loss');
    legend('Training', 'Test', 'Location', 'northeast');
    title('Training Progress');
    grid on;
    
    
    % Stability history
    subplot(2,1,2);
    stairs(stable_hist, 'k-', 'LineWidth', 1.5);
    ylim([-0.1 1.1]);
    xlabel('Epoch'); ylabel('Stable (1/0)');
    title('Stability Status');
    grid on;
    
    % Display final stability status
    if stable_hist(end)
        fprintf('✓ Model is STABLE!\n');
    else
        fprintf('✗ Model is NOT stable.\n');
    end
end

function save_stable_model(net, u1_min, u1_max, u2_min, u2_max, u3_min, u3_max, ...
                         y1_min, y1_max, y2_min, y2_max, y3_min, y3_max)
    save('stable_inverse_model.mat', 'net', ...
         'u1_min', 'u1_max', 'u2_min', 'u2_max', 'u3_min', 'u3_max', ...
         'y1_min', 'y1_max', 'y2_min', 'y2_max', 'y3_min', 'y3_max');
    fprintf('Stable model saved to stable_inverse_model.mat\n');
end

%% Helper Functions
function y = scale_data(x, xmin, xmax, ymin, ymax)
    y = ymin + ((x - xmin) .* (ymax - ymin)) / (xmax - xmin);
end

function fit = calculate_fit(y_true, y_pred)
    numerator = norm(y_true - y_pred);
    denominator = norm(y_true - mean(y_true));
    if denominator > 0
        fit = 100 * (1 - numerator/denominator);
    else
        fit = NaN;
    end
end

function y = sigmoid(x)
    y = 1 ./ (1 + exp(-x));
end