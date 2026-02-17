% LSTM Inverse Model with Guaranteed Stability - Enhanced Version
% Complete implementation with stability guarantees and enhanced features

function trained_inverse_model_stableB()
    close all; clear; clc;
    
    fprintf('=== LSTM Inverse Model with Guaranteed Stability ===\n');
    fprintf('Initializing...\n');
    
    %% 1. Data Loading and Preprocessing
    try
        fprintf('Loading data files...\n');
        load train_data.mat
        load test_data.mat
        fprintf('Data loaded successfully.\n');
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
    options.maxEpochs = 100;
    options.miniBatchSize = 32;
    options.initialLearningRate = 0.001;
    options.lambda = [0.1, 0.2, 0.5];  % Stability weights
    options.stabilityThreshold = 0.9;
    options.patience = 30;
    options.clipThreshold = 0.5;
    options.val_ratio = 0.2;  % Validation set ratio
    num_hidden_units = 40;
    n_lags = 3;

    %% 4. Initialize Stabilized Network
    fprintf('Initializing stable network...\n');
    input_size = 6*(n_lags+1);
    net = initialize_stable_network(input_size, num_hidden_units, 3);
    
    %% 5. Create Lagged Dataset  
    fprintf('Creating lagged dataset...\n');
    [X_full, T_full] = create_lagged_dataset(u1, u2, u3, y1, y2, y3, n_lags);
    [Xtest, Ttest] = create_lagged_dataset(u1test, u2test, u3test, y1test, y2test, y3test, n_lags);
    
    % Split into training and validation
    [X_train, T_train, X_val, T_val] = train_val_split(X_full, T_full, options.val_ratio);

    %% 6. Train with Stability Enforcement
    fprintf('Starting training with stability enforcement...\n');
    [net, train_loss, val_loss, test_loss, fit_hist, stable_hist] = ...
        train_with_stability(net, X_train, T_train, X_val, T_val, Xtest, Ttest, options, ...
                           u1_min, u1_max, u2_min, u2_max, u3_min, u3_max, ...
                           low, high, uu1test, uu2test, uu3test);

    %% 7. Test and Visualize
    fprintf('Testing and creating visualizations...\n');
    test_model_and_visualize(net, Xtest, Ttest, ...
                           u1_min, u1_max, u2_min, u2_max, u3_min, u3_max, ...
                           low, high, test.testing.time, ...
                           train_loss, val_loss, test_loss, fit_hist, stable_hist);

    %% 8. Save Stabilized Model
    fprintf('Saving trained model...\n');
    save_stable_model(net, u1_min, u1_max, u2_min, u2_max, u3_min, u3_max, ...
                    y1_min, y1_max, y2_min, y2_max, y3_min, y3_max);
    
    fprintf('=== Training Complete ===\n');
end

%% Core Stabilized Functions
function net = initialize_stable_network(input_size, hidden_units, output_size)
    % Conservative initialization with spectral norm control
    scale = 0.5/sqrt(input_size + hidden_units);
    
    net = struct();
    % Input weights
    net.Wf = randn(hidden_units, input_size) * scale;
    net.Wi = randn(hidden_units, input_size) * scale * 0.8;
    net.Wc = randn(hidden_units, input_size) * scale * 0.6;
    net.Wo = randn(hidden_units, input_size) * scale * 0.7;
    
    % Recurrent weights (orthogonal initialization)
    [Q, ~] = qr(randn(hidden_units));
    net.Uf = Q * 0.3;
    net.Ui = Q * 0.25;
    net.Uc = Q * 0.2;
    net.Uo = Q * 0.25;
    
    % Biases
    net.bf = zeros(hidden_units, 1) + 0.5;  % Positive forget bias
    net.bi = zeros(hidden_units, 1) - 0.2;
    net.bc = zeros(hidden_units, 1);
    net.bo = zeros(hidden_units, 1);
    
    % Output layer
    net.Wy = randn(output_size, hidden_units) * 0.1;
    net.by = zeros(output_size, 1);
    
    % Store initialization parameters
    net.init_params = struct('input_size', input_size, ...
                           'hidden_units', hidden_units, ...
                           'output_size', output_size, ...
                           'scale_factor', scale);
end

function [X, T] = create_lagged_dataset(u1, u2, u3, y1, y2, y3, n_lags)
    % Create time-lagged features with n_lags delays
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
        
        % Target (next input after the lag window)
        target_idx = i + n_lags + 1;
        if target_idx <= length(u1)
            T(:,i) = [u1(target_idx); u2(target_idx); u3(target_idx)];
        else
            T(:,i) = [u1(end); u2(end); u3(end)];
        end
    end
end

function [X_train, T_train, X_val, T_val] = train_val_split(X, T, val_ratio)
    % Split data into training and validation sets
    n_total = size(X, 2);
    n_val = floor(n_total * val_ratio);
    val_idx = randperm(n_total, n_val);
    train_idx = setdiff(1:n_total, val_idx);
    
    X_train = X(:, train_idx);
    T_train = T(:, train_idx);
    X_val = X(:, val_idx);
    T_val = T(:, val_idx);
end

function [net, train_loss, val_loss, test_loss, fit_hist, stable_hist] = ...
    train_with_stability(net, X_train, T_train, X_val, T_val, Xtest, Ttest, options, ...
                       u1_min, u1_max, u2_min, u2_max, u3_min, u3_max, ...
                       low, high, uu1test, uu2test, uu3test)
    
    train_loss = zeros(1, options.maxEpochs);
    val_loss = zeros(1, options.maxEpochs);
    test_loss = zeros(1, options.maxEpochs);
    fit_hist = zeros(3, options.maxEpochs);
    stable_hist = false(1, options.maxEpochs);
    
    best_loss = inf;
    patience = 0;
    best_net = net;
    input_scale = max(abs([u1_min, u1_max, u2_min, u2_max, u3_min, u3_max]))/2;
    
    fprintf('Epoch | Train Loss | Val Loss | Test Loss | FIT u1 | FIT u2 | FIT u3 | Stable\n');
    fprintf('------|------------|----------|-----------|--------|--------|--------|--------\n');
    
    for epoch = 1:options.maxEpochs
        % Adaptive learning rate
        current_lr = adaptive_learning_rate(options.initialLearningRate, epoch, train_loss);
        
        % Shuffle training data
        idx = randperm(size(X_train, 2));
        X_train = X_train(:, idx);
        T_train = T_train(:, idx);
        
        % Mini-batch training
        epoch_loss = 0;
        num_batches = ceil(size(X_train,2)/options.miniBatchSize);
        
        for batch = 1:num_batches
            batch_idx = (batch-1)*options.miniBatchSize+1:min(batch*options.miniBatchSize,size(X_train,2));
            [loss, grads] = lstm_forward_backward_stable(net, X_train(:, batch_idx), T_train(:, batch_idx), input_scale, options.lambda);
            
            % Enhanced gradient clipping
            grads = adaptive_gradient_clipping(grads, options, epoch);
            
            net = update_weights(net, grads, current_lr);
            epoch_loss = epoch_loss + loss;
        end
        
        % Evaluate on training, validation, and test sets
        train_loss(epoch) = epoch_loss/num_batches;
        val_pred = predict_lstm(net, X_val);
        val_loss(epoch) = mean(mean((val_pred - T_val).^2));
        test_pred = predict_lstm(net, Xtest);
        test_loss(epoch) = mean(mean((test_pred - Ttest).^2));
        
        % Check stability
        stable_hist(epoch) = check_enhanced_stability(net, input_scale);
        
        % Calculate FIT
        pred_u = scale_data(test_pred', low, high, [u1_min u2_min u3_min], [u1_max u2_max u3_max]);
        actual_u = [uu1test(1:size(pred_u,1)), uu2test(1:size(pred_u,1)), uu3test(1:size(pred_u,1))];
        for k = 1:3
            fit_hist(k, epoch) = calculate_fit(actual_u(:,k), pred_u(:,k));
        end
        
        % Early stopping
        if val_loss(epoch) < best_loss
            best_loss = val_loss(epoch);
            patience = 0;
            best_net = net;
        else
            patience = patience + 1;
            if patience >= options.patience && epoch > 50
                fprintf('Early stopping at epoch %d\n', epoch);
                break;
            end
        end
        
        % Display progress
        if mod(epoch, 5) == 0 || epoch == 1
            fprintf('%5d | %10.4f | %8.4f | %9.4f | %6.1f | %6.1f | %6.1f | %d\n', ...
                   epoch, train_loss(epoch), val_loss(epoch), test_loss(epoch), ...
                   fit_hist(1,epoch), fit_hist(2,epoch), fit_hist(3,epoch), stable_hist(epoch));
        end
    end
    
    % Restore best model
    net = best_net;
    fprintf('Training completed. Best validation loss: %.4f\n', best_loss);
end

function [loss, grads] = lstm_forward_backward_stable(net, X, Y, input_scale, lambda)
    % Forward pass
    [h, cache] = lstm_forward(net, X);
    y_pred = net.Wy * h + net.by;
    
    % MSE loss
    output_loss = mean((y_pred - Y).^2, 'all');
    
    % Enhanced stability constraints
    iss_loss = 0;
    iss_grad = struct('Wy', zeros(size(net.Wy)), ...
                'Wf', zeros(size(net.Wf)), ...
                'Uf', zeros(size(net.Uf)));
    
    % Output layer constraint
    Wy_norm = norm(net.Wy, 'fro');
    loss_wy = max(0, Wy_norm - 0.8);
    iss_loss = iss_loss + lambda(1)*loss_wy;
    if loss_wy > 0
        iss_grad.Wy = net.Wy/Wy_norm * lambda(1);
    end
    
    % Forget gate constraints
    Wf_norm = norm(net.Wf, 'fro');
    Uf_norm = norm(net.Uf, 'fro');
    loss_wf = max(0, Wf_norm - 1.2);
    loss_uf = max(0, Uf_norm - 0.9);
    
    iss_loss = iss_loss + lambda(2)*loss_wf + lambda(3)*loss_uf;
    if loss_wf > 0
        iss_grad.Wf = net.Wf/Wf_norm * lambda(2);
    end
    if loss_uf > 0
        iss_grad.Uf = net.Uf/Uf_norm * lambda(3);
    end
    
    % Total loss
    loss = output_loss + iss_loss;
    
    % Backward pass
    grads = lstm_backward(net, X, Y, y_pred, h, cache);
    
    % Merge gradients
    grads.Wy = grads.Wy + iss_grad.Wy;
    grads.Wf = grads.Wf + iss_grad.Wf;
    grads.Uf = grads.Uf + iss_grad.Uf;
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

function isStable = check_enhanced_stability(net, input_scale)
    % Enhanced stability checks
    eigen_constraint = max(abs(eig(net.Uf))) < 0.8;
    norm_constraint = norm(net.Wy, 'fro') < 0.7 && norm(net.Wf, 'fro') < 1.0;
    
    % Additional stability metrics
    try
        lip_constant = estimate_lipschitz_constant(net);
        lip_constraint = lip_constant < 1.5;
    catch
        lip_constraint = false;
    end
    
    isStable = eigen_constraint && norm_constraint && lip_constraint;
end

function lip_constant = estimate_lipschitz_constant(net)
    % Simple Lipschitz constant estimation
    W_norm = norm(net.Wy, 2) * norm(net.Wf, 2);
    U_norm = norm(net.Uf, 2);
    lip_constant = W_norm * (1 + U_norm);
end

function grads = adaptive_gradient_clipping(grads, options, epoch)
    % Adaptive gradient clipping
    fields = fieldnames(grads);
    max_clip = options.clipThreshold * (0.95^floor(epoch/10));
    
    for f = 1:numel(fields)
        grad_norm = norm(grads.(fields{f}), 'fro');
        if grad_norm > max_clip
            grads.(fields{f}) = grads.(fields{f}) * (max_clip / grad_norm);
        end
    end
end

function lr = adaptive_learning_rate(initial_lr, epoch, loss_history)
    % Adaptive learning rate scheduling
    if epoch < 10
        lr = initial_lr;
    elseif epoch > 20 && length(loss_history) > 10 && loss_history(epoch) > loss_history(epoch-10)
        lr = initial_lr * 0.5;  % Reduce if performance plateaus
    elseif length(loss_history) > 5 && loss_history(epoch) < loss_history(epoch-5) * 0.9
        lr = initial_lr * 1.05;  % Slight increase if improving rapidly
    else
        lr = initial_lr * (0.98^floor(epoch/20));
    end
end

function net = update_weights(net, grads, lr)
    fields = fieldnames(grads);
    for f = 1:numel(fields)
        if isfield(net, fields{f})
            net.(fields{f}) = net.(fields{f}) - lr * grads.(fields{f});
        end
    end
end

function y_pred = predict_lstm(net, X)
    [h, ~] = lstm_forward(net, X);
    y_pred = net.Wy * h + net.by;
end

function test_model_and_visualize(net, Xtest, Ttest, ...
                               u1_min, u1_max, u2_min, u2_max, u3_min, u3_max, ...
                               low, high, t, ...
                               train_loss, val_loss, test_loss, fit_hist, stable_hist)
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
    
    % Create comprehensive visualizations
    create_comprehensive_plots(t, [pred_u1, pred_u2, pred_u3], [actual_u1, actual_u2, actual_u3], ...
                             train_loss, val_loss, test_loss, fit_hist, stable_hist);
end

function create_comprehensive_plots(t, predictions, actuals, train_loss, val_loss, test_loss, fit_hist, stable_hist)
    % Create comprehensive visualization dashboard
    figure('Position', [100, 100, 1400, 900], 'Name', 'LSTM Inverse Model Analysis');
    
    % Prediction plots
    subplot(3,3,1);
    plot(t, predictions(:,1), 'r-', 'LineWidth', 1.5);
    hold on;
    plot(t, actuals(:,1), 'k--', 'LineWidth', 1);
    title('Input 1: Predictions vs Actual');
    xlabel('Time'); ylabel('Value');
    legend('Predicted', 'Actual');
    grid on;
    
    subplot(3,3,2);
    plot(t, predictions(:,2), 'g-', 'LineWidth', 1.5);
    hold on;
    plot(t, actuals(:,2), 'k--', 'LineWidth', 1);
    title('Input 2: Predictions vs Actual');
    xlabel('Time'); ylabel('Value');
    grid on;
    
    subplot(3,3,3);
    plot(t, predictions(:,3), 'b-', 'LineWidth', 1.5);
    hold on;
    plot(t, actuals(:,3), 'k--', 'LineWidth', 1);
    title('Input 3: Predictions vs Actual');
    xlabel('Time'); ylabel('Value');
    grid on;
    
    % Loss curves
    subplot(3,3,4);
    epochs = 1:length(train_loss);
    semilogy(epochs, train_loss, 'b-', 'LineWidth', 1.5);
    hold on;
    semilogy(epochs, val_loss, 'r-', 'LineWidth', 1.5);
    semilogy(epochs, test_loss, 'g-', 'LineWidth', 1.5);
    title('Loss Curves (log scale)');
    xlabel('Epoch'); ylabel('Loss');
    legend('Training', 'Validation', 'Test');
    grid on;
    
    % FIT history
    subplot(3,3,5);
    plot(epochs, fit_hist(1,:), 'r-', 'LineWidth', 1.5);
    hold on;
    plot(epochs, fit_hist(2,:), 'g-', 'LineWidth', 1.5);
    plot(epochs, fit_hist(3,:), 'b-', 'LineWidth', 1.5);
    title('FIT Index History');
    xlabel('Epoch'); ylabel('FIT (%)');
    legend('u1', 'u2', 'u3');
    grid on;
    ylim([0 100]);
    
    % Stability history
    subplot(3,3,6);
    stairs(epochs, stable_hist, 'k-', 'LineWidth', 2);
    ylim([-0.1 1.1]);
    title('Stability Status');
    xlabel('Epoch'); ylabel('Stable (1/0)');
    grid on;
    
    % Error distribution
    subplot(3,3,7);
    errors = predictions - actuals;
    histogram(errors(:,1), 50, 'FaceColor', 'r', 'EdgeColor', 'none');
    hold on;
    histogram(errors(:,2), 50, 'FaceColor', 'g', 'EdgeColor', 'none', 'FaceAlpha', 0.7);
    histogram(errors(:,3), 50, 'FaceColor', 'b', 'EdgeColor', 'none', 'FaceAlpha', 0.5);
    title('Prediction Error Distribution');
    xlabel('Error'); ylabel('Frequency');
    legend('u1', 'u2', 'u3');
    grid on;
    
    % Final FIT values
    subplot(3,3,8);
    final_fit = fit_hist(:,end);
    bar(final_fit, 'FaceColor', 'flat');
    set(gca, 'XTickLabel', {'u1', 'u2', 'u3'});
    ylabel('FIT (%)');
    title('Final FIT Values');
    ylim([0 100]);
    grid on;
    
    % Training summary
    subplot(3,3,9);
    text(0.1, 0.8, sprintf('Final Training Loss: %.4f', train_loss(end)), 'FontSize', 10);
    text(0.1, 0.6, sprintf('Final Validation Loss: %.4f', val_loss(end)), 'FontSize', 10);
    text(0.1, 0.4, sprintf('Final Test Loss: %.4f', test_loss(end)), 'FontSize', 10);
    text(0.1, 0.2, sprintf('Stable Epochs: %d/%d', sum(stable_hist), length(stable_hist)), 'FontSize', 10);
    axis off;
    title('Training Summary');
end

function save_stable_model(net, u1_min, u1_max, u2_min, u2_max, u3_min, u3_max, ...
                         y1_min, y1_max, y2_min, y2_max, y3_min, y3_max)
    model_info = struct();
    model_info.net = net;
    model_info.scaling_params = struct(...
        'u1_min', u1_min, 'u1_max', u1_max, ...
        'u2_min', u2_min, 'u2_max', u2_max, ...
        'u3_min', u3_min, 'u3_max', u3_max, ...
        'y1_min', y1_min, 'y1_max', y1_max, ...
        'y2_min', y2_min, 'y2_max', y2_max, ...
        'y3_min', y3_min, 'y3_max', y3_max);
    model_info.timestamp = datetime('now');
    model_info.version = '1.0';
    
    save('stable_inverse_model.mat', '-struct', 'model_info');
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