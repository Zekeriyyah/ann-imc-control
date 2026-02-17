function trained_stable_inverse_model()
    close all; clear; clc;
    
    %% 1. Data Loading and Preprocessing
    try
        load train_data.mat
        load test_data.mat
    catch
        error('Failed to load data files. Ensure train_data.mat and test_data.mat exist.');
    end

    % Extract signals
    train_signals = train.training.signals;
    test_signals = test.testing.signals;
    
    % Training data
    y_train = [train_signals(1).values, train_signals(3).values, train_signals(5).values];
    u_train = [train_signals(2).values, train_signals(4).values, train_signals(6).values];
    
    % Test data
    y_test = [test_signals(1).values, test_signals(3).values, test_signals(5).values];
    u_test = [test_signals(2).values, test_signals(4).values, test_signals(6).values];

    %% 2. Data Scaling (-1 to 1)
    low = -1; high = 1;
    
    % Get min/max from training data
    u_min = min(u_train); u_max = max(u_train);
    y_min = min(y_train); y_max = max(y_train);

    % Scale training data
    u_train_scaled = scale_data(u_train, u_min, u_max, low, high);
    y_train_scaled = scale_data(y_train, y_min, y_max, low, high);

    % Scale test data using training min/max
    u_test_scaled = scale_data(u_test, u_min, u_max, low, high);
    y_test_scaled = scale_data(y_test, y_min, y_max, low, high);

    %% 3. Network Parameters
    options = struct();
    options.maxEpochs = 500;
    options.miniBatchSize = 32;
    options.initialLearningRate = 0.005;
    options.learningRateDropPeriod = 50;
    options.learningRateDropFactor = 0.95;
    options.lambda = 0.1;  % Stability regularization weight
    options.patience = 30;
    options.clipThreshold = 1.0;
   save
    % Architecture parameters from the paper
    num_hidden_units = 25;  % Number of LSTM cells
    n_lags = 3;             % Number of time lags
    output_size = size(u_train, 2);
    
    %% 4. Initialize Stable Network
    input_size = size(y_train, 2) * (n_lags + 1);
    net = initialize_stable_network(input_size, num_hidden_units, output_size);
    
    %% 5. Create Lagged Dataset  
    [X_train, T_train] = create_lagged_dataset(y_train_scaled, u_train_scaled, n_lags);
    [X_test, T_test] = create_lagged_dataset(y_test_scaled, u_test_scaled, n_lags);

    %% 6. Train with Stability Enforcement
    [net, train_loss, test_loss, fit_hist, stable_hist] = ...
        train_with_stability(net, X_train, T_train, X_test, T_test, options, ...
                           u_min, u_max, low, high, u_test);
    
    %% 7. Test and Visualize
    test_model_and_visualize(net, X_test, T_test, ...
                           u_min, u_max, low, high, test.testing.time, ...
                           train_loss, test_loss, fit_hist, stable_hist);

    %% 8. Save Stabilized Model
    save_stable_model(net, u_min, u_max, y_min, y_max);
end

%% Core Stabilized Functions
function net = initialize_stable_network(input_size, hidden_units, output_size)
   
    scale = 0.5/sqrt(input_size + hidden_units);
    
    net = struct();
    
    % Input weights (small random initialization)
    net.Wf = randn(hidden_units, input_size) * scale;
    net.Wi = randn(hidden_units, input_size) * scale;
    net.Wc = randn(hidden_units, input_size) * scale;
    net.Wo = randn(hidden_units, input_size) * scale;
    
    % Recurrent weights (constrained for stability)
    [Q, ~] = qr(randn(hidden_units));
    net.Uf = Q * 0.5;  % Paper suggests constrained recurrent weights
    net.Ui = Q * 0.3;
    net.Uc = Q * 0.3;
    net.Uo = Q * 0.3;
    
    % Biases (positive forget bias)
    net.bf = ones(hidden_units, 1) * 0.5;  % Positive forget bias
    net.bi = zeros(hidden_units, 1);
    net.bc = zeros(hidden_units, 1);
    net.bo = zeros(hidden_units, 1);
    
    % Output layer (constrained weights)
    net.Wy = randn(output_size, hidden_units) * 0.1;
    net.by = zeros(output_size, 1);
    
    % Additional stability parameters from paper
    net.gamma = 0.9;  % Contractivity factor
    net.epsilon = 0.1; % Small positive constant
end

function [X, T] = create_lagged_dataset(y, u, n_lags)
    % Create time-lagged features 
    N = length(y) - n_lags - 1;
    input_size = size(y, 2) * (n_lags + 1);
    X = zeros(input_size, N);
    T = zeros(size(u, 2), N);
    
    for i = 1:N
        % Current and lagged outputs (y)
        y_features = [];
        for lag = 0:n_lags
            idx = i + n_lags - lag;
            y_features = [y_features; y(idx, :)'];
        end
        
        X(:,i) = y_features;
        
        % Target (next input after the lag window)
        target_idx = i + n_lags + 1;
        T(:,i) = u(target_idx, :)';
    end
end

function [net, train_loss, test_loss, fit_hist, stable_hist] = ...
    train_with_stability(net, X, T, Xtest, Ttest, options, ...
                       u_min, u_max, low, high, u_test_actual)
    
    train_loss = zeros(1, options.maxEpochs);
    test_loss = zeros(1, options.maxEpochs);
    fit_hist = zeros(size(T,1), options.maxEpochs);
    stable_hist = false(1, options.maxEpochs);
    
    best_loss = inf;
    patience = 0;
    best_net = net;
    
    for epoch = 1:options.maxEpochs
        % Adaptive learning rate
        current_lr = options.initialLearningRate * ...
                    (options.learningRateDropFactor^floor(epoch/options.learningRateDropPeriod));
        
        % Shuffle data
        idx = randperm(size(X, 2));
        X = X(:, idx);
        T = T(:, idx);
        
        % Mini-batch training
        epoch_loss = 0;
        num_batches = ceil(size(X,2)/options.miniBatchSize);
        
        for batch = 1:num_batches
            batch_idx = (batch-1)*options.miniBatchSize+1:min(batch*options.miniBatchSize,size(X,2));
            [loss, grads] = lstm_forward_backward_stable(net, X(:, batch_idx), T(:, batch_idx), options.lambda);
            
            % Apply gradient clipping
            grads = clip_gradients(grads, options.clipThreshold);
            
            % Update weights with stability constraints
            net = update_weights_with_constraints(net, grads, current_lr);
            
            epoch_loss = epoch_loss + loss;
        end
        
        % Evaluate
        train_loss(epoch) = epoch_loss/num_batches;
        test_pred = predict_lstm(net, Xtest);
        test_loss(epoch) = mean(mean((test_pred - Ttest).^2));
        
        % Check stability according to paper's criteria
        stable_hist(epoch) = check_paper_stability(net);
        
        % Calculate FIT for each output
        pred_u = scale_data(test_pred', low, high, u_min, u_max);
        for k = 1:size(T,1)
            fit_hist(k, epoch) = calculate_fit(u_test_actual(1:size(pred_u,1),k), pred_u(:,k));
        end
        
        % Early stopping
        if test_loss(epoch) < best_loss
            best_loss = test_loss(epoch);
            patience = 0;
            best_net = net;
        else
            patience = patience + 1;
            if patience >= options.patience
                fprintf('Early stopping at epoch %d\n', epoch);
                break;
            end
        end
        
        % Display progress
        if mod(epoch, 10) == 0 || epoch == 1
            fprintf('Epoch %d/%d - Loss: %.4f | Test: %.4f | FIT: %s | Stable: %d\n', ...
                   epoch, options.maxEpochs, train_loss(epoch), test_loss(epoch), ...
                   sprintf('%.1f ', fit_hist(:,epoch)), stable_hist(epoch));
        end
    end
    
    net = best_net;
end

function [loss, grads] = lstm_forward_backward_stable(net, X, Y, lambda)
    % Forward pass with stability constraints
    [h, cache] = lstm_forward(net, X);
    y_pred = net.Wy * h + net.by;
    
    % MSE loss
    output_loss = mean((y_pred - Y).^2, 'all');
    
    % Stability regularization from paper
    stability_loss = 0;
    
    % 1. Constrain recurrent weights (U matrices)
    U_norm = norm([net.Uf(:); net.Ui(:); net.Uc(:); net.Uo(:)]);
    stability_loss = stability_loss + lambda * max(0, U_norm - net.gamma)^2;
    
    % 2. Constrain output layer
    Wy_norm = norm(net.Wy, 'fro');
    stability_loss = stability_loss + lambda * max(0, Wy_norm - 1)^2;
    
    % Total loss
    loss = output_loss + stability_loss;
    
    % Backward pass
    grads = lstm_backward(net, X, Y, y_pred, h, cache);
    
    % Add stability regularization gradients
    if U_norm > net.gamma
        scale = 2 * lambda * (U_norm - net.gamma) / U_norm;
        grads.Uf = grads.Uf + scale * net.Uf;
        grads.Ui = grads.Ui + scale * net.Ui;
        grads.Uc = grads.Uc + scale * net.Uc;
        grads.Uo = grads.Uo + scale * net.Uo;
    end
    
    if Wy_norm > 1
        scale = 2 * lambda * (Wy_norm - 1) / Wy_norm;
        grads.Wy = grads.Wy + scale * net.Wy;
    end
end

function isStable = check_paper_stability(net)
    % Check stability conditions from the paper
    
    % 1. Recurrent weight norm condition
    U_norm = norm([net.Uf(:); net.Ui(:); net.Uc(:); net.Uo(:)]);
    condition1 = (U_norm <= net.gamma + net.epsilon);
    
    % 2. Output layer norm condition
    Wy_norm = norm(net.Wy, 'fro');
    condition2 = (Wy_norm <= 1 + net.epsilon);
    
    % 3. Eigenvalue condition for contractivity
    max_eig = max(abs(eig(net.Uf)));
    condition3 = (max_eig <= net.gamma + net.epsilon);
    
    isStable = condition1 && condition2 && condition3;
end

function net = update_weights_with_constraints(net, grads, lr)
    % Update weights with additional stability constraints
    
    % Standard weight update
    fields = fieldnames(grads);
    for f = 1:numel(fields)
        if isfield(net, fields{f})
            net.(fields{f}) = net.(fields{f}) - lr * grads.(fields{f});
        end
    end
    
    % Additional constraints from paper:
    % Ensure forget gate bias remains positive
    net.bf = max(0.1, net.bf);
    
    % Ensure recurrent weights stay bounded
    U_norm = norm([net.Uf(:); net.Ui(:); net.Uc(:); net.Uo(:)]);
    if U_norm > net.gamma + net.epsilon
        scale = (net.gamma + net.epsilon/2) / U_norm;
        net.Uf = net.Uf * scale;
        net.Ui = net.Ui * scale;
        net.Uc = net.Uc * scale;
        net.Uo = net.Uo * scale;
    end
    
    % Ensure output weights stay bounded
    Wy_norm = norm(net.Wy, 'fro');
    if Wy_norm > 1 + net.epsilon
        net.Wy = net.Wy * ((1 + net.epsilon/2) / Wy_norm);
    end
end

%% Helper Functions (same as before)
function y = scale_data(x, xmin, xmax, ymin, ymax)
    y = ymin + ((x - xmin) .* (ymax - ymin)) ./ (xmax - xmin);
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

function grads = clip_gradients(grads, threshold)
    fields = fieldnames(grads);
    for f = 1:numel(fields)
        gnorm = norm(grads.(fields{f}));
        if gnorm > threshold
            grads.(fields{f}) = grads.(fields{f}) * (threshold / gnorm);
        end
    end
end

function y = sigmoid(x)
    y = 1 ./ (1 + exp(-x));
end

function test_model_and_visualize(net, Xtest, Ttest, ...
                               u_min, u_max, low, high, t, ...
                               train_loss, test_loss, fit_hist, stable_hist)
    % Get predictions
    test_pred = predict_lstm(net, Xtest);
    
    % Unscale predictions
    pred_u = scale_data(test_pred', low, high, u_min, u_max);
    
    % Unscale actual values
    actual_u = scale_data(Ttest', low, high, u_min, u_max);
    
    % Trim to same length
    N = min([length(t), size(pred_u,1), size(actual_u,1)]);
    t = t(1:N);
    pred_u = pred_u(1:N,:);
    actual_u = actual_u(1:N,:);
    
    %% Visualization
    colors = lines(size(pred_u,2));
    
    % Prediction plots
    figure(1);
    for k = 1:size(pred_u,2)
        subplot(size(pred_u,2),1,k);
        plot(t, pred_u(:,k), 'Color', colors(k,:), 'LineWidth', 1.5);
        hold on;
        plot(t, actual_u(:,k), 'k--', 'LineWidth', 1);
        xlabel('Time'); ylabel(['u_' num2str(k)]);
        legend('Predicted', 'Actual');
        title(['Input Channel ' num2str(k) ' Prediction']);
        grid on;
    end
    
    % Training progress
    figure(2);
    plot(train_loss, 'b-', 'LineWidth', 1.5);
    hold on;
    plot(test_loss, 'r-', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('Loss');
    legend('Training', 'Test', 'Location', 'northeast');
    title('Training Progress');
    grid on;
    
    % FIT history
    figure(3);
    for k = 1:size(fit_hist,1)
        plot(fit_hist(k,:), 'Color', colors(k,:), 'LineWidth', 1.5);
        hold on;
    end
    xlabel('Epoch'); ylabel('FIT (%)');
    legend(arrayfun(@(k) ['u_' num2str(k)], 1:size(fit_hist,1), 'UniformOutput', false));
    title('FIT Index History');
    grid on;
    
    % Stability history
    figure(4);
    stairs(stable_hist, 'k-', 'LineWidth', 1.5);
    ylim([-0.1 1.1]);
    xlabel('Epoch'); ylabel('Stable (1/0)');
    title('Stability Status');
    grid on;
end

function save_stable_model(net, u_min, u_max, y_min, y_max)
    save('stable_inverse_model.mat', 'net', 'u_min', 'u_max', 'y_min', 'y_max');
    disp('Stable model saved to stable_inverse_model.mat');
end
%% Helper Functions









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
    
    cache = struct('X', X, 'f', f, 'i', i, 'o', o, 'c', c, 'c_tilde', c_tilde, 'h_prev', h_prev);
end

function grads = lstm_backward(net, X, Y, y_pred, h, cache)
    % LSTM backward pass
    [n, T] = size(h);
    grads = struct();
    
    % Output gradient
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
    
    for t = T:-1:1
        dh = net.Wy' * dy(:, t) + dh_next;
        
        % Output gate
        do = dh .* tanh(cache.c(:, t));
        d_o = do .* cache.o(:, t) .* (1 - cache.o(:, t));
        
        % Cell state
        dc = dh .* cache.o(:, t) .* (1 - tanh(cache.c(:, t)).^2 + dc_next);
        
        % Forget gate
        if t > 1
            df = dc .* cache.c(:, t-1);
        else
            df = dc .* 0;
        end
        d_f = df .* cache.f(:, t) .* (1 - cache.f(:, t));
        
        % Input gate
        di = dc .* cache.c_tilde(:, t);
        d_i = di .* cache.i(:, t) .* (1 - cache.i(:, t));
        
        % Cell input
        dc_tilde = dc .* cache.i(:, t);
        d_c_tilde = dc_tilde .* (1 - cache.c_tilde(:, t).^2);
        
        % Input weights
        grads.Wf = grads.Wf + d_f * cache.X(:, t)';
        grads.Wi = grads.Wi + d_i * cache.X(:, t)';
        grads.Wo = grads.Wo + d_o * cache.X(:, t)';
        grads.Wc = grads.Wc + d_c_tilde * cache.X(:, t)';
        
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
        
        % Prepare for next step
        dh_next = net.Uf' * d_f + net.Ui' * d_i + net.Uo' * d_o + net.Uc' * d_c_tilde;
        if t > 1
            dc_next = cache.f(:, t) .* dc;
        end
    end
end

function y_pred = predict_lstm(net, X)
    % Make predictions using the LSTM network
    [h, ~] = lstm_forward(net, X);
    y_pred = net.Wy * h + net.by;
end


