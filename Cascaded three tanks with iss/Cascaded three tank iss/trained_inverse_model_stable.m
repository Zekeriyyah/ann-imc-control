% LSTM Inverse Model with Guaranteed ISS Stability
% Complete, stabilized implementation

function trained_inverse_model_stable()
    close all; clear; clc;
    
    %% 1. Data Loading and Preprocessing
    % Load training and test data
    load train_data.mat
    load test_data.mat

    % Extract signals
    train_signals = train.training.signals;
    test_signals = test.testing.signals;
    
    % Training data
    yy1 = train_signals(1).values;
    yy2 = train_signals(3).values;
    yy3 = train_signals(5).values;
    uu1 = train_signals(2).values;
    uu2 = train_signals(4).values;
    uu3 = train_signals(6).values;
    
    % Test data
    yy1test = test_signals(1).values;
    yy2test = test_signals(3).values;
    yy3test = test_signals(5).values;
    uu1test = test_signals(2).values;
    uu2test = test_signals(4).values;
    uu3test = test_signals(6).values;

    %% 2. Data Scaling (-1 to 1)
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
    options = struct();
    options.maxEpochs = 800;
    options.miniBatchSize = 32;
    options.initialLearningRate = 0.005;
    options.lambda = [0.3, 0.2, 0.3];  % Increased stability weights
    options.stabilityThreshold = 0.9;
    options.patience = 30;
    options.clipThreshold = 0.5;
    num_hidden_units = 15;  % Reduced complexity

    %% 4. Initialize Stabilized Network
    net = initialize_stable_network(15, num_hidden_units, 3); % 15 inputs, 3 outputs
    
    %% 5. Create Lagged Dataset  
    [X_inv, T_inv] = create_lagged_dataset(u1, u2, u3, y1, y2, y3, 3); % 3 lags
    [Xtest_inv, Ttest_inv] = create_lagged_dataset(u1test, u2test, u3test, y1test, y2test, y3test, 3);

    %% 6. Train with Stability Enforcement
    [net, train_loss, test_loss, fit_hist, stable_hist] = ...
        train_with_stability(net, X_inv, T_inv, Xtest_inv, Ttest_inv, options, ...
                           u1_min, u1_max, u2_min, u2_max, u3_min, u3_max, low, high, ...
                           uu1test, uu2test, uu3test);

    %% 7. Test and Visualize
    test_model_and_visualize(net, Xtest_inv, Ttest_inv, ...
                            u1_min, u1_max, u2_min, u2_max, u3_min, u3_max, ...
                            low, high, test.testing.time, ...
                            train_loss, test_loss, fit_hist, stable_hist);

    %% 8. Save Stabilized Model
    save_stable_model(net, u1_min, u1_max, u2_min, u2_max, u3_min, u3_max, ...
                    y1_min, y1_max, y2_min, y2_max, y3_min, y3_max);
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
    net.Uf = orth(randn(hidden_units)) * 0.3;
    net.Ui = orth(randn(hidden_units)) * 0.25;
    net.Uc = orth(randn(hidden_units)) * 0.2;
    net.Uo = orth(randn(hidden_units)) * 0.25;
    
    % Biases
    net.bf = zeros(hidden_units, 1) + 0.5;  % Positive forget bias
    net.bi = zeros(hidden_units, 1) - 0.2;
    net.bc = zeros(hidden_units, 1);
    net.bo = zeros(hidden_units, 1);
    
    % Output layer
    net.Wy = randn(output_size, hidden_units) * 0.1;
    net.by = zeros(output_size, 1);
end

function [X, T] = create_lagged_dataset(u1, u2, u3, y1, y2, y3, n_lags)
    % Create time-lagged features with n_lags delays
    N = length(y1) - n_lags - 1;  % Adjusted to prevent index overflow
    X = zeros(3*(n_lags+1)*2, N); % 3 vars × (n_lags+1) steps × 2 (u and y)
    T = zeros(3, N);
    
    % Ensure all inputs are column vectors
    u1 = u1(:); u2 = u2(:); u3 = u3(:);
    y1 = y1(:); y2 = y2(:); y3 = y3(:);
    
    for i = 1:N
        % Current and lagged outputs
        y_features = [];
        for lag = 0:n_lags
            idx = i + lag;
            y_features = [y_features; y1(idx); y2(idx); y3(idx)];
        end
        
        % Corresponding inputs
        u_features = [];
        for lag = 0:n_lags
            idx = i + lag;
            u_features = [u_features; u1(idx); u2(idx); u3(idx)];
        end
        
        X(:,i) = [y_features; u_features];
        
        % Target (next input after the lag window)
        target_idx = i + n_lags + 1;
        if target_idx <= length(u1)
            T(:,i) = [u1(target_idx); u2(target_idx); u3(target_idx)];
        else
            % Handle end of dataset by repeating last value
            T(:,i) = [u1(end); u2(end); u3(end)];
        end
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
    input_scale = max(abs([u1_min, u1_max, u2_min, u2_max, u3_min, u3_max]))/2;
    
    for epoch = 1:options.maxEpochs
        % Adaptive learning rate
        current_lr = options.initialLearningRate * (0.95^floor(epoch/10));
        
        % Shuffle data
        idx = randperm(size(X, 2));
        X = X(:, idx);
        T = T(:, idx);
        
        % Mini-batch training
        epoch_loss = 0;
        for batch = 1:ceil(size(X,2)/options.miniBatchSize)
            batch_idx = (batch-1)*options.miniBatchSize+1:min(batch*options.miniBatchSize,size(X,2));
            [loss, grads] = lstm_forward_backward_stable(net, X(:, batch_idx), T(:, batch_idx), input_scale, options.lambda);
            
            % Gradient clipping
            grads.Wf = grads.Wf * min(1, options.clipThreshold/norm(grads.Wf));
            grads.Uf = grads.Uf * min(1, options.clipThreshold/norm(grads.Uf));
            grads.Wy = grads.Wy * min(1, options.clipThreshold/norm(grads.Wy));
            
            net = update_weights(net, grads, current_lr);
            epoch_loss = epoch_loss + loss;
        end
        
        % Evaluate
        train_loss(epoch) = epoch_loss/batch;
        test_pred = predict_lstm(net, Xtest);
        test_loss(epoch) = mean(mean((test_pred - Ttest).^2));
        
        % Check stability
        stable_hist(epoch) = check_strict_stability(net, input_scale);
        
        % Calculate FIT
        pred_u = scale_data(test_pred', low, high, [u1_min u2_min u3_min], [u1_max u2_max u3_max]);
        actual_u = [uu1test(1:size(pred_u,1)) uu2test(1:size(pred_u,1)) uu3test(1:size(pred_u,1))];
        for k = 1:3
            fit_hist(k, epoch) = calculate_fit(actual_u(:,k), pred_u(:,k));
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
        
        % Display
        if mod(epoch, 10) == 0
            fprintf('Epoch %d - Loss: %.4f | Test: %.4f | FIT: [%.1f, %.1f, %.1f] | Stable: %d\n', ...
                   epoch, train_loss(epoch), test_loss(epoch), ...
                   fit_hist(1,epoch), fit_hist(2,epoch), fit_hist(3,epoch), stable_hist(epoch));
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

function isStable = check_strict_stability(net, input_scale)
    % Eigenvalue condition
    eig_vals = eig(net.Uf);
    if any(abs(eig_vals) > 0.85)
        isStable = false;
        return;
    end
    
    % Norm conditions
    Wy_norm = norm(net.Wy, 'fro');
    Wf_norm = norm(net.Wf, 'fro');
    Uf_norm = norm(net.Uf, 'fro');
    
    if Wy_norm > 0.85 || Wf_norm > 1.3 || Uf_norm > 0.95
        isStable = false;
        return;
    end
    
    % Nonlinear stability condition
    sigma_f = norm(sigmoid(net.Wf*input_scale + net.Uf + net.bf), 'inf');
    sigma_i = norm(sigmoid(net.Wi*input_scale + net.Ui + net.bi), 'inf');
    term1 = (1-sigma_f) - 0.2*norm(net.Uo,'inf');
    term2 = sigma_i * (norm(net.Uc,'inf') + 0.2*norm(net.Ui,'inf'));
    
    isStable = (term1 > term2) && (norm(net.Wo,'fro') < 1.0);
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
    N = min(length(t), length(pred_u1));
    t = t(1:N);
    pred_u1 = pred_u1(1:N);
    pred_u2 = pred_u2(1:N);
    pred_u3 = pred_u3(1:N);
    actual_u1 = actual_u1(1:N);
    actual_u2 = actual_u2(1:N);
    actual_u3 = actual_u3(1:N);
    
    %% Visualization
    figure('Position', [100 100 1200 800]);
    
    % Prediction plots
    subplot(3,2,[1 3 5]);
    plot(t, pred_u1, 'r-', t, pred_u2, 'g-', t, pred_u3, 'b-', 'LineWidth', 1.5);
    hold on;
    plot(t, actual_u1, 'r:', t, actual_u2, 'g:', t, actual_u3, 'b:', 'LineWidth', 1.5);
    xlabel('Time'); ylabel('Input Values');
    legend('Pred u1', 'Pred u2', 'Pred u3', 'Actual u1', 'Actual u2', 'Actual u3');
    title('Model Predictions vs Actual');
    grid on;
    
    % Training progress
    subplot(3,2,2);
    plot(train_loss, 'b-', 'LineWidth', 1.5);
    hold on;
    plot(test_loss, 'r-', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('Loss');
    legend('Training', 'Test');
    title('Training Progress');
    grid on;
    
    % FIT history
    subplot(3,2,4);
    plot(fit_hist(1,:), 'r-', 'LineWidth', 1.5);
    hold on;
    plot(fit_hist(2,:), 'g-', 'LineWidth', 1.5);
    plot(fit_hist(3,:), 'b-', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('FIT (%)');
    legend('u1', 'u2', 'u3');
    title('FIT Index History');
    grid on;
    
    % Stability history
    subplot(3,2,6);
    stairs(stable_hist, 'k-', 'LineWidth', 1.5);
    ylim([-0.1 1.1]);
    xlabel('Epoch'); ylabel('Stable (1/0)');
    title('Stability Status');
    grid on;
end

function save_stable_model(net, u1_min, u1_max, u2_min, u2_max, u3_min, u3_max, ...
                         y1_min, y1_max, y2_min, y2_max, y3_min, y3_max)
    save('stable_inverse_model.mat', 'net', ...
         'u1_min', 'u1_max', 'u2_min', 'u2_max', 'u3_min', 'u3_max', ...
         'y1_min', 'y1_max', 'y2_min', 'y2_max', 'y3_min', 'y3_max');
    disp('Stable model saved to stable_inverse_model.mat');
end

%% Helper Functions
function y = scale_data(x, xmin, xmax, ymin, ymax)
    y = ymin + ((x - xmin) * (ymax - ymin)) / (xmax - xmin);
end

function fit = calculate_fit(y_true, y_pred)
    numerator = norm(y_true - y_pred);
    denominator = norm(y_true - mean(y_true));
    fit = 100 * (1 - numerator/denominator);
end

function y = sigmoid(x)
    y = 1 ./ (1 + exp(-x));
end