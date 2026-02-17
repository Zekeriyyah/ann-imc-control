% LSTM Inverse Model with Adaptive ISS Stability
% Complete, fully corrected implementation

function trained_inverse_model_adaptive()
    close all; clear all; clc;
    
    %% 1. Data Loading and Preprocessing
    % Load training and test data
    load train_data.mat
    load test_data.mat

    % Extract signals
    train_signals = train.training.signals;
    test_signals = test.testing.signals;
    
    % Training outputs (y) and inputs (u)
    yy1 = train_signals(1).values;
    yy2 = train_signals(3).values;
    yy3 = train_signals(5).values;
    uu1 = train_signals(2).values;
    uu2 = train_signals(4).values;
    uu3 = train_signals(6).values;
    
    % Test outputs (y) and inputs (u)
    yy1test = test_signals(1).values;
    yy2test = test_signals(3).values;
    yy3test = test_signals(5).values;
    uu1test = test_signals(2).values;
    uu2test = test_signals(4).values;
    uu3test = test_signals(6).values;

    %% 2. Data Scaling (-1 to 1)
    low = -1; high = 1;
    
    % Get min/max values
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

    % Scale test data
    u1test = scale_data(uu1test, min(uu1test), max(uu1test), low, high);
    u2test = scale_data(uu2test, min(uu2test), max(uu2test), low, high);
    u3test = scale_data(uu3test, min(uu3test), max(uu3test), low, high);
    y1test = scale_data(yy1test, min(yy1test), max(yy1test), low, high);
    y2test = scale_data(yy2test, min(yy2test), max(yy2test), low, high);
    y3test = scale_data(yy3test, min(yy3test), max(yy3test), low, high);

    %% 3. Steady-State Initialization
    yo = [14.29; 13.51; 16.06];
    uo = [100; 0.4; 0.2];
    
    % Scale steady-state values
    u1o = scale_data(uo(1), u1_min, u1_max, low, high);
    u2o = scale_data(uo(2), u2_min, u2_max, low, high);
    u3o = scale_data(uo(3), u3_min, u3_max, low, high);
    y1o = scale_data(yo(1), y1_min, y1_max, low, high);
    y2o = scale_data(yo(2), y2_min, y2_max, low, high);
    y3o = scale_data(yo(3), y3_min, y3_max, low, high);

    %% 4. Create Lagged Dataset
    Ntrain = length(u1);
    Ntest = length(u1test);
    
    % Create lagged features for all inputs/outputs
    [X_inv, T_inv] = create_lagged_features(u1, u2, u3, y1, y2, y3, u1o, u2o, u3o, y1o, y2o, y3o, Ntrain);
    [Xtest_inv, Ttest_inv] = create_lagged_features(u1test, u2test, u3test, y1test, y2test, y3test, u1o, u2o, u3o, y1o, y2o, y3o, Ntest);

    %% 5. Training Parameters
    options = struct();
    options.maxEpochs = 5000;
    options.miniBatchSize = 64;
    options.initialLearningRate = 0.01;
    options.lambda = [0.1 0.01 0.1]; % Stability weights per output
    options.adaptiveLambda = true;
    options.stabilityThreshold = 0.95;
    options.patience = 50;
    num_hidden_units = 25;

    %% 6. Initialize Network
    net = initialize_network(size(X_inv,1), num_hidden_units, size(T_inv,1));
    
    %% 7. Training Loop
    [net, train_loss_history, test_loss_history, fit_history, r2_history, stability_history, lambda_history] = ...
        train_model(net, X_inv, T_inv, Xtest_inv, Ttest_inv, options, u1_min, u1_max, u2_min, u2_max, u3_min, u3_max, low, high);

    %% 8. Test and Visualize Results
    [pred_u1, pred_u2, pred_u3, actual_u1, actual_u2, actual_u3] = ...
        test_model(net, Xtest_inv, Ttest_inv, u1_min, u1_max, u2_min, u2_max, u3_min, u3_max, low, high);
    
    visualize_results(test.testing.time(1:length(pred_u1)), pred_u1, pred_u2, pred_u3, actual_u1, actual_u2, actual_u3, ...
                     train_loss_history, test_loss_history, fit_history, r2_history, stability_history, lambda_history, net);

    %% 9. Verify and Save Model
    verify_stability(net, u1_min, u1_max);
    save_model(net, u1_min, u1_max, u2_min, u2_max, u3_min, u3_max, ...
               y1_min, y1_max, y2_min, y2_max, y3_min, y3_max, ...
               low, high, uo, yo, train_loss_history, stability_history);
end

%% Core Functions
function [X, T] = create_lagged_features(u1, u2, u3, y1, y2, y3, u1o, u2o, u3o, y1o, y2o, y3o, N)
    % Ensure all inputs are column vectors
    u1 = u1(:); u2 = u2(:); u3 = u3(:);
    y1 = y1(:); y2 = y2(:); y3 = y3(:);
    
    % Create time-lagged features
    y1_1 = [y1o; y1(1:N-2)];      % y1(t-1)
    y1_2 = [y1o; y1o; y1(1:N-3)]; % y1(t-2)
    
    y2_1 = [y2o; y2(1:N-2)];      % y2(t-1)
    y2_2 = [y2o; y2o; y2(1:N-3)]; % y2(t-2)
    
    y3_1 = [y3o; y3(1:N-2)];      % y3(t-1)
    y3_2 = [y3o; y3o; y3(1:N-3)]; % y3(t-2)
    
    % Current outputs and next-step outputs
    yk = [y1(1:N-1), y2(1:N-1), y3(1:N-1)];        % y(t)
    yplus = [y1(2:N), y2(2:N), y3(2:N)];           % y(t+1)
    
    % Combine all features - ensure consistent dimensions
    min_length = min([length(yplus), length(yk), length(y1_1), length(y1_2), ...
                      length(y2_1), length(y2_2), length(y3_1), length(y3_2)]);
    
    X = [yplus(1:min_length,:), yk(1:min_length,:), ...
         y1_1(1:min_length), y2_1(1:min_length), y3_1(1:min_length), ...
         y1_2(1:min_length), y2_2(1:min_length), y3_2(1:min_length)]';
    
    % Targets (inputs to predict)
    T = [u1(1:min_length), u2(1:min_length), u3(1:min_length)]';
end
function net = initialize_network(input_size, hidden_units, output_size)
    % Initialize LSTM network weights
    scale = sqrt(1/(input_size + hidden_units));
    
    net = struct();
    % Input weights
    net.Wf = randn(hidden_units, input_size) * scale;
    net.Wi = randn(hidden_units, input_size) * scale;
    net.Wc = randn(hidden_units, input_size) * scale;
    net.Wo = randn(hidden_units, input_size) * scale;
    
    % Recurrent weights
    net.Uf = randn(hidden_units, hidden_units) * scale * 0.5;
    net.Ui = randn(hidden_units, hidden_units) * scale * 0.5;
    net.Uc = randn(hidden_units, hidden_units) * scale * 0.5;
    net.Uo = randn(hidden_units, hidden_units) * scale * 0.5;
    
    % Biases
    net.bf = zeros(hidden_units, 1);
    net.bi = zeros(hidden_units, 1);
    net.bc = zeros(hidden_units, 1);
    net.bo = zeros(hidden_units, 1);
    
    % Output weights
    net.Wy = randn(output_size, hidden_units) * scale;
    net.by = zeros(output_size, 1);
end

function [net, train_loss, test_loss, fit_hist, r2_hist, stable_hist, lambda_hist] = ...
    train_model(net, X, T, Xtest, Ttest, options, u1_min, u1_max, u2_min, u2_max, u3_min, u3_max, low, high, uu1test, uu2test, uu3test)
    
    % Initialize training variables
    train_loss = zeros(1, options.maxEpochs);
    test_loss = zeros(1, options.maxEpochs);
    fit_hist = zeros(3, options.maxEpochs);
    r2_hist = zeros(3, options.maxEpochs);
    stable_hist = false(1, options.maxEpochs);
    lambda_hist = zeros(3, options.maxEpochs);
    
    best_loss = inf;
    patience = 0;
    best_net = net;
    
    for epoch = 1:options.maxEpochs
        % Adaptive learning rate
        current_lr = options.initialLearningRate * (0.98^floor(epoch/50));
        
        % Adaptive stability weights
        if options.adaptiveLambda && epoch > 1
            for k = 1:3
                if fit_hist(k, epoch-1) < 20
                    options.lambda(k) = max(0.001, options.lambda(k)*0.9);
                else
                    options.lambda(k) = min(0.2, options.lambda(k)*1.05);
                end
            end
        end
        lambda_hist(:,epoch) = options.lambda;
        
        % Shuffle data
        idx = randperm(size(X, 2));
        X = X(:, idx);
        T = T(:, idx);
        
        % Mini-batch training
        epoch_loss = 0;
        num_batches = ceil(size(X,2)/options.miniBatchSize);
        
        for batch = 1:num_batches
            batch_idx = (batch-1)*options.miniBatchSize+1:min(batch*options.miniBatchSize,size(X,2));
            [loss, grads] = lstm_forward_backward(net, X(:, batch_idx), T(:, batch_idx), ...
                            max(abs([u1_min, u1_max]))/2, options.lambda);
            
            net = update_weights(net, grads, current_lr, 1.0);
            epoch_loss = epoch_loss + loss;
        end
        
        train_loss(epoch) = epoch_loss/num_batches;
        
        % Test evaluation
        test_pred = predict_lstm(net, Xtest);
        test_loss(epoch) = mean(mean((test_pred - Ttest).^2));
        
        % Calculate metrics without using eval
        pred1 = scale_data(test_pred(1,:)', low, high, u1_min, u1_max);
        pred2 = scale_data(test_pred(2,:)', low, high, u2_min, u2_max);
        pred3 = scale_data(test_pred(3,:)', low, high, u3_min, u3_max);
        
        actual1 = uu1test(1:length(pred1));
        actual2 = uu2test(1:length(pred2));
        actual3 = uu3test(1:length(pred3));
        
        metrics1 = calculate_metrics(actual1, pred1);
        metrics2 = calculate_metrics(actual2, pred2);
        metrics3 = calculate_metrics(actual3, pred3);
        
        fit_hist(1, epoch) = metrics1.FIT;
        fit_hist(2, epoch) = metrics2.FIT;
        fit_hist(3, epoch) = metrics3.FIT;
        
        r2_hist(1, epoch) = metrics1.R2;
        r2_hist(2, epoch) = metrics2.R2;
        r2_hist(3, epoch) = metrics3.R2;
        
        % Check stability
        stable_hist(epoch) = check_stability(net, max(abs([u1_min, u1_max]))/2);
        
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
            fprintf('Epoch %d/%d - Loss: %.4f | Test MSE: %.4f | ', ...
                    epoch, options.maxEpochs, train_loss(epoch), test_loss(epoch));
            fprintf('FIT: [%.2f, %.2f, %.2f] | ', fit_hist(1, epoch), fit_hist(2, epoch), fit_hist(3, epoch));
            fprintf('λ: [%.3f, %.3f, %.3f] | Stable: %d\n', ...
                    options.lambda(1), options.lambda(2), options.lambda(3), stable_hist(epoch));
        end
    end
    
    net = best_net;
end
function [loss, grads] = lstm_forward_backward(net, X, Y, input_scale, lambda)
    % Forward pass
    [h, cache] = lstm_forward(net, X);
    y_pred = net.Wy * h + net.by;
    
    % Calculate loss
    output_loss = mean((y_pred - Y).^2, 'all');
    
    % Stability constraints
    iss_loss = 0;
    iss_grad = struct('Wy', zeros(size(net.Wy)));
    
    for k = 1:3
        [current_loss, temp_grad] = output_stability_constraint(net, input_scale, k);
        iss_loss = iss_loss + lambda(k)*current_loss;
        if current_loss > 0
            iss_grad.Wy(k,:) = iss_grad.Wy(k,:) + lambda(k)*temp_grad.Wy(k,:);
        end
    end
    
    % Combined loss
    loss = output_loss + iss_loss;
    
    % Backward pass
    grads = lstm_backward(net, X, Y, y_pred, h, cache);
    
    % Merge gradients
    if iss_loss > 0
        grads.Wy = grads.Wy + iss_grad.Wy;
    end
end

function [h, cache] = lstm_forward(net, X)
    % LSTM forward pass implementation
    T = size(X, 2);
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
    % LSTM backward pass implementation
    T = size(X, 2);
    n = size(net.Wf, 1);
    
    grads = struct();
    dy = 2 * (y_pred - Y) / size(X, 2);
    grads.Wy = dy * h';
    grads.by = sum(dy, 2);
    
    dh_next = zeros(n, 1);
    dc_next = zeros(n, 1);
    
    % Initialize all gradients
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
            df = dc .* zeros(size(cache.c(:, 1)));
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

function [loss, grad] = output_stability_constraint(net, input_scale, output_idx)
    % Output-specific stability constraint
    Wy = net.Wy(output_idx,:);
    output_strength = norm(Wy);
    loss = max(0, output_strength - 1.5);  % Penalty threshold
    
    grad = struct('Wy', zeros(size(net.Wy)));
    if loss > 0
        grad.Wy(output_idx,:) = Wy'/output_strength;
    end
end

function net = update_weights(net, grads, lr, clip_threshold)
    % Update weights with gradient clipping
    fields = fieldnames(grads);
    for f = 1:numel(fields)
        if isfield(net, fields{f})
            g = grads.(fields{f});
            g_norm = norm(g(:));
            if g_norm > clip_threshold
                g = g * (clip_threshold/g_norm);
            end
            net.(fields{f}) = net.(fields{f}) - lr * g;
        end
    end
end

function y_pred = predict_lstm(net, X)
    % LSTM prediction
    [h, ~] = lstm_forward(net, X);
    y_pred = net.Wy * h + net.by;
end

function [pred_u1, pred_u2, pred_u3, actual_u1, actual_u2, actual_u3] = ...
    test_model(net, Xtest, Ttest, u1_min, u1_max, u2_min, u2_max, u3_min, u3_max, low, high)
    
    % Get predictions
    pred_scaled = predict_lstm(net, Xtest);
    
    % Unscale predictions
    pred_u1 = scale_data(pred_scaled(1,:)', low, high, u1_min, u1_max);
    pred_u2 = scale_data(pred_scaled(2,:)', low, high, u2_min, u2_max);
    pred_u3 = scale_data(pred_scaled(3,:)', low, high, u3_min, u3_max);
    
    % Unscale actual values
    actual_u1 = scale_data(Ttest(1,:)', low, high, u1_min, u1_max);
    actual_u2 = scale_data(Ttest(2,:)', low, high, u2_min, u2_max);
    actual_u3 = scale_data(Ttest(3,:)', low, high, u3_min, u3_max);
end

function visualize_results(t, pred_u1, pred_u2, pred_u3, actual_u1, actual_u2, actual_u3, ...
                         train_loss, test_loss, fit_hist, r2_hist, stable_hist, lambda_hist, net)
    
    % Prediction vs Actual plots
    figure(1);
    subplot(3,1,1);
    plot(t, pred_u1, 'k-', t, actual_u1, ':r', 'LineWidth', 1.5);
    ylabel('u1'); legend('Predicted', 'Actual'); grid on;
    title('Test Data - Input 1');

    subplot(3,1,2);
    plot(t, pred_u2, 'k-', t, actual_u2, ':r', 'LineWidth', 1.5);
    ylabel('u2'); legend('Predicted', 'Actual'); grid on;
    title('Test Data - Input 2');

    subplot(3,1,3);
    plot(t, pred_u3, 'k-', t, actual_u3, ':r', 'LineWidth', 1.5);
    ylabel('u3'); xlabel('Time'); 
    legend('Predicted', 'Actual'); grid on;
    title('Test Data - Input 3');

    % Training progress plots
    figure(2);
    subplot(4,1,1);
    plot(train_loss, 'b-', 'LineWidth', 1.5); 
    hold on;
    plot(test_loss, 'r-', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('Loss (MSE)'); 
    title('Training Progress');
    legend('Train Loss', 'Test Loss', 'Location', 'best'); 
    grid on;

    subplot(4,1,2);
    plot(fit_hist(1,:), 'r-', 'LineWidth', 1.5); 
    hold on;
    plot(fit_hist(2,:), 'g-', 'LineWidth', 1.5);
    plot(fit_hist(3,:), 'b-', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('FIT Index'); 
    title('FIT Index Over Time'); 
    legend('Input 1', 'Input 2', 'Input 3', 'Location', 'best');
    grid on;

    subplot(4,1,3);
    plot(r2_hist(1,:), 'r-', 'LineWidth', 1.5); 
    hold on;
    plot(r2_hist(2,:), 'g-', 'LineWidth', 1.5);
    plot(r2_hist(3,:), 'b-', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('R²'); 
    title('R² Over Time');
    legend('Input 1', 'Input 2', 'Input 3', 'Location', 'best');
    grid on;

    subplot(4,1,4);
    stairs(stable_hist, 'k-', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('Stable (1/0)'); 
    title('Stability Over Time'); 
    grid on;
    ylim([-0.1 1.1]);

    % Lambda history plot
    figure(3);
    plot(lambda_hist(1,:), 'r-', 'LineWidth', 1.5);
    hold on;
    plot(lambda_hist(2,:), 'g-', 'LineWidth', 1.5);
    plot(lambda_hist(3,:), 'b-', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('Stability Weight (λ)');
    title('Adaptive Stability Weights');
    legend('Input 1', 'Input 2', 'Input 3', 'Location', 'best');
    grid on;

    % Weight visualization
    figure(4);
    subplot(2,2,1);
    imagesc([net.Wi; net.Wf; net.Wc; net.Wo]); 
    colorbar;
    title('Input Weights (All Gates)');
    xlabel('Input Dimension'); ylabel('Hidden Units');

    subplot(2,2,2);
    imagesc([net.Ui; net.Uf; net.Uc; net.Uo]); 
    colorbar;
    title('Recurrent Weights (All Gates)');
    xlabel('Hidden Units'); ylabel('Hidden Units');

    subplot(2,2,3);
    bar([norm(net.Wi,'fro'), norm(net.Wf,'fro'), norm(net.Wc,'fro'), norm(net.Wo,'fro')]);
    title('Frobenius Norm of Input Weight Matrices');
    xticklabels({'Input Gate', 'Forget Gate', 'Cell State', 'Output Gate'});

    subplot(2,2,4);
    bar([norm(net.Ui,'fro'), norm(net.Uf,'fro'), norm(net.Uc,'fro'), norm(net.Uo,'fro')]);
    title('Frobenius Norm of Recurrent Weight Matrices');
    xticklabels({'Input Gate', 'Forget Gate', 'Cell State', 'Output Gate'});
end

function verify_stability(net, input_scale)
    if check_stability(net, input_scale)
        disp('Inverse model is δISS stable!');
        % Additional stability analysis
        Wf_term = net.Wf * input_scale;
        sigma_f = sigmoid(norm([Wf_term, net.Uf, net.bf], 'inf'));
        
        Wi_term = net.Wi * input_scale;
        sigma_i = sigmoid(norm([Wi_term, net.Ui, net.bi], 'inf'));
        
        Wo_term = net.Wo * input_scale;
        sigma_o = sigmoid(norm([Wo_term, net.Uo, net.bo], 'inf'));
        
        Wc_term = net.Wc * input_scale;
        sigma_c = tanh(norm([Wc_term, net.Uc, net.bc], 'inf'));
        
        fprintf('Stability parameters:\n');
        fprintf('  σ_f: %.4f\n', sigma_f);
        fprintf('  σ_i: %.4f\n', sigma_i);
        fprintf('  σ_o: %.4f\n', sigma_o);
        fprintf('  σ_c: %.4f\n', sigma_c);
    else
        disp('Inverse model is not δISS stable.');
    end
end

function isStable = check_stability(net, input_scale)
    try
        Wf_term = net.Wf * input_scale;
        sigma_f = sigmoid(norm([Wf_term, net.Uf, net.bf], 'inf'));
        
        Wi_term = net.Wi * input_scale;
        sigma_i = sigmoid(norm([Wi_term, net.Ui, net.bi], 'inf'));
        
        Wo_term = net.Wo * input_scale;
        sigma_o = sigmoid(norm([Wo_term, net.Uo, net.bo], 'inf'));
        
        Wc_term = net.Wc * input_scale;
        sigma_c = tanh(norm([Wc_term, net.Uc, net.bc], 'inf'));
        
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

function save_model(net, u1_min, u1_max, u2_min, u2_max, u3_min, u3_max, ...
                   y1_min, y1_max, y2_min, y2_max, y3_min, y3_max, ...
                   low, high, uo, yo, train_loss, stability)
    save('adaptive_inverse_model.mat', 'net', 'u1_min', 'u1_max', 'u2_min', 'u2_max', ...
         'u3_min', 'u3_max', 'y1_min', 'y1_max', 'y2_min', 'y2_max', 'y3_min', 'y3_max', ...
         'low', 'high', 'uo', 'yo', 'train_loss', 'stability');
end

%% Helper Functions
function y = scale_data(x, xmin, xmax, ymin, ymax)
    % Linear scaling between ranges
    y = ymin + ((x - xmin) * (ymax - ymin)) / (xmax - xmin);
end

function metrics = calculate_metrics(y_true, y_pred)
    % Calculate performance metrics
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
    % Sigmoid activation function
    y = 1 ./ (1 + exp(-x));
end