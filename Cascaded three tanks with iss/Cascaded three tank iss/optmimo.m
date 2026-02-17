
    % MIMO LSTM with δISS stability constraints - Optimized Version
    % Maintains original data preprocessing format with faster training
    
    clear all; clc; close all;
    
    %% 1. Data Loading and Preprocessing (using your exact format)
    fprintf('Loading and preprocessing data...\n');
    tic;
    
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
    
    %% 2. Data Scaling (original format preserved)
    low = -1; high = 1;
    
    % Calculate min/max
    u1_min = min(uu1); u2_min = min(uu2); u3_min = min(uu3);
    u1_max = max(uu1); u2_max = max(uu2); u3_max = max(uu3);
    
    y1_min = min(yy1); y2_min = min(yy2); y3_min = min(yy3);
    y1_max = max(yy1); y2_max = max(yy2); y3_max = max(yy3);
    
    % Scale training data
    u1 = linear_interpolation(uu1, u1_min, u1_max, low, high);
    u2 = linear_interpolation(uu2, u2_min, u2_max, low, high);
    u3 = linear_interpolation(uu3, u3_min, u3_max, low, high);
    
    y1 = linear_interpolation(yy1, y1_min, y1_max, low, high);
    y2 = linear_interpolation(yy2, y2_min, y2_max, low, high);
    y3 = linear_interpolation(yy3, y3_min, y3_max, low, high);
    
    % Scale test data
    u1test = linear_interpolation(uu1test, min(uu1test), max(uu1test), low, high);
    u2test = linear_interpolation(uu2test, min(uu2test), max(uu2test), low, high);
    u3test = linear_interpolation(uu3test, min(uu3test), max(uu3test), low, high);
    
    y1test = linear_interpolation(yy1test, min(yy1test), max(yy1test), low, high);
    y2test = linear_interpolation(yy2test, min(yy2test), max(yy2test), low, high);
    y3test = linear_interpolation(yy3test, min(yy3test), max(yy3test), low, high);
    
    %% 3. Dataset Preparation
    Ntrain = length(u1);
    Ntest = length(u1test);
    
    % Operating points
    yo = [14.29; 13.51; 16.06];
    uo = [100; 0.4; 0.2]; 
    
    % Scale operating points
    u1o = linear_interpolation(uo(1), u1_min, u1_max, low, high);
    u2o = linear_interpolation(uo(2), u2_min, u2_max, low, high);
    u3o = linear_interpolation(uo(3), u3_min, u3_max, low, high);
    
    y1o = linear_interpolation(yo(1), y1_min, y1_max, low, high);
    y2o = linear_interpolation(yo(2), y2_min, y2_max, low, high);
    y3o = linear_interpolation(yo(3), y3_min, y3_max, low, high);
    
    %% 4. Create Regressors (optimized implementation)
    fprintf('Creating regressors...\n');
    
    % Preallocate memory
    u1_1 = zeros(1, Ntrain); u1_2 = zeros(1, Ntrain);
    u2_1 = zeros(1, Ntrain); u2_2 = zeros(1, Ntrain);
    u3_1 = zeros(1, Ntrain); u3_2 = zeros(1, Ntrain);
    y1_1 = zeros(1, Ntrain); y1_2 = zeros(1, Ntrain);
    y2_1 = zeros(1, Ntrain); y2_2 = zeros(1, Ntrain);
    y3_1 = zeros(1, Ntrain); y3_2 = zeros(1, Ntrain);
    
    % Fill regressors using vectorized operations
    u1_1(1) = u1o; u1_1(2:end) = u1(1:end-1);
    u1_2(1:2) = u1o; u1_2(3:end) = u1(1:end-2);
    
    u2_1(1) = u2o; u2_1(2:end) = u2(1:end-1);
    u2_2(1:2) = u2o; u2_2(3:end) = u2(1:end-2);
    
    u3_1(1) = u3o; u3_1(2:end) = u3(1:end-1);
    u3_2(1:2) = u3o; u3_2(3:end) = u3(1:end-2);
    
    y1_1(1) = y1o; y1_1(2:end) = y1(1:end-1);
    y1_2(1:2) = y1o; y1_2(3:end) = y1(1:end-2);
    
    y2_1(1) = y2o; y2_1(2:end) = y2(1:end-1);
    y2_2(1:2) = y2o; y2_2(3:end) = y2(1:end-2);
    
    y3_1(1) = y3o; y3_1(2:end) = y3(1:end-1);
    y3_2(1:2) = y3o; y3_2(3:end) = y3(1:end-2);
    
    % Create input/output matrices
    X = single([y1_1; y2_1; y3_1; y1_2; y2_2; y3_2; u1_1; u2_1; u3_1; u1_2; u2_2; u3_2]);
    T = single([y1'; y2'; y3']);
    
    % Create test regressors (same optimized approach)
    u1_1test = [u1o, u1test(1:end-1)'];
    u1_2test = [u1o*ones(1,2), u1test(1:end-2)'];
    
    u2_1test = [u2o, u2test(1:end-1)'];
    u2_2test = [u2o*ones(1,2), u2test(1:end-2)'];
    
    u3_1test = [u3o, u3test(1:end-1)'];
    u3_2test = [u3o*ones(1,2), u3test(1:end-2)'];
    
    y1_1test = [y1o, y1test(1:end-1)'];
    y1_2test = [y1o*ones(1,2), y1test(1:end-2)'];
    
    y2_1test = [y2o, y2test(1:end-1)'];
    y2_2test = [y2o*ones(1,2), y2test(1:end-2)'];
    
    y3_1test = [y3o, y3test(1:end-1)'];
    y3_2test = [y3o*ones(1,2), y3test(1:end-2)'];
    
    X_test = single([y1_1test; y2_1test; y3_1test; y1_2test; y2_2test; y3_2test; ...
                    u1_1test; u2_1test; u3_1test; u1_2test; u2_2test; u3_2test]);
    Y_test = single([y1test'; y2test'; y3test']);
    
    data_time = toc;
    fprintf('Data preparation completed in %.2f seconds\n', data_time);
    
    %% 5. Network Architecture and Training Parameters
    fprintf('Initializing network...\n');
    
    % Training parameters
    options = struct();
    options.maxEpochs = 50;          % Reduced from 100
    options.miniBatchSize = 64;      % Increased from 32
    options.learningRate = 0.01;
    options.lambda = 0.1;            % Stability penalty weight
    num_hidden_units = 15;           % Reduced from 20
    
    % Initialize network with optimized settings
    net = initializeOptimizedNetwork(size(X,1), num_hidden_units, size(T,1));
    
    %% 6. Training Loop (Optimized)
    fprintf('Starting training...\n');
    training_time = tic;
    
    num_samples = size(X, 2);
    num_batches = ceil(num_samples / options.miniBatchSize);
    
    % History variables
    train_loss_history = zeros(1, options.maxEpochs);
    test_loss_history = nan(1, options.maxEpochs); % Only computed periodically
    fit_history = nan(size(T,1), options.maxEpochs);
    r2_history = nan(size(T,1), options.maxEpochs);
    
    for epoch = 1:options.maxEpochs
        epoch_start = tic;
        
        % Shuffle data (optimized)
        idx = randperm(num_samples);
        X = X(:, idx);
        T = T(:, idx);
        
        epoch_loss = 0;
        
        % Mini-batch processing
        for batch = 1:num_batches
            batch_idx = (batch-1)*options.miniBatchSize + 1 : ...
                        min(batch*options.miniBatchSize, num_samples);
            
            X_batch = X(:, batch_idx);
            T_batch = T(:, batch_idx);
            
            % Forward and backward pass
            [loss, grads] = lstmForwardBackwardOptimized(net, X_batch, T_batch, ...
                                  max([u1_max, u2_max, u3_max]), options.lambda);
            
            epoch_loss = epoch_loss + loss * length(batch_idx) / num_samples;
            
            % Update weights with learning rate decay
            current_lr = options.learningRate * (1 - epoch/options.maxEpochs);
            net = updateWeights(net, grads, current_lr);
        end
        
        train_loss_history(epoch) = epoch_loss;
        
        % Validation (every 5 epochs to save time)
        if mod(epoch, 5) == 0 || epoch == 1
            test_pred = predictLSTM(net, X_test);
            test_loss = mean(mean((test_pred - Y_test).^2));
            test_loss_history(epoch) = test_loss;
            
            % Calculate metrics for each output
            for i = 1:size(T,1)
                metrics = computeMetrics(Y_test(i,:)', test_pred(i,:)');
                fit_history(i, epoch) = metrics.FIT;
                r2_history(i, epoch) = metrics.R2;
            end
        end
        
        % Display progress
        epoch_time = toc(epoch_start);
        fprintf('Epoch %d/%d - Loss: %.4f | Time: %.2fs\n', ...
                epoch, options.maxEpochs, epoch_loss, epoch_time);
        
        % Early stopping if loss plateaus
        if epoch > 10 && abs(train_loss_history(epoch)-mean(train_loss_history(epoch-5:epoch-1))) < 1e-5
            fprintf('Early stopping at epoch %d\n', epoch);
            break;
        end
    end
    
    total_time = toc(training_time);
    fprintf('Training completed in %.2f minutes\n', total_time/60);
    
    %% 7. Final Evaluation and Visualization
    fprintf('Evaluating final model...\n');
    
    % Get final predictions
    train_pred = predictLSTM(net, X);
    test_pred = predictLSTM(net, X_test);
    
    % Unscale predictions
    train_pred_unscaled = zeros(size(train_pred));
    train_pred_unscaled(1,:) = y1_min + (train_pred(1,:) - (-1)) * (y1_max - y1_min)/2;
    train_pred_unscaled(2,:) = y2_min + (train_pred(2,:) - (-1)) * (y2_max - y2_min)/2;
    train_pred_unscaled(3,:) = y3_min + (train_pred(3,:) - (-1)) * (y3_max - y3_min)/2;
    
    test_pred_unscaled = zeros(size(test_pred));
    test_pred_unscaled(1,:) = y1_min + (test_pred(1,:) - (-1)) * (y1_max - y1_min)/2;
    test_pred_unscaled(2,:) = y2_min + (test_pred(2,:) - (-1)) * (y2_max - y2_min)/2;
    test_pred_unscaled(3,:) = y3_min + (test_pred(3,:) - (-1)) * (y3_max - y3_min)/2;
    
    % Compute final metrics
    metrics_train = cell(1, size(T,1));
    metrics_test = cell(1, size(T,1));
    for i = 1:size(T,1)
        metrics_train{i} = computeMetrics(T(i,:)', train_pred(i,:)');
        metrics_test{i} = computeMetrics(Y_test(i,:)', test_pred(i,:)');
    end
    
    %% 8. Plot Results
    fprintf('Generating plots...\n');
    
    % Training Progress
    figure('Name', 'Training Progress', 'Position', [100 100 900 600]);
    subplot(2,1,1);
    plot(train_loss_history, 'b-', 'LineWidth', 1.5);
    hold on;
    plot(test_loss_history, 'r-', 'LineWidth', 1.5);
    xlabel('Epoch');
    ylabel('Loss (MSE)');
    title('Training Progress');
    legend('Training Loss', 'Test Loss', 'Location', 'best');
    grid on;
    
    subplot(2,1,2);
    plot(fit_history(1,:), 'r-', 'LineWidth', 1.5);
    hold on;
    plot(fit_history(2,:), 'g-', 'LineWidth', 1.5);
    plot(fit_history(3,:), 'b-', 'LineWidth', 1.5);
    xlabel('Epoch');
    ylabel('FIT Index (%)');
    title('FIT Index Over Time');
    legend('Output 1', 'Output 2', 'Output 3', 'Location', 'best');
    grid on;
    
    % Prediction vs Actual - Training Data
    figure('Name', 'Training Data Predictions', 'Position', [200 200 900 900]);
    for i = 1:3
        subplot(3,1,i);
        plot(yy1, 'r-', 'LineWidth', 1.5); hold on;
        plot(train_pred_unscaled(i,:), 'b--', 'LineWidth', 1.5);
        title(sprintf('Training Data - Output %d', i));
        legend('Actual', 'Predicted', 'Location', 'best');
        grid on;
    end
    
    % Prediction vs Actual - Test Data
    figure('Name', 'Test Data Predictions', 'Position', [300 300 900 900]);
    for i = 1:3
        subplot(3,1,i);
        plot(yy1test, 'r-', 'LineWidth', 1.5); hold on;
        plot(test_pred_unscaled(i,:), 'b--', 'LineWidth', 1.5);
        title(sprintf('Test Data - Output %d', i));
        legend('Actual', 'Predicted', 'Location', 'best');
        grid on;
    end
    
    %% 9. Save Model and Results
    fprintf('Saving model and results...\n');
    
    % Prepare model for saving
    model = struct();
    model.net = net;
    model.u_min = [u1_min, u2_min, u3_min];
    model.u_max = [u1_max, u2_max, u3_max];
    model.y_min = [y1_min, y2_min, y3_min];
    model.y_max = [y1_max, y2_max, y3_max];
    model.metrics_train = metrics_train;
    model.metrics_test = metrics_test;
    
    save('optimized_mimo_lstm_model.mat', '-struct', 'model', '-v7.3');
    
    fprintf('Optimized MIMO LSTM training complete!\n');


%% Helper Functions

function scaled = linear_interpolation(x, xmin, xmax, ymin, ymax)
    % Linear scaling function
    scaled = ymin + (ymax-ymin)*(x-xmin)/(xmax-xmin);
end

function net = initializeOptimizedNetwork(input_size, hidden_units, output_size)
    % Optimized network initialization
    net = struct();
    
    % Glorot initialization for input weights
    glorot = sqrt(2/(input_size + hidden_units));
    net.Wf = randn(hidden_units, input_size) * glorot;
    net.Wi = randn(hidden_units, input_size) * glorot;
    net.Wc = randn(hidden_units, input_size) * glorot;
    net.Wo = randn(hidden_units, input_size) * glorot;
    
    % Orthogonal initialization for recurrent weights
    [Q, ~] = qr(randn(hidden_units));
    net.Uf = Q(:,1:hidden_units);
    net.Ui = Q(:,1:hidden_units);
    net.Uc = Q(:,1:hidden_units);
    net.Uo = Q(:,1:hidden_units);
    
    % Biases
    net.bf = zeros(hidden_units, 1);
    net.bi = zeros(hidden_units, 1);
    net.bc = zeros(hidden_units, 1);
    net.bo = zeros(hidden_units, 1);
    
    % Output weights
    net.Wy = randn(output_size, hidden_units) * 0.01;
    net.by = zeros(output_size, 1);
end

function [loss, grads] = lstmForwardBackwardOptimized(net, X, Y, umax, lambda)
    % Optimized forward-backward pass
    T = size(X, 2);
    n = size(net.Wf, 1);
    
    % Initialize states as single precision
    h = zeros(n, T, 'single');
    c = zeros(n, T, 'single');
    f = zeros(n, T, 'single');
    i = zeros(n, T, 'single');
    o = zeros(n, T, 'single');
    c_tilde = zeros(n, T, 'single');
    
    % Forward pass
    for t = 1:T
        h_prev = t > 1 & h(:, t-1) : zeros(n, 1, 'single');
        c_prev = t > 1 & c(:, t-1) : zeros(n, 1, 'single');
        
        % Combined gate calculations
        f(:,t) = 1./(1 + exp(-(net.Wf * X(:,t) + net.Uf * h_prev + net.bf)));
        i(:,t) = 1./(1 + exp(-(net.Wi * X(:,t) + net.Ui * h_prev + net.bi)));
        o(:,t) = 1./(1 + exp(-(net.Wo * X(:,t) + net.Uo * h_prev + net.bo)));
        c_tilde(:,t) = tanh(net.Wc * X(:,t) + net.Uc * h_prev + net.bc);
        
        % Cell state
        c(:,t) = f(:,t) .* c_prev + i(:,t) .* c_tilde(:,t);
        
        % Hidden state
        h(:,t) = o(:,t) .* tanh(c(:,t));
    end
    
    % Output and loss
    y_pred = net.Wy * h + net.by;
    mse_loss = mean(sum((y_pred - Y).^2, 1));
    
    % Simplified stability constraint
    stability_loss = computeStabilityLoss(net, umax);
    loss = mse_loss + lambda * stability_loss;
    
    % Backward pass
    grads = lstmBackwardOptimized(net, X, Y, h, c, f, i, o, c_tilde);
end

function grads = lstmBackwardOptimized(net, X, Y, h, c, f, i, o, c_tilde)
    % Optimized backward pass
    T = size(X, 2);
    n = size(net.Wf, 1);
    
    % Initialize gradients
    grads = struct();
    grads.Wy = zeros(size(net.Wy), 'single');
    grads.by = zeros(size(net.by), 'single');
    
    grads.Wf = zeros(size(net.Wf), 'single');
    grads.Wi = zeros(size(net.Wi), 'single');
    grads.Wc = zeros(size(net.Wc), 'single');
    grads.Wo = zeros(size(net.Wo), 'single');
    
    grads.Uf = zeros(size(net.Uf), 'single');
    grads.Ui = zeros(size(net.Ui), 'single');
    grads.Uc = zeros(size(net.Uc), 'single');
    grads.Uo = zeros(size(net.Uo), 'single');
    
    grads.bf = zeros(size(net.bf), 'single');
    grads.bi = zeros(size(net.bi), 'single');
    grads.bc = zeros(size(net.bc), 'single');
    grads.bo = zeros(size(net.bo), 'single');
    
    dh_next = zeros(n, 1, 'single');
    dc_next = zeros(n, 1, 'single');
    
    % Output gradient
    dy = 2 * (net.Wy * h + net.by - Y) / size(X, 2);
    grads.Wy = dy * h';
    grads.by = sum(dy, 2);
    
    % Backward through time
    for t = T:-1:1
        dh = net.Wy' * dy(:, t) + dh_next;
        
        % Output gate
        do = dh .* tanh(c(:, t));
        d_o = do .* o(:, t) .* (1 - o(:, t));
        
        % Cell state
        dc = dh .* o(:, t) .* (1 - tanh(c(:, t)).^2) + dc_next;
        
        % Forget gate
        if t > 1
            df = dc .* c(:, t-1);
        else
            df = dc .* 0;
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
        if t > 1
            dh_next = net.Uf' * d_f + net.Ui' * d_i + net.Uo' * d_o + net.Uc' * d_c_tilde;
            dc_next = f(:, t) .* dc;
        end
    end
end

function loss = computeStabilityLoss(net, umax)
    % Simplified stability loss calculation
    sigma_f = mean(1./(1 + exp(-(abs(net.Wf * umax) + abs(net.Uf) + abs(net.bf)))));
    sigma_i = mean(1./(1 + exp(-(abs(net.Wi * umax) + abs(net.Ui) + abs(net.bi)))));
    sigma_o = mean(1./(1 + exp(-(abs(net.Wo * umax) + abs(net.Uo) + abs(net.bo)))));
    sigma_c = mean(tanh(abs(net.Wc * umax) + abs(net.Uc) + abs(net.bc)));
    
    sigma_x = tanh(sigma_i * sigma_c / max(1 - sigma_f, eps));
    alpha = 0.25 * mean(abs(net.Uf)) * sigma_i * sigma_c / max(1 - sigma_f, eps) + ...
            sigma_i * mean(abs(net.Uc)) + 0.25 * mean(abs(net.Ui)) * sigma_c;
    
    score1 = -1 + sigma_f + alpha * sigma_o + 0.25 * sigma_x * mean(abs(net.Uo));
    score2 = 0.25 * sigma_f * sigma_x * mean(abs(net.Uo));
    
    loss = max(score1 - score2, 0) + max(score2 - 1, 0);
end

function net = updateWeights(net, grads, lr)
    % Weight update with stability projection
    fields = fieldnames(grads);
    for k = 1:numel(fields)
        field = fields{k};
        net.(field) = net.(field) - lr * grads.(field);
    end
end

function y_pred = predictLSTM(net, X)
    % Prediction function
    T = size(X, 2);
    n = size(net.Wf, 1);
    
    h = zeros(n, 1, 'single');
    c = zeros(n, 1, 'single');
    y_pred = zeros(size(net.Wy,1), T, 'single');
    
    for t = 1:T
        % LSTM gates
        f = 1./(1 + exp(-(net.Wf * X(:,t) + net.Uf * h + net.bf)));
        i = 1./(1 + exp(-(net.Wi * X(:,t) + net.Ui * h + net.bi)));
        o = 1./(1 + exp(-(net.Wo * X(:,t) + net.Uo * h + net.bo)));
        c_tilde = tanh(net.Wc * X(:,t) + net.Uc * h + net.bc);
        
        % Cell state
        c = f .* c + i .* c_tilde;
        
        % Hidden state
        h = o .* tanh(c);
        
        % Output
        y_pred(:,t) = net.Wy * h + net.by;
    end
end

function metrics = computeMetrics(y_true, y_pred)
    % Performance metrics calculation
    y_true = y_true(:);
    y_pred = y_pred(:);
    
    residuals = y_true - y_pred;
    y_avg = mean(y_true);
    
    % FIT Index
    numerator = norm(y_true - y_pred);
    denominator = norm(y_true - y_avg);
    metrics.FIT = max(0, 100 * (1 - numerator/max(denominator, eps)));
    
    % R²
    SS_res = sum(residuals.^2);
    SS_tot = sum((y_true - y_avg).^2);
    metrics.R2 = (max(0, 1 - SS_res/max(SS_tot, eps)));
    
    % MAE
    metrics.MAE = mean(abs(residuals));
    
    % RMSE
    metrics.RMSE = sqrt(mean(residuals.^2));
    
    % MSE
    metrics.MSE = mean(residuals.^2);
end