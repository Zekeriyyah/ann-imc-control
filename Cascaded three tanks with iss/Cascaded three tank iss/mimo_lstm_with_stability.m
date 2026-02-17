%% MIMO LSTM with Stability Constraints and Visualizations
% Complete implementation with training monitoring and stability enforcement

function mimo_lstm_with_stability()
    %% 1. Load and Prepare Data
    load train_data
    load test_data
    
    % Extract training data
    train_outputs = [train.training.signals(1).values, ...
                    train.training.signals(3).values, ...
                    train.training.signals(5).values]';
                
    train_inputs = [train.training.signals(2).values, ...
                   train.training.signals(4).values, ...
                   train.training.signals(6).values]';
               
    % Extract testing data           
    test_outputs = [test.testing.signals(1).values, ...
                   test.testing.signals(3).values, ...
                   test.testing.signals(5).values]';
               
    test_inputs = [test.testing.signals(2).values, ...
                  test.testing.signals(4).values, ...
                  test.testing.signals(6).values]';
    
    %% 2. Normalize Data
    [norm_train_in, input_scale] = normalize_data(train_inputs, -1, 1);
    [norm_train_out, output_scale] = normalize_data(train_outputs, -1, 1);
    norm_test_in = normalize_data(test_inputs, -1, 1, input_scale);
    norm_test_out = normalize_data(test_outputs, -1, 1, output_scale);
    
    %% 3. Create Time-Lagged Features
    % Using 2 time steps of history
    [X_train, Y_train] = create_time_lagged(norm_train_in, norm_train_out, 2);
    [X_test, Y_test] = create_time_lagged(norm_test_in, norm_test_out, 2);
    
    %% 4. Initialize LSTM Network
    input_size = size(X_train, 1);
    output_size = size(Y_train, 1);
    hidden_units = 15;  % Number of LSTM units
    
    net = initialize_lstm(input_size, hidden_units, output_size);
    
    %% 5. Training Parameters
    params = struct();
    params.maxEpochs = 300;
    params.batchSize = 64;
    params.learningRate = 0.005;
    params.lambda = 0.1;      % Stability penalty weight
    params.momentum = 0.9;    % For gradient momentum
    params.gradClip = 1.0;    % Gradient clipping threshold
    
    %% 6. Train LSTM with Live Visualizations
    max_input_scale = max(input_scale.old_max - input_scale.old_min);
    
    % Create figure for live plotting
    fig = figure('Position', [100 100 1200 800], 'Name', 'Training Progress');
    
    % Loss plot
    subplot(2,2,1); 
    h_loss = plot(0,0,'b-', 0,0,'r-');
    title('Training Progress'); 
    xlabel('Epoch'); 
    ylabel('Loss');
    legend('Train','Test'); 
    grid on;
    
    % Stability indicator
    subplot(2,2,2); 
    h_stable = stairs(0,0,'k-');
    title('Stability Status'); 
    xlabel('Epoch'); 
    ylabel('Stable (1/0)');
    ylim([-0.1 1.1]); 
    grid on;
    
    % R-squared fit
    subplot(2,2,3); 
    h_fit = plot(0,0,'r-', 0,0,'g-', 0,0,'b-');
    title('R² Fit'); 
    xlabel('Epoch'); 
    ylabel('R²');
    legend('Output 1','Output 2','Output 3'); 
    grid on;
    
    % Alpha value
    subplot(2,2,4); 
    h_alpha = plot(0,0,'m-');
    title('Alpha Value'); 
    xlabel('Epoch'); 
    ylabel('Alpha');
    grid on;
    
    % Initialize tracking variables
    train_loss_history = [];
    test_loss_history = [];
    stability_history = [];
    fit_history = [];
    alpha_history = [];
    
    % Initialize momentum
    momentum = struct();
    fields = fieldnames(net);
    for k = 1:numel(fields)
        momentum.(fields{k}) = zeros(size(net.(fields{k})));
    end
    
    % Initialize statistics
    stats = struct();
    stats.s_bar_g = 0.25;     % Average gate derivative
    stats.c_bar = 0;          % Average cell state
    stats.std_i = 0.5;        % Std of input gate
    
    % Training loop
    for epoch = 1:params.maxEpochs
        % Shuffle data
        idx = randperm(size(X_train, 2));
        X_train = X_train(:, idx);
        Y_train = Y_train(:, idx);
        
        epoch_loss = 0;
        num_batches = ceil(size(X_train, 2) / params.batchSize);
        
        for batch = 1:num_batches
            % Get batch
            start_idx = (batch-1)*params.batchSize + 1;
            end_idx = min(batch*params.batchSize, size(X_train, 2));
            
            X_batch = X_train(:, start_idx:end_idx);
            Y_batch = Y_train(:, start_idx:end_idx);
            
            % Forward and backward pass
            [loss, grads, batch_stats] = lstm_forward_backward(...
                net, X_batch, Y_batch, max_input_scale, params.lambda, stats);
            
            % Update running statistics
            stats.s_bar_g = params.momentum*stats.s_bar_g + (1-params.momentum)*batch_stats.s_bar_g;
            stats.c_bar = params.momentum*stats.c_bar + (1-params.momentum)*batch_stats.c_bar;
            stats.std_i = params.momentum*stats.std_i + (1-params.momentum)*batch_stats.std_i;
            
            % Clip gradients
            grads = clip_gradients(grads, params.gradClip);
            
            % Update weights with momentum
            for k = 1:numel(fields)
                momentum.(fields{k}) = params.momentum*momentum.(fields{k}) + params.learningRate*grads.(fields{k});
                net.(fields{k}) = net.(fields{k}) - momentum.(fields{k});
            end
            
            % Enforce stability if needed
            if ~check_stability(net, max_input_scale, stats)
                net = project_to_stability(net, max_input_scale, stats);
            end
            
            epoch_loss = epoch_loss + loss * (end_idx - start_idx + 1) / size(X_train, 2);
        end
        
        % Evaluate on test set
        test_pred = predict_lstm(net, X_test);
        test_loss = mean(mean((test_pred - Y_test).^2));
        
        % Calculate metrics
        train_loss_history(end+1) = epoch_loss;
        test_loss_history(end+1) = test_loss;
        stability_history(end+1) = check_stability(net, max_input_scale, stats);
        fit_history(:,end+1) = calculate_r2(Y_test, test_pred);
        [~, ~, alpha] = compute_stability_metrics(net, max_input_scale, stats);
        alpha_history(end+1) = alpha;
        
        % Update plots every 5 epochs
        if mod(epoch,5) == 0 || epoch == 1
            epochs = 1:epoch;
            
            set(h_loss(1), 'XData',epochs, 'YData',train_loss_history);
            set(h_loss(2), 'XData',epochs, 'YData',test_loss_history);
            
            set(h_stable, 'XData',epochs, 'YData',stability_history);
            
            set(h_fit(1), 'XData',epochs, 'YData',fit_history(1,:));
            set(h_fit(2), 'XData',epochs, 'YData',fit_history(2,:));
            set(h_fit(3), 'XData',epochs, 'YData',fit_history(3,:));
            
            set(h_alpha, 'XData',epochs, 'YData',alpha_history);
            
            drawnow;
        end
        
        % Display progress
        if mod(epoch, 10) == 0
            fprintf('Epoch %d/%d - Loss: %.4f | Test Loss: %.4f | Stable: %d\n', ...
                    epoch, params.maxEpochs, epoch_loss, test_loss, stability_history(end));
        end
    end
    
    %% 7. Evaluate Model
    % Training predictions
    train_pred = predict_lstm(net, X_train);
    train_pred = denormalize_data(train_pred, output_scale);
    
    % Test predictions
    test_pred = predict_lstm(net, X_test);
    test_pred = denormalize_data(test_pred, output_scale);
    
    % Calculate metrics
    train_metrics = calculate_metrics(train_outputs(:,3:end), train_pred);
    test_metrics = calculate_metrics(test_outputs(:,3:end), test_pred);
    
    disp('Training Metrics:');
    disp(train_metrics);
    disp('Test Metrics:');
    disp(test_metrics);
    
    %% 8. Plot Final Results
    time_train = train.training.time(3:end);
    time_test = test.testing.time(3:end);
    
    plot_results(time_train, train_outputs(:,3:end), train_pred, 'Training');
    plot_results(time_test, test_outputs(:,3:end), test_pred, 'Testing');
    
    % Save trained model
    save('trained_lstm_model.mat', 'net', 'stats', 'input_scale', 'output_scale');
end

%% Core LSTM Functions
function net = initialize_lstm(input_size, hidden_units, output_size)
    % Initialize LSTM weights using Xavier/Glorot initialization
    scale = sqrt(2/(input_size + hidden_units));
    
    net = struct();
    
    % Input weights
    net.Wf = randn(hidden_units, input_size) * scale; % Forget gate
    net.Wi = randn(hidden_units, input_size) * scale; % Input gate
    net.Wc = randn(hidden_units, input_size) * scale; % Cell state
    net.Wo = randn(hidden_units, input_size) * scale; % Output gate
    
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

function [loss, grads, stats] = lstm_forward_backward(net, X, Y, input_scale, lambda, stats)
    % Forward pass
    [h, c, f, i, o, c_tilde] = lstm_forward(net, X);
    
    % Output
    y_pred = net.Wy * h + net.by;
    
    % MSE loss
    mse_loss = mean(sum((y_pred - Y).^2, 1));
    
    % Stability constraint loss
    [iss_loss, iss_grad] = stability_constraint(net, input_scale, stats);
    
    % Total loss
    loss = mse_loss + lambda * iss_loss;
    
    % Backward pass
    grads = lstm_backward(net, X, Y, h, c, f, i, o, c_tilde);
    
    % Add stability gradients
    if lambda > 0
        grads = add_gradients(grads, iss_grad, lambda);
    end
    
    % Compute batch statistics
    stats.s_bar_g = 0.5*(mean(f.*(1-f), 'all') + mean(i.*(1-i), 'all'));
    stats.c_bar = mean(tanh(c_tilde), 'all');
    stats.std_i = std(i(:));
end

function [h, c, f, i, o, c_tilde] = lstm_forward(net, X)
    % LSTM forward pass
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

function grads = lstm_backward(net, X, Y, h, c, f, i, o, c_tilde)
    % LSTM backward pass
    T = size(X, 2);
    n = size(net.Wf, 1);
    output_size = size(net.Wy, 1);
    
    % Initialize gradients
    grads = struct();
    fields = fieldnames(net);
    for k = 1:numel(fields)
        grads.(fields{k}) = zeros(size(net.(fields{k})));
    end
    
    % Output gradient
    dy = 2 * (net.Wy * h + net.by - Y) / T;
    grads.Wy = dy * h';
    grads.by = sum(dy, 2);
    
    % Initialize hidden state gradients
    dh_next = zeros(n, 1);
    dc_next = zeros(n, 1);
    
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
            df = dc .* zeros(n, 1);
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
end

%% Stability Constraint Functions
function [loss, grad] = stability_constraint(net, input_scale, stats)
    % Implements the improved alpha formulation for stability constraints
    try
        % Calculate sigma bounds using spectral norms
        sigma_f = sigmoid(norm(net.Wf * input_scale, 2) + norm(net.Uf, 2) + norm(net.bf, 2));
        sigma_i = sigmoid(norm(net.Wi * input_scale, 2) + norm(net.Ui, 2) + norm(net.bi, 2));
        sigma_c = tanh(norm(net.Wc * input_scale, 2) + norm(net.Uc, 2) + norm(net.bc, 2));
        
        % Improved alpha calculation
        denominator = max(1-sigma_f, 1e-6);
        term1 = stats.s_bar_g * norm(net.Uf, 2) * (sigma_i*sigma_c)/denominator;
        term2 = sigma_i * norm(net.Uc .* (1-stats.c_bar.^2), 2);
        term3 = norm(net.Ui .* stats.std_i, 2) * sigma_c;
        alpha = term1 + term2 + term3;
        
        % Stability conditions
        sigma_x = tanh(sigma_i*sigma_c/denominator);
        score1 = -1 + sigma_f + alpha*stats.s_bar_g*norm(net.Uo, 2);
        score2 = stats.s_bar_g * sigma_f * norm(net.Uo, 2);
        
        % Penalize violations
        loss = max(score1 - score2, 0) + max(score2 - 1, 0);
        
        % Numerical gradients (simplified)
        grad = struct();
        if loss > 0
            grad = compute_numerical_gradients(net, input_scale, stats);
        end
    catch
        loss = 1e6;
        grad = struct();
    end
end

function isStable = check_stability(net, input_scale, stats)
    % Check if network satisfies stability conditions
    try
        [sigma_f, sigma_i, sigma_c] = compute_sigma_bounds(net, input_scale);
        
        % Improved alpha formulation
        denominator = max(1-sigma_f, 1e-6);
        term1 = stats.s_bar_g * norm(net.Uf, 2) * (sigma_i*sigma_c)/denominator;
        term2 = sigma_i * norm(net.Uc .* (1-stats.c_bar.^2), 2);
        term3 = norm(net.Ui .* stats.std_i, 2) * sigma_c;
        alpha = term1 + term2 + term3;
        
        % Stability conditions
        sigma_x = tanh(sigma_i*sigma_c/denominator);
        score1 = -1 + sigma_f + alpha*stats.s_bar_g*norm(net.Uo, 2);
        score2 = stats.s_bar_g * sigma_f * norm(net.Uo, 2);
        
        isStable = (score1 < score2) && (score2 < 1);
    catch
        isStable = false;
    end
end

function [isStable, score, alpha] = compute_stability_metrics(net, input_scale, stats)
    % Extended stability check that returns alpha value
    [sigma_f, sigma_i, sigma_c] = compute_sigma_bounds(net, input_scale);
    
    % Improved alpha formulation
    denominator = max(1-sigma_f, 1e-6);
    term1 = stats.s_bar_g * norm(net.Uf,2) * (sigma_i*sigma_c)/denominator;
    term2 = sigma_i * norm(net.Uc.*(1-stats.c_bar.^2),2);
    term3 = norm(net.Ui.*stats.std_i,2) * sigma_c;
    alpha = term1 + term2 + term3;
    
    % Stability conditions
    sigma_x = tanh(sigma_i*sigma_c/denominator);
    score1 = -1 + sigma_f + alpha*stats.s_bar_g*norm(net.Uo,2);
    score2 = stats.s_bar_g * sigma_f * norm(net.Uo,2);
    
    isStable = (score1 < score2) && (score2 < 1);
    score = score1 - score2;
end

function net = project_to_stability(net, input_scale, stats)
    % Project weights to satisfy stability constraints
    scale_factor = 0.95; % Conservative scaling
    
    % Scale recurrent weights
    net.Uf = net.Uf * scale_factor;
    net.Ui = net.Ui * scale_factor;
    net.Uc = net.Uc * scale_factor;
    net.Uo = net.Uo * scale_factor;
    
    % Recompute statistics after projection
    [~, stats] = lstm_forward_backward(net, randn(size(net.Wf, 2), 10), ...
                                      zeros(size(net.Wy, 1), 10), input_scale, 0, stats);
end

%% Utility Functions
function [normalized, scale] = normalize_data(data, new_min, new_max, varargin)
    % Normalize data to [new_min, new_max] range
    if nargin > 3
        % Use provided scale
        scale = varargin{1};
        old_min = scale.old_min;
        old_max = scale.old_max;
    else
        % Compute new scale
        old_min = min(data, [], 2);
        old_max = max(data, [], 2);
        scale = struct('old_min', old_min, 'old_max', old_max, ...
                      'new_min', new_min, 'new_max', new_max);
    end
    
    % Normalize
    normalized = new_min + (data - old_min) .* (new_max - new_min) ./ (old_max - old_min);
    normalized = max(min(normalized, new_max), new_min); % Clip to bounds
end

function denormalized = denormalize_data(data, scale)
    % Convert back to original scale
    denormalized = scale.old_min + (data - scale.new_min) .* ...
                  (scale.old_max - scale.old_min) / (scale.new_max - scale.new_min);
end

function [X, Y] = create_time_lagged(inputs, outputs, num_lags)
    % Create time-lagged features
    N = size(inputs, 2);
    num_features = size(inputs, 1) + size(outputs, 1);
    
    X = zeros(num_features * num_lags, N - num_lags);
    Y = outputs(:, num_lags+1:end);
    
    for t = num_lags+1:N
        % Stack lagged inputs and outputs
        features = [];
        for lag = 1:num_lags
            features = [features; outputs(:, t-lag); inputs(:, t-lag)];
        end
        X(:, t-num_lags) = features;
    end
end

function y_pred = predict_lstm(net, X)
    % Make predictions using LSTM
    [h, ~, ~, ~, ~, ~] = lstm_forward(net, X);
    y_pred = net.Wy * h + net.by;
end

function grads = clip_gradients(grads, threshold)
    % Clip gradients to prevent explosion
    fields = fieldnames(grads);
    for k = 1:numel(fields)
        grad_norm = norm(grads.(fields{k})(:));
        if grad_norm > threshold
            grads.(fields{k}) = grads.(fields{k}) * (threshold / grad_norm);
        end
    end
end

function grads = add_gradients(grads1, grads2, scale)
    % Add two gradient structures
    grads = grads1;
    fields = fieldnames(grads2);
    for k = 1:numel(fields)
        if isfield(grads1, fields{k})
            grads.(fields{k}) = grads1.(fields{k}) + scale * grads2.(fields{k});
        else
            grads.(fields{k}) = scale * grads2.(fields{k});
        end
    end
end

function grad = compute_numerical_gradients(net, input_scale, stats)
    % Numerical gradients for stability constraints
    epsilon = 1e-6;
    grad = struct();
    params = {'Uf', 'Ui', 'Uc', 'Uo'};
    
    for k = 1:numel(params)
        param = params{k};
        original = net.(param);
        grad.(param) = zeros(size(original));
        
        for i = 1:numel(original)
            % Positive perturbation
            net.(param)(i) = original(i) + epsilon;
            loss_plus = stability_constraint(net, input_scale, stats);
            
            % Negative perturbation
            net.(param)(i) = original(i) - epsilon;
            loss_minus = stability_constraint(net, input_scale, stats);
            
            % Central difference
            grad.(param)(i) = (loss_plus - loss_minus) / (2 * epsilon);
            
            % Reset parameter
            net.(param)(i) = original(i);
        end
    end
end

function [sigma_f, sigma_i, sigma_c] = compute_sigma_bounds(net, input_scale)
    % Compute sigma bounds for each gate
    sigma_f = sigmoid(norm(net.Wf * input_scale, 2) + norm(net.Uf, 2) + norm(net.bf, 2));
    sigma_i = sigmoid(norm(net.Wi * input_scale, 2) + norm(net.Ui, 2) + norm(net.bi, 2));
    sigma_c = tanh(norm(net.Wc * input_scale, 2) + norm(net.Uc, 2) + norm(net.bc, 2));
end

function r2 = calculate_r2(y_true, y_pred)
    % Calculate R² for each output
    r2 = zeros(size(y_true,1),1);
    for i = 1:size(y_true,1)
        ss_res = sum((y_true(i,:) - y_pred(i,:)).^2);
        ss_tot = sum((y_true(i,:) - mean(y_true(i,:))).^2);
        r2(i) = 1 - (ss_res/ss_tot);
    end
end

function metrics = calculate_metrics(y_true, y_pred)
    % Calculate performance metrics
    metrics = struct();
    for i = 1:size(y_true, 1)
        residuals = y_true(i,:) - y_pred(i,:);
        y_mean = mean(y_true(i,:));
        
        % R-squared
        ss_total = sum((y_true(i,:) - y_mean).^2);
        ss_res = sum(residuals.^2);
        metrics(i).R2 = 1 - (ss_res / ss_total);
        
        % RMSE
        metrics(i).RMSE = sqrt(mean(residuals.^2));
        
        % MAE
        metrics(i).MAE = mean(abs(residuals));
    end
end

function plot_results(time, y_true, y_pred, title_str)
    % Plot actual vs predicted results with error shading
    figure('Name', title_str, 'Position', [100 100 900 600]);
    colors = lines(size(y_true,1)); % Different colors for each output
    
    for i = 1:size(y_true, 1)
        subplot(size(y_true, 1), 1, i);
        
        % Main plot
        h1 = plot(time, y_true(i,:), 'Color', colors(i,:), 'LineWidth', 1.5);
        hold on;
        h2 = plot(time, y_pred(i,:), '--', 'Color', colors(i,:)*0.7, 'LineWidth', 1.5);
        
        % Error shading
        err = y_true(i,:) - y_pred(i,:);
        h3 = patch([time fliplr(time)], [y_pred(i,:)+err fliplr(y_pred(i,:)-err)], ...
             colors(i,:), 'FaceAlpha', 0.2, 'EdgeColor','none');
        
        % Formatting
        xlabel('Time'); 
        ylabel(['Output ' num2str(i)]);
        title([title_str ' - Output ' num2str(i)]);
        legend([h1 h2 h3], {'Actual', 'Predicted', 'Error'});
        grid on;
    end
end

function y = sigmoid(x)
    % Sigmoid activation function
    y = 1 ./ (1 + exp(-x));
end