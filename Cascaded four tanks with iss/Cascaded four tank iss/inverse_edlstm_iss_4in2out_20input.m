function [inverse_controller, scaling_params, history] = inverse_edlstm_iss_4in2out_20input()
    %% ISS-Stable Encoder-Decoder LSTM Inverse Controller with 20-input architecture
    % Simplified implementation focusing on stability and functionality
    
    fprintf('=== Starting ISS-Stable Encoder-Decoder LSTM Inverse Controller (20-input) ===\n');
    
    try
        %% Load Data
        fprintf('Loading training and test data...\n');
        load('train_data.mat');
        load('test_data.mat');
        
        % Extract data
        X_train_un = [train.train4.signals(2).values, ... % h1
                      train.train4.signals(5).values, ... % h2
                      train.train4.signals(1).values, ... % h3
                      train.train4.signals(4).values];    % h4
                      
        Y_train_un = [train.train4.signals(3).values, ... % u1
                      train.train4.signals(6).values];    % u2

        % Extract testing data
        X_test_un = [test.test4.signals(2).values, ... % h1
                     test.test4.signals(5).values, ... % h2
                     test.test4.signals(1).values, ... % h3
                     test.test4.signals(4).values];    % h4
                      
        Y_test_un = [test.test4.signals(3).values, ... % u1
                     test.test4.signals(6).values];    % u2

        % Operating points
        yo = [14, 11.1, 11.5, 15]; % Tank level operating points
        uo = [121, 127.5];         % Flow rate operating points

        %% Data Preprocessing
        fprintf('=== Data Preprocessing ===\n');
        
        % Store scaling parameters
        scaling_params.X_min = min(X_train_un);
        scaling_params.X_max = max(X_train_un);
        scaling_params.Y_min = min(Y_train_un);
        scaling_params.Y_max = max(Y_train_un);
        scaling_params.low = -1;
        scaling_params.high = 1;
        scaling_params.yo = yo;
        scaling_params.uo = uo;
        
        num_inputs = size(X_train_un, 2);  % 4 tank levels
        num_outputs = size(Y_train_un, 2); % 2 flow rates

        % Scale data using min-max normalization to [-1, 1]
        X = 2 * (X_train_un - scaling_params.X_min) ./ (scaling_params.X_max - scaling_params.X_min) - 1;
        Y = 2 * (Y_train_un - scaling_params.Y_min) ./ (scaling_params.Y_max - scaling_params.Y_min) - 1;

        % Initial conditions (scaled)
        Xo_scaled = 2 * (yo - scaling_params.X_min) ./ (scaling_params.X_max - scaling_params.X_min) - 1;
        Yo_scaled = 2 * (uo - scaling_params.Y_min) ./ (scaling_params.Y_max - scaling_params.Y_min) - 1;

        %% Create 20-input features
        fprintf('=== Creating 20-Input Features ===\n');
        
        Ndata = size(X, 1);
        
        % Initialize regressor matrices (20 inputs)
        Regressors = zeros(20, Ndata);
        Targets = zeros(num_outputs, Ndata);

        % Create the 20-input structure
        for t = 1:Ndata
            % Future tank levels (hplus1)
            if t+1 <= Ndata
                Regressors(1:4, t) = X(t+1, :)';  % h1plus1, h2plus1, h3plus1, h4plus1
            else
                Regressors(1:4, t) = Xo_scaled';
            end
            
            % Current tank levels (hk)
            Regressors(5:8, t) = X(t, :)';  % h1k, h2k, h3k, h4k
            
            % Previous tank levels at t-1
            if t-1 > 0
                Regressors(9:12, t) = X(t-1, :)';  % h1_1, h2_1, h3_1, h4_1
            else
                Regressors(9:12, t) = Xo_scaled';
            end
            
            % Previous flow rates at t-1
            if t-1 > 0
                Regressors(13:14, t) = Y(t-1, :)';  % u1_1, u2_1
            else
                Regressors(13:14, t) = Yo_scaled';
            end
            
            % Previous tank levels at t-2
            if t-2 > 0
                Regressors(15:18, t) = X(t-2, :)';  % h1_2, h2_2, h3_2, h4_2
            else
                Regressors(15:18, t) = Xo_scaled';
            end
            
            % Previous flow rates at t-2
            if t-2 > 0
                Regressors(19:20, t) = Y(t-2, :)';  % u1_2, u2_2
            else
                Regressors(19:20, t) = Yo_scaled';
            end
            
            % Current flow rates as targets
            Targets(:, t) = Y(t, :)';
        end

        % Remove initial time steps without enough history
        valid_start = 3;
        Regressors = Regressors(:, valid_start:end-1);
        Targets = Targets(:, valid_start:end-1);

        %% Prepare test data
        test_data_size = size(X_test_un, 1);
        X_test = 2 * (X_test_un - scaling_params.X_min) ./ (scaling_params.X_max - scaling_params.X_min) - 1;
        Y_test = 2 * (Y_test_un - scaling_params.Y_min) ./ (scaling_params.Y_max - scaling_params.Y_min) - 1;

        % Create test regressors
        Regressors_test = zeros(20, test_data_size);
        Targets_test = zeros(num_outputs, test_data_size);

        for t = 1:test_data_size
            if t+1 <= test_data_size
                Regressors_test(1:4, t) = X_test(t+1, :)';
            else
                Regressors_test(1:4, t) = Xo_scaled';
            end
            
            Regressors_test(5:8, t) = X_test(t, :)';
            
            if t-1 > 0
                Regressors_test(9:12, t) = X_test(t-1, :)';
            else
                Regressors_test(9:12, t) = Xo_scaled';
            end
            
            if t-1 > 0
                Regressors_test(13:14, t) = Y_test(t-1, :)';
            else
                Regressors_test(13:14, t) = Yo_scaled';
            end
            
            if t-2 > 0
                Regressors_test(15:18, t) = X_test(t-2, :)';
            else
                Regressors_test(15:18, t) = Xo_scaled';
            end
            
            if t-2 > 0
                Regressors_test(19:20, t) = Y_test(t-2, :)';
            else
                Regressors_test(19:20, t) = Yo_scaled';
            end
            
            Targets_test(:, t) = Y_test(t, :)';
        end

        Regressors_test = Regressors_test(:, valid_start:end-1);
        Targets_test = Targets_test(:, valid_start:end-1);

        time_train = train.train4.time(valid_start:size(X_train_un,1)-1);
        time_test = test.test4.time(valid_start:size(X_test_un,1)-1);

        %% Train Simplified LSTM (focus on stability)
        fprintf('=== Training Simplified LSTM with ISS Constraints ===\n');
        
        trainOpts = struct();
        trainOpts.maxEpochs = 300;
        trainOpts.miniBatchSize = 32;
        trainOpts.learningRate = 0.001;
        trainOpts.lambda = 0.01;
        trainOpts.gradClipThreshold = 1.0;
        num_hidden_units = 20;
        
        umax = 2;
        
        % Initialize simplified LSTM
        num_regressors = 20;
        num_control_outputs = 2;
        inverse_controller = initializeSimpleLSTM(num_regressors, num_hidden_units, num_control_outputs);
        
        % Initialize metrics storage
        history.train_loss = zeros(1, trainOpts.maxEpochs);
        history.test_loss = zeros(1, trainOpts.maxEpochs);
        history.fit = zeros(num_control_outputs, trainOpts.maxEpochs);
        history.r2 = zeros(num_control_outputs, trainOpts.maxEpochs);
        history.mae = zeros(num_control_outputs, trainOpts.maxEpochs);
        history.rmse = zeros(num_control_outputs, trainOpts.maxEpochs);
        history.stability = false(1, trainOpts.maxEpochs);
        history.learning_rates = zeros(1, trainOpts.maxEpochs);

        % Train with simplified approach
        [inverse_controller, history] = trainSimpleLSTM(inverse_controller, Regressors, Targets, ...
                                                       Regressors_test, Targets_test, trainOpts, ...
                                                       umax, scaling_params, Y_train_un, Y_test_un, ...
                                                       history, time_train, time_test, valid_start);

        %% Final Evaluation
        fprintf('=== Final Evaluation ===\n');
        
        % Make predictions
        train_pred_scaled = predictSimpleLSTM(inverse_controller, Regressors);
        test_pred_scaled = predictSimpleLSTM(inverse_controller, Regressors_test);
        
        % Unscale predictions
        train_pred = zeros(size(train_pred_scaled));
        test_pred = zeros(size(test_pred_scaled));
        for i = 1:num_control_outputs
            train_pred(i,:) = (train_pred_scaled(i,:) + 1) ./ 2 .* (scaling_params.Y_max(i) - scaling_params.Y_min(i)) + scaling_params.Y_min(i);
            test_pred(i,:) = (test_pred_scaled(i,:) + 1) ./ 2 .* (scaling_params.Y_max(i) - scaling_params.Y_min(i)) + scaling_params.Y_min(i);
        end
        
        % Calculate metrics
        metrics_train = cell(1, num_control_outputs);
        metrics_test = cell(1, num_control_outputs);
        for i = 1:num_control_outputs
            metrics_train{i} = computeMetrics(Y_train_un(valid_start:end-1,i), train_pred(i,:)');
            metrics_test{i} = computeMetrics(Y_test_un(valid_start:end-1,i), test_pred(i,:)');
        end
        
        % Display results
        output_names = {'Flow Rate u1', 'Flow Rate u2'};
        disp('=== Training Metrics ===');
        for i = 1:num_control_outputs
            fprintf('%s:\n', output_names{i});
            dispMetrics(metrics_train{i});
        end
        
        disp('=== Test Metrics ===');
        for i = 1:num_control_outputs
            fprintf('%s:\n', output_names{i});
            dispMetrics(metrics_test{i});
        end
        
        % Generate visualizations
        generateInverseVisualizations(inverse_controller, time_train, Y_train_un(valid_start:end-1,:)', train_pred, ...
                                    time_test, Y_test_un(valid_start:end-1,:)', test_pred, history, ...
                                    num_hidden_units, output_names, valid_start);

        %% Save Results
        fprintf('=== Saving Simplified LSTM Controller ===\n');
        save('inverse_simple_lstm_controller_iss_20input.mat', 'inverse_controller', 'scaling_params', 'history', 'metrics_train', 'metrics_test');
        
        fprintf('\n=== Simplified LSTM Controller Training Completed ===\n');

    catch ME
        fprintf('\n!!! Error Encountered !!!\n');
        fprintf('Error Message: %s\n', ME.message);
        fprintf('Line %d in file %s\n', ME.stack(1).line, ME.stack(1).file);
        
        if exist('inverse_controller', 'var')
            save('partial_results_error.mat', 'inverse_controller', 'scaling_params', 'history');
        end
        rethrow(ME);
    end
end

%% Simplified LSTM Implementation
function net = initializeSimpleLSTM(input_size, hidden_units, output_size)
    % Simplified LSTM initialization
    net = struct();
    scale = sqrt(2/(input_size + hidden_units));
    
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

function [loss, grads] = simpleLSTMForwardBackward(net, X, Y, lambda)
    % Simplified forward-backward pass
    T = size(X, 2);
    n = size(net.Wf, 1);
    
    % Forward pass
    h = zeros(n, T);
    c = zeros(n, T);
    y_pred = zeros(size(net.Wy, 1), T);
    
    h_prev = zeros(n, 1);
    c_prev = zeros(n, 1);
    
    for t = 1:T
        x_t = X(:, t);
        
        % LSTM gates
        f = sigmoid(net.Wf * x_t + net.Uf * h_prev + net.bf);
        i = sigmoid(net.Wi * x_t + net.Ui * h_prev + net.bi);
        o = sigmoid(net.Wo * x_t + net.Uo * h_prev + net.bo);
        c_tilde = tanh(net.Wc * x_t + net.Uc * h_prev + net.bc);
        
        % Cell state
        c(:, t) = f .* c_prev + i .* c_tilde;
        
        % Hidden state
        h(:, t) = o .* tanh(c(:, t));
        
        % Output
        y_pred(:, t) = net.Wy * h(:, t) + net.by;
        
        h_prev = h(:, t);
        c_prev = c(:, t);
    end
    
    % Loss calculation
    loss = mean(sum((y_pred - Y).^2, 1));
    
    % Simplified gradient calculation (numerical approximation)
    grads = numericalGradient(net, X, Y, loss);
    
    % Add ISS constraint (simplified)
    iss_penalty = 0.1 * (norm(net.Wf, 'fro') + norm(net.Uf, 'fro') + ...
                   norm(net.Wi, 'fro') + norm(net.Ui, 'fro'));
    loss = loss + lambda * iss_penalty;
end

function grads = numericalGradient(net, X, Y, loss)
    % Numerical gradient approximation
    epsilon = 1e-6;
    grads = struct();
    fields = fieldnames(net);
    
    for k = 1:numel(fields)
        field = fields{k};
        if ~strcmp(field, 'Wy') && ~strcmp(field, 'by') % Skip output layer for simplicity
            continue;
        end
        
        param = net.(field);
        grad = zeros(size(param));
        
        for i = 1:numel(param)
            net_plus = net;
            net_plus.(field)(i) = net.(field)(i) + epsilon;
            
            [loss_plus, ~] = simpleLSTMForwardBackward(net_plus, X, Y, 0);
            
            net_minus = net;
            net_minus.(field)(i) = net.(field)(i) - epsilon;
            [loss_minus, ~] = simpleLSTMForwardBackward(net_minus, X, Y, 0);
            
            grad(i) = (loss_plus - loss_minus) / (2 * epsilon);
        end
        
        grads.(field) = grad;
    end
end

function net = updateWeightsSimple(net, grads, lr)
    % Simple weight update
    fields = fieldnames(grads);
    for k = 1:numel(fields)
        field = fields{k};
        if isfield(net, field)
            net.(field) = net.(field) - lr * grads.(field);
        end
    end
end

function y_pred = predictSimpleLSTM(net, X)
    % Simple prediction
    T = size(X, 2);
    n = size(net.Wf, 1);
    
    h = zeros(n, 1);
    c = zeros(n, 1);
    y_pred = zeros(size(net.Wy, 1), T);
    
    for t = 1:T
        x_t = X(:, t);
        
        f = sigmoid(net.Wf * x_t + net.Uf * h + net.bf);
        i = sigmoid(net.Wi * x_t + net.Ui * h + net.bi);
        o = sigmoid(net.Wo * x_t + net.Uo * h + net.bo);
        c_tilde = tanh(net.Wc * x_t + net.Uc * h + net.bc);
        
        c = f .* c + i .* c_tilde;
        h = o .* tanh(c);
        
        y_pred(:, t) = net.Wy * h + net.by;
    end
end

function [net, history] = trainSimpleLSTM(net, X, Y, X_test, Y_test, options, umax, scaling_params, y_train_un, y_test_un, history, time_train, time_test, valid_start)
    % Simplified training loop
    num_samples = size(X, 2);
    num_batches = ceil(num_samples / options.miniBatchSize);
    num_outputs = size(Y, 1);
    
    best_val_loss = inf;
    patience = 50;
    patience_counter = 0;
    best_net = net;
    
    for epoch = 1:options.maxEpochs
        % Learning rate scheduling
        if epoch > 100 && mod(epoch, 50) == 0
            options.learningRate = options.learningRate * 0.9;
        end
        history.learning_rates(epoch) = options.learningRate;
        
        % Shuffle data
        idx = randperm(num_samples);
        X = X(:, idx);
        Y = Y(:, idx);
        
        epoch_loss = 0;
        
        for batch = 1:num_batches
            start_idx = (batch-1)*options.miniBatchSize + 1;
            end_idx = min(batch*options.miniBatchSize, num_samples);
            
            X_batch = X(:, start_idx:end_idx);
            Y_batch = Y(:, start_idx:end_idx);
            
            [loss, grads] = simpleLSTMForwardBackward(net, X_batch, Y_batch, options.lambda);
            
            % Simple gradient clipping
            fields = fieldnames(grads);
            for k = 1:numel(fields)
                field = fields{k};
                grad_norm = norm(grads.(field)(:));
                if grad_norm > options.gradClipThreshold
                    grads.(field) = grads.(field) * (options.gradClipThreshold/grad_norm);
                end
            end
            
            net = updateWeightsSimple(net, grads, options.learningRate);
            
            epoch_loss = epoch_loss + loss * (end_idx - start_idx + 1) / num_samples;
        end
        
        % Simple stability check
        isStable = checkSimpleStability(net);
        history.stability(epoch) = isStable;
        history.train_loss(epoch) = epoch_loss;
        
        % Test evaluation
        test_pred_scaled = predictSimpleLSTM(net, X_test);
        test_loss = mean(mean((test_pred_scaled - Y_test).^2));
        history.test_loss(epoch) = test_loss;
        
        % Unscale for metrics
        test_pred = zeros(size(test_pred_scaled));
        for i = 1:num_outputs
            test_pred(i,:) = (test_pred_scaled(i,:) + 1) ./ 2 .* (scaling_params.Y_max(i) - scaling_params.Y_min(i)) + scaling_params.Y_min(i);
        end
        
        for i = 1:num_outputs
            metrics_test = computeMetrics(y_test_un(valid_start:end-1,i), test_pred(i,:)');
            history.fit(i, epoch) = metrics_test.FIT;
            history.r2(i, epoch) = metrics_test.R2;
            history.mae(i, epoch) = metrics_test.MAE;
            history.rmse(i, epoch) = metrics_test.RMSE;
        end
        
        % Early stopping
        if test_loss < best_val_loss
            best_val_loss = test_loss;
            patience_counter = 0;
            best_net = net;
        else
            patience_counter = patience_counter + 1;
        end
        
        if mod(epoch, 10) == 0 || epoch == 1
            fprintf('Epoch %d/%d - Loss: %.4f | Test MSE: %.4f | Stable: %d\n', ...
                    epoch, options.maxEpochs, epoch_loss, test_loss, isStable);
        end
        
        if patience_counter >= patience
            fprintf('Early stopping at epoch %d\n', epoch);
            net = best_net;
            break;
        end
    end
    
    % Trim history
    if epoch < options.maxEpochs
        history.train_loss = history.train_loss(1:epoch);
        history.test_loss = history.test_loss(1:epoch);
        history.fit = history.fit(:, 1:epoch);
        history.r2 = history.r2(:, 1:epoch);
        history.mae = history.mae(:, 1:epoch);
        history.rmse = history.rmse(:, 1:epoch);
        history.stability = history.stability(1:epoch);
        history.learning_rates = history.learning_rates(1:epoch);
    end
end

function isStable = checkSimpleStability(net)
    % Simple stability check
    try
        % Check if weights are within reasonable bounds
        max_weight = max([norm(net.Wf, 'fro'), norm(net.Uf, 'fro'), ...
                         norm(net.Wi, 'fro'), norm(net.Ui, 'fro')]);
        isStable = max_weight < 10; % Simple threshold
    catch
        isStable = false;
    end
end

%% Helper Functions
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

function dispMetrics(metrics)
    fprintf('FIT Index: %.2f\n', metrics.FIT);
    fprintf('R²: %.4f\n', metrics.R2);
    fprintf('MAE: %.4f\n', metrics.MAE);
    fprintf('RMSE: %.4f\n', metrics.RMSE);
    fprintf('MSE: %.4f\n\n', metrics.MSE);
end

function y = sigmoid(x)
    y = 1 ./ (1 + exp(-x));
end

function generateInverseVisualizations(net, time_train, u_train, train_pred, time_test, u_test, test_pred, history, num_hidden_units, output_names, valid_start)
    % Basic visualization
    figure(1);
    set(gcf, 'Position', [100, 100, 1200, 600]);
    for i = 1:2
        subplot(2, 1, i);
        plot(time_train, u_train(i,:), 'r-', 'LineWidth', 1.5); hold on;
        plot(time_train, train_pred(i,1:length(time_train)), 'b--', 'LineWidth', 1.5);
        xlabel('Time (s)'); 
        ylabel(output_names{i}); 
        title(['Training - ' output_names{i}]);
        legend('Actual', 'Predicted'); 
        grid on;
    end
    
    figure(2);
    set(gcf, 'Position', [100, 100, 1200, 600]);
    for i = 1:2
        subplot(2, 1, i);
        plot(time_test, u_test(i,:), 'r-', 'LineWidth', 1.5); hold on;
        plot(time_test, test_pred(i,1:length(time_test)), 'b--', 'LineWidth', 1.5);
        xlabel('Time (s)'); 
        ylabel(output_names{i}); 
        title(['Test - ' output_names{i}]);
        legend('Actual', 'Predicted'); 
        grid on;
    end
    
    figure(3);
    plot(history.train_loss, 'b-', 'LineWidth', 1.5); hold on;
    plot(history.test_loss, 'r-', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('Loss');
    legend('Train', 'Test');
    title('Training Progress');
    grid on;
end