function [inverse_controller, scaling_params, history] = inverse_lstm_iss_3tank()
    %% ISS-Stable MIMO LSTM Inverse Controller for 3-Tank System
    % Learns mapping: [h1, h2, h3] -> [u1, u2, u3]
    
    fprintf('=== Starting ISS-Stable Inverse LSTM Controller for 3-Tank System ===\n');
    
    try
        %% Load Data
        fprintf('Loading training and test data...\n');
        load('train_data_3_tank.mat');
        load('test_data_3_tank.mat');
        
        % Extract training data
        X_train_un = [train.tank3.signals(1).values, ... % h1
                      train.tank3.signals(2).values, ... % h2
                      train.tank3.signals(3).values];    % h3
                      
        Y_train_un = [train.tank3.signals(4).values, ... % u1
                      train.tank3.signals(5).values, ... % u2
                      train.tank3.signals(6).values];    % u3

        % Extract testing data
        X_test_un = [test.tank3.signals(1).values, ... % h1
                     test.tank3.signals(2).values, ... % h2
                     test.tank3.signals(3).values];    % h3
                      
        Y_test_un = [test.tank3.signals(4).values, ... % u1
                     test.tank3.signals(5).values, ... % u2
                     test.tank3.signals(6).values];    % u3

        % Operating points from your data
        yo = [14.29, 13.51, 16.06];  % Tank level operating points
        uo = [100, 0.4, 0.2];        % Flow rate operating points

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
        
        num_inputs = size(X_train_un, 2);  % 3 tank levels
        num_outputs = size(Y_train_un, 2); % 3 flow rates

        % Scale data using min-max normalization to [-1, 1]
        X = 2 * (X_train_un - scaling_params.X_min) ./ (scaling_params.X_max - scaling_params.X_min) - 1;
        Y = 2 * (Y_train_un - scaling_params.Y_min) ./ (scaling_params.Y_max - scaling_params.Y_min) - 1;

        % Initial conditions (scaled)
        Xo_scaled = 2 * (yo - scaling_params.X_min) ./ (scaling_params.X_max - scaling_params.X_min) - 1;
        Yo_scaled = 2 * (uo - scaling_params.Y_min) ./ (scaling_params.Y_max - scaling_params.Y_min) - 1;

        %% Create 18-input features (same structure as before)
        fprintf('=== Creating 18-Input Features ===\n');
        
        Ndata = size(X, 1);
        
        % Initialize regressor matrices (18 inputs)
        Regressors = zeros(18, Ndata);
        Targets = zeros(num_outputs, Ndata);

        % Create input structure
        for t = 1:Ndata
            % Future tank levels (hplus1)
            if t+1 <= Ndata
                Regressors(1:3, t) = X(t+1, :)';  % h1plus1, h2plus1, h3plus1
            else
                Regressors(1:3, t) = Xo_scaled';
            end
            
            % Current tank levels (hk)
            Regressors(4:6, t) = X(t, :)';  % h1k, h2k, h3k
            
            % Previous tank levels at t-1
            if t-1 > 0
                Regressors(7:9, t) = X(t-1, :)';  % h1_1, h2_1, h3_1
            else
                Regressors(7:9, t) = Xo_scaled';
            end
            
            % Previous tank levels at t-2
            if t-2 > 0
                Regressors(10:12, t) = X(t-2, :)';  % h1_2, h2_2, h3_2
            else
                Regressors(10:12, t) = Xo_scaled';
            end
            
            % Previous flow rates at t-1
            if t-1 > 0
                Regressors(13:15, t) = Y(t-1, :)';  % u1_1, u2_1, u3_1
            else
                Regressors(13:15, t) = Yo_scaled';
            end
            
            % Previous flow rates at t-2
            if t-2 > 0
                Regressors(16:18, t) = Y(t-2, :)';  % u1_2, u2_2, u3_2
            else
                Regressors(16:18, t) = Yo_scaled';
            end
            
            % Current flow rates as targets
            Targets(:, t) = Y(t, :)';
        end

        % Remove initial time steps without enough history
        valid_start = 3;  % Need at least 2 time steps for t-2
        Regressors = Regressors(:, valid_start:end-1);  % Remove last for future prediction
        Targets = Targets(:, valid_start:end-1);

        %% Prepare test data with same 18-input structure
        test_data_size = size(X_test_un, 1);
        X_test = 2 * (X_test_un - scaling_params.X_min) ./ (scaling_params.X_max - scaling_params.X_min) - 1;
        Y_test = 2 * (Y_test_un - scaling_params.Y_min) ./ (scaling_params.Y_max - scaling_params.Y_min) - 1;

        % Create test regressors
        Regressors_test = zeros(18, test_data_size);
        Targets_test = zeros(num_outputs, test_data_size);

        for t = 1:test_data_size
            % Future tank levels
            if t+1 <= test_data_size
                Regressors_test(1:3, t) = X_test(t+1, :)';
            else
                Regressors_test(1:3, t) = Xo_scaled';
            end
            
            % Current tank levels
            Regressors_test(4:6, t) = X_test(t, :)';
            
            % Previous tank levels at t-1
            if t-1 > 0
                Regressors_test(7:9, t) = X_test(t-1, :)';
            else
                Regressors_test(7:9, t) = Xo_scaled';
            end
            
            % Previous tank levels at t-2
            if t-2 > 0
                Regressors_test(10:12, t) = X_test(t-2, :)';
            else
                Regressors_test(10:12, t) = Xo_scaled';
            end
            
            % Previous flow rates at t-1
            if t-1 > 0
                Regressors_test(13:15, t) = Y_test(t-1, :)';
            else
                Regressors_test(13:15, t) = Yo_scaled';
            end
            
            % Previous flow rates at t-2
            if t-2 > 0
                Regressors_test(16:18, t) = Y_test(t-2, :)';
            else
                Regressors_test(16:18, t) = Yo_scaled';
            end
            
            Targets_test(:, t) = Y_test(t, :)';
        end

        % Remove initial time steps
        Regressors_test = Regressors_test(:, valid_start:end-1);
        Targets_test = Targets_test(:, valid_start:end-1);

        time_train = (1:size(Regressors, 2))';
        time_test = (1:size(Regressors_test, 2))';

        %% Train ISS-Stable LSTM with 18 inputs
        fprintf('=== Training ISS-Stable LSTM with 18 Inputs ===\n');
        
        trainOpts = struct();
        trainOpts.maxEpochs = 500;
        trainOpts.miniBatchSize = 32;
        trainOpts.learningRate = 0.001;
        trainOpts.lambda = 0.03;
        trainOpts.gradClipThreshold = 1.0;
        num_hidden_units = 18;  % Matches input dimension
        
        umax = 2;
        
        % Initialize LSTM with 18 inputs
        num_regressors = 18;
        num_control_outputs = 3;
        inverse_controller = initializeMIMOLSTM(num_regressors, num_hidden_units, num_control_outputs);
        
        % Initialize metrics storage
        history.train_loss = zeros(1, trainOpts.maxEpochs);
        history.test_loss = zeros(1, trainOpts.maxEpochs);
        history.fit = zeros(num_control_outputs, trainOpts.maxEpochs);
        history.r2 = zeros(num_control_outputs, trainOpts.maxEpochs);
        history.mae = zeros(num_control_outputs, trainOpts.maxEpochs);
        history.rmse = zeros(num_control_outputs, trainOpts.maxEpochs);
        history.stability = false(1, trainOpts.maxEpochs);
        history.learning_rates = zeros(1, trainOpts.maxEpochs);

        % Train with ISS constraints
        [inverse_controller, history] = trainMIMOLSTM(inverse_controller, Regressors, Targets, ...
                                                     Regressors_test, Targets_test, trainOpts, ...
                                                     umax, scaling_params, Y_train_un, Y_test_un, ...
                                                     history, time_train, time_test, valid_start);

        %% Final Evaluation
        fprintf('=== Final Evaluation ===\n');
        
        % Make predictions
        train_pred_scaled = predictStableLSTM(inverse_controller, Regressors);
        test_pred_scaled = predictStableLSTM(inverse_controller, Regressors_test);
        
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
        output_names = {'Flow Rate u1', 'Flow Rate u2', 'Flow Rate u3'};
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
        fprintf('=== Saving 18-Input ISS LSTM Controller ===\n');
        save('inverse_lstm_controller_iss_3tank_2.mat', 'inverse_controller', 'scaling_params', 'history', 'metrics_train', 'metrics_test');
        
        %% Export for Simulink
        fprintf('\n=== Exporting Inverse LSTM Controller for Simulink ===\n');
        dlInverseNet = createDlMIMOLSTMNetwork(inverse_controller);
        inverseModelInfo = exportNetworkToSimulink(dlInverseNet);
        save('Inverse_Controller_ISS_LSTM_3tank.mat', 'dlInverseNet', 'inverseModelInfo', 'scaling_params');
        
        fprintf('\n=== ISS-Stable LSTM Controller for 3-Tank System Training Completed ===\n');

    catch ME
        fprintf('\n!!! Error Encountered !!!\n');
        fprintf('Error Message: %s\n', ME.message);
        fprintf('Line %d in file %s\n', ME.stack(1).line, ME.stack(1).file);
        
        if exist('inverse_controller', 'var')
            save('partial_3tank_lstm_results_error.mat', 'inverse_controller', 'scaling_params', 'history');
        end
        rethrow(ME);
    end
end

%% LSTM-Specific Helper Functions
function net = initializeMIMOLSTM(input_size, hidden_units, output_size)
    % Initialize MIMO LSTM network with Xavier/Glorot initialization
    net = struct();
    scale = sqrt(2/(input_size + hidden_units));
    
    % LSTM weights (input, forget, cell, output gates)
    net.Wi = randn(hidden_units, input_size) * scale;  % Input gate weights
    net.Wf = randn(hidden_units, input_size) * scale;  % Forget gate weights
    net.Wc = randn(hidden_units, input_size) * scale;  % Cell gate weights
    net.Wo = randn(hidden_units, input_size) * scale;  % Output gate weights
    
    net.Ui = randn(hidden_units, hidden_units) * scale; % Input gate recurrent weights
    net.Uf = randn(hidden_units, hidden_units) * scale; % Forget gate recurrent weights
    net.Uc = randn(hidden_units, hidden_units) * scale; % Cell gate recurrent weights
    net.Uo = randn(hidden_units, hidden_units) * scale; % Output gate recurrent weights
    
    % LSTM biases
    net.bi = zeros(hidden_units, 1);  % Input gate bias
    net.bf = zeros(hidden_units, 1);  % Forget gate bias
    net.bc = zeros(hidden_units, 1);  % Cell gate bias
    net.bo = zeros(hidden_units, 1);  % Output gate bias
    
    % Output weights
    net.Wy = randn(output_size, hidden_units) * scale;
    net.by = zeros(output_size, 1);
end

function [loss, grads, states] = lstmForwardBackward(net, X, Y, input_scale, lambda)
    % Forward pass for LSTM
    T = size(X, 2);
    n = size(net.Wi, 1);
    
    % Initialize states
    h = zeros(n, T);
    c = zeros(n, T);
    i_gate = zeros(n, T);
    f_gate = zeros(n, T);
    o_gate = zeros(n, T);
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
        i_gate(:, t) = sigmoid(net.Wi * X(:, t) + net.Ui * h_prev + net.bi);  % Input gate
        f_gate(:, t) = sigmoid(net.Wf * X(:, t) + net.Uf * h_prev + net.bf);  % Forget gate
        o_gate(:, t) = sigmoid(net.Wo * X(:, t) + net.Uo * h_prev + net.bo);  % Output gate
        
        % Cell candidate
        c_tilde(:, t) = tanh(net.Wc * X(:, t) + net.Uc * h_prev + net.bc);
        
        % Cell state update
        c(:, t) = f_gate(:, t) .* c_prev + i_gate(:, t) .* c_tilde(:, t);
        
        % Hidden state update
        h(:, t) = o_gate(:, t) .* tanh(c(:, t));
    end
    
    % Output
    y_pred = net.Wy * h + net.by;
    
    % Check for NaNs
    if any(isnan(y_pred(:)))
        error('NaN detected in predictions');
    end
    
    % MSE loss
    mse_loss = mean(sum((y_pred - Y).^2, 1));
    
    % δISS constraint loss
    [iss_loss, iss_grad] = issConstraintLSTM(net, input_scale);
    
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
    
    % Initialize weight gradients
    grads.Wi = zeros(size(net.Wi));
    grads.Wf = zeros(size(net.Wf));
    grads.Wc = zeros(size(net.Wc));
    grads.Wo = zeros(size(net.Wo));
    
    grads.Ui = zeros(size(net.Ui));
    grads.Uf = zeros(size(net.Uf));
    grads.Uc = zeros(size(net.Uc));
    grads.Uo = zeros(size(net.Uo));
    
    grads.bi = zeros(size(net.bi));
    grads.bf = zeros(size(net.bf));
    grads.bc = zeros(size(net.bc));
    grads.bo = zeros(size(net.bo));
    
    % Backward pass through time
    for t = T:-1:1
        % Hidden state gradient
        dh = net.Wy' * dy(:, t) + dh_next;
        
        if t > 1
            h_prev = h(:, t-1);
            c_prev = c(:, t-1);
        else
            h_prev = zeros(n, 1);
            c_prev = zeros(n, 1);
        end
        
        % Output gate gradients
        do = dh .* tanh(c(:, t));
        d_o = do .* o_gate(:, t) .* (1 - o_gate(:, t));
        
        % Cell state gradients
        dc = dh .* o_gate(:, t) .* (1 - tanh(c(:, t)).^2) + dc_next;
        
        % Forget gate gradients
        df = dc .* c_prev;
        d_f = df .* f_gate(:, t) .* (1 - f_gate(:, t));
        
        % Input gate gradients
        di = dc .* c_tilde(:, t);
        d_i = di .* i_gate(:, t) .* (1 - i_gate(:, t));
        
        % Cell candidate gradients
        dc_tilde = dc .* i_gate(:, t);
        d_c_tilde = dc_tilde .* (1 - c_tilde(:, t).^2);
        
        % Input weights
        grads.Wi = grads.Wi + d_i * X(:, t)';
        grads.Wf = grads.Wf + d_f * X(:, t)';
        grads.Wc = grads.Wc + d_c_tilde * X(:, t)';
        grads.Wo = grads.Wo + d_o * X(:, t)';
        
        % Recurrent weights
        if t > 1
            grads.Ui = grads.Ui + d_i * h_prev';
            grads.Uf = grads.Uf + d_f * h_prev';
            grads.Uc = grads.Uc + d_c_tilde * h_prev';
            grads.Uo = grads.Uo + d_o * h_prev';
        end
        
        % Biases
        grads.bi = grads.bi + d_i;
        grads.bf = grads.bf + d_f;
        grads.bc = grads.bc + d_c_tilde;
        grads.bo = grads.bo + d_o;
        
        % Previous gradients
        if t > 1
            dh_prev = net.Ui' * d_i + net.Uf' * d_f + net.Uc' * d_c_tilde + net.Uo' * d_o;
            dc_prev = dc .* f_gate(:, t);
            dh_next = dh_prev;
            dc_next = dc_prev;
        end
    end
    
    % Add δISS constraint gradients
    if lambda > 0 && isstruct(iss_grad)
        fields = fieldnames(iss_grad);
        for k = 1:numel(fields)
            field = fields{k};
            if isfield(grads, field) && ~isempty(iss_grad.(field))
                grads.(field) = grads.(field) + lambda * iss_grad.(field);
            end
        end
    end
    
    states.h = h;
    states.c = c;
    states.i = i_gate;
    states.f = f_gate;
    states.o = o_gate;
end

function net = updateWeightsWithStabilityLSTM(net, grads, lr, input_scale)
    % Update weights with gradient descent for LSTM
    fields = fieldnames(grads);
    for k = 1:numel(fields)
        field = fields{k};
        if isfield(net, field) && ~isempty(grads.(field))
            net.(field) = net.(field) - lr * grads.(field);
        end
    end
    
    % Project weights to satisfy δISS constraints if needed
    if ~checkStabilityLSTM(net, input_scale)
        % Simple projection: scale weights to satisfy constraints
        scale_factor = 0.95; % Conservative scaling
        net.Wi = net.Wi * scale_factor;
        net.Wf = net.Wf * scale_factor;
        net.Wc = net.Wc * scale_factor;
        net.Wo = net.Wo * scale_factor;
        
        net.Ui = net.Ui * scale_factor;
        net.Uf = net.Uf * scale_factor;
        net.Uc = net.Uc * scale_factor;
        net.Uo = net.Uo * scale_factor;
    end
end

function isStable = checkStabilityLSTM(net, input_scale)
    % Check δISS condition for LSTM with numerical safety
    try
        epsilon = 1e-10;
        
        % Calculate gate activations with bounds
        sigma_i = min(sigmoid(norm([net.Wi * input_scale, net.Ui], 'fro') + norm(net.bi, 2)), 1-epsilon);
        sigma_f = min(sigmoid(norm([net.Wf * input_scale, net.Uf], 'fro') + norm(net.bf, 2)), 1-epsilon);
        sigma_o = min(sigmoid(norm([net.Wo * input_scale, net.Uo], 'fro') + norm(net.bo, 2)), 1-epsilon);
        sigma_c = min(tanh(norm([net.Wc * input_scale, net.Uc], 'fro') + norm(net.bc, 2)), 1-epsilon);
        
        % Calculate stability scores with protection
        alpha = sigma_i * norm(net.Uc, 'fro') * sigma_c;
        beta = norm(net.Uf, 'fro') * sigma_f;
        gamma = norm(net.Uo, 'fro') * sigma_o;
        
        score1 = -1 + sigma_f + alpha + beta + gamma;
        score2 = sigma_f * (alpha + beta + gamma);
        
        isStable = (score1 < score2) && (score2 < 1);
    catch
        isStable = false;
    end
end

function [loss, grad] = issConstraintLSTM(net, input_scale)
    % ISS constraint calculation for LSTM
    loss = 0;
    grad = struct();
    
    try
        epsilon = 1e-10;
        
        % Calculate gate activations with bounds
        sigma_i = min(sigmoid(norm([net.Wi * input_scale, net.Ui], 'fro') + norm(net.bi, 2)), 1-epsilon);
        sigma_f = min(sigmoid(norm([net.Wf * input_scale, net.Uf], 'fro') + norm(net.bf, 2)), 1-epsilon);
        sigma_o = min(sigmoid(norm([net.Wo * input_scale, net.Uo], 'fro') + norm(net.bo, 2)), 1-epsilon);
        sigma_c = min(tanh(norm([net.Wc * input_scale, net.Uc], 'fro') + norm(net.bc, 2)), 1-epsilon);
        
        % Calculate stability scores with protection
        alpha = sigma_i * norm(net.Uc, 'fro') * sigma_c;
        beta = norm(net.Uf, 'fro') * sigma_f;
        gamma = norm(net.Uo, 'fro') * sigma_o;
        
        score1 = -1 + sigma_f + alpha + beta + gamma;
        score2 = sigma_f * (alpha + beta + gamma);
        
        % Apply constraints with soft penalties
        loss = max(score1 - score2, 0)^2 + max(score2 - 1, 0)^2;
        
    catch
        loss = 1e6; % Large penalty if calculation fails
    end
end

function y_pred = predictStableLSTM(net, X)
    % Make predictions with the stable LSTM
    T = size(X, 2);
    n = size(net.Wi, 1);
    
    h = zeros(n, 1);
    c = zeros(n, 1);
    y_pred = zeros(size(net.Wy,1), T);
    
    for t = 1:T
        % LSTM gates
        i_gate = sigmoid(net.Wi * X(:, t) + net.Ui * h + net.bi);
        f_gate = sigmoid(net.Wf * X(:, t) + net.Uf * h + net.bf);
        o_gate = sigmoid(net.Wo * X(:, t) + net.Uo * h + net.bo);
        
        % Cell candidate
        c_tilde = tanh(net.Wc * X(:, t) + net.Uc * h + net.bc);
        
        % Cell state update
        c = f_gate .* c + i_gate .* c_tilde;
        
        % Hidden state update
        h = o_gate .* tanh(c);
        
        % Output
        y_pred(:,t) = net.Wy * h + net.by;
    end
end

function [net, history] = trainMIMOLSTM(net, X, Y, X_test, Y_test, options, umax, scaling_params, y_train_un, y_test_un, history, time_train, time_test, valid_start)
    % Training loop for MIMO LSTM with ISS constraints
    
    num_samples = size(X, 2);
    num_batches = ceil(num_samples / options.miniBatchSize);
    num_outputs = size(Y, 1);
    
    best_val_loss = inf;
    patience = 2;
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
            % Get batch
            start_idx = (batch-1)*options.miniBatchSize + 1;
            end_idx = min(batch*options.miniBatchSize, num_samples);
            
            X_batch = X(:, start_idx:end_idx);
            Y_batch = Y(:, start_idx:end_idx);
            
            % Forward and backward pass
            [loss, grads, states] = lstmForwardBackward(net, X_batch, Y_batch, umax, options.lambda);
            
            % Gradient clipping
            fields = fieldnames(grads);
            for k = 1:numel(fields)
                field = fields{k};
                grad_norm = norm(grads.(field)(:));
                if grad_norm > options.gradClipThreshold
                    grads.(field) = grads.(field) * (options.gradClipThreshold/grad_norm);
                end
            end
            
            % Update weights with stability projection
            net = updateWeightsWithStabilityLSTM(net, grads, options.learningRate, umax);
            
            epoch_loss = epoch_loss + loss * (end_idx - start_idx + 1) / num_samples;
        end
        
        % Check and record stability
        isStable = checkStabilityLSTM(net, umax);
        history.stability(epoch) = isStable;
        
        % Store training loss
        history.train_loss(epoch) = epoch_loss;
        
        % Calculate test metrics
        test_pred_scaled = predictStableLSTM(net, X_test);
        test_loss = mean(mean((test_pred_scaled - Y_test).^2));
        history.test_loss(epoch) = test_loss;
        
        % Unscale predictions for metrics calculation
        test_pred = zeros(size(test_pred_scaled));
        for i = 1:num_outputs
            test_pred(i,:) = (test_pred_scaled(i,:) + 1) ./ 2 .* (scaling_params.Y_max(i) - scaling_params.Y_min(i)) + scaling_params.Y_min(i);
        end
        
        % Compute metrics for each output
        for i = 1:num_outputs
            metrics_test = computeMetrics(y_test_un(valid_start:end-1,i), test_pred(i,:)');
            history.fit(i, epoch) = metrics_test.FIT;
            history.r2(i, epoch) = metrics_test.R2;
            history.mae(i, epoch) = metrics_test.MAE;
            history.rmse(i, epoch) = metrics_test.RMSE;
        end
        
        % Early stopping based on validation loss
        if test_loss < best_val_loss
            best_val_loss = test_loss;
            patience_counter = 0;
            best_net = net;
        else
            patience_counter = patience_counter + 1;
        end
        
        % Display progress
        if mod(epoch, 1) == 0 || epoch == 1
            fprintf('Epoch %d/%d - Loss: %.4f | Test MSE: %.4f | ', ...
                    epoch, options.maxEpochs, epoch_loss, test_loss);
            fprintf('FIT: [');
            fprintf('%.2f ', history.fit(:, epoch));
            fprintf('] | R²: [');
            fprintf('%.4f ', history.r2(:, epoch));
            fprintf('] | Stable: %d | LR: %.6f\n', isStable, options.learningRate);
        end
        
        % Early stopping if patience exceeded
        if patience_counter >= patience
            fprintf('Early stopping at epoch %d\n', epoch);
            net = best_net;
            break;
        end
    end
    
    % Trim history arrays if early stopping occurred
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

function dlNet = createDlMIMOLSTMNetwork(net)
    % Convert to dlnetwork for Simulink
    numHidden = size(net.Wi, 1);
    numInputs = size(net.Wi, 2);
    numOutput = size(net.Wy, 1);
    
    % Create layers
    layers = [
        sequenceInputLayer(numInputs, 'Name', 'input')
        lstmLayer(numHidden, 'Name', 'lstm')
        fullyConnectedLayer(numOutput, 'Name', 'output')
    ];
    
    lgraph = layerGraph(layers);
    dlNet = dlnetwork(lgraph);
    
    % Manually set weights in MATLAB's expected format
    inputWeights = [net.Wi; net.Wf; net.Wc; net.Wo];  % Concatenate gate weights
    recurrentWeights = [net.Ui; net.Uf; net.Uc; net.Uo];  % 4*numHidden x numHidden
    bias = [net.bi; net.bf; net.bc; net.bo];  % 4*numHidden x 1
    
    % Assign to learnables
    dlNet.Learnables.Value{1} = dlarray(inputWeights);  % InputWeights
    dlNet.Learnables.Value{2} = dlarray(recurrentWeights);  % RecurrentWeights
    dlNet.Learnables.Value{3} = dlarray(bias);  % Bias
    dlNet.Learnables.Value{4} = dlarray(net.Wy);  % Output weights
    dlNet.Learnables.Value{5} = dlarray(net.by);  % Output bias
end

%% Visualization function (same as before)
function generateInverseVisualizations(net, time_train, u_train, train_pred, time_test, u_test, test_pred, history, num_hidden_units, output_names, valid_start)
    % Create visualizations for inverse controller
    
    % Training results
    figure(1);
    set(gcf, 'Position', [100, 100, 1200, 900]);
    for i = 1:3
        subplot(3, 1, i);
        plot(time_train, u_train(i,:), 'r-', 'LineWidth', 1.5); hold on;
        plot(time_train, train_pred(i,1:length(time_train)), 'b--', 'LineWidth', 1.5);
        xlabel('Time (s)'); 
        ylabel(output_names{i}); 
        title(['Training Data - ' output_names{i}]);
        legend('Actual', 'Predicted', 'Location', 'best'); 
        grid off;
    end
    sgtitle('LSTM Inverse Controller: Training Data - Actual vs Predicted Flow Rates');

    % Testing results
    figure(2);
    set(gcf, 'Position', [100, 100, 1200, 900]);
    for i = 1:3
        subplot(3, 1, i);
        plot(time_test, u_test(i,:), 'r-', 'LineWidth', 1.5); hold on;
        plot(time_test, test_pred(i,1:length(time_test)), 'b--', 'LineWidth', 1.5);
        xlabel('Time (s)'); 
        ylabel(output_names{i}); 
        title(['Test Data - ' output_names{i}]);
        legend('Actual', 'Predicted', 'Location', 'best'); 
        grid off;
    end
    sgtitle('LSTM Inverse Controller: Test Data - Actual vs Predicted Flow Rates');

    % Training progress
    figure(3);
    set(gcf, 'Position', [100, 100, 1200, 1000]);
    epoch = length(history.train_loss);
    
    subplot(4,1,1);
    plot(1:epoch, history.train_loss(1:epoch), 'b-', 'LineWidth', 1.5); hold on;
    plot(1:epoch, history.test_loss(1:epoch), 'r-', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('Loss (MSE)'); title('LSTM Inverse Controller Training Progress');
    legend('Train Loss', 'Test Loss', 'Location', 'best'); grid off;

    subplot(4,1,2);
    colors = ['r', 'g', 'b'];
    for i = 1:3
        plot(1:epoch, history.fit(i,1:epoch), [colors(i) '-'], 'LineWidth', 1.5); hold on;
    end
    xlabel('Epoch'); ylabel('FIT Index'); title('FIT Index Over Time'); 
    legend(output_names, 'Location', 'best');
    grid off;

    subplot(4,1,3);
    for i = 1:3
        plot(1:epoch, history.r2(i,1:epoch), [colors(i) '-'], 'LineWidth', 1.5); hold on;
    end
    xlabel('Epoch'); ylabel('R²'); title('R² Over Time');
    legend(output_names, 'Location', 'best');
    grid off;
    
    subplot(4,1,4);
    plot(1:epoch, history.stability(1:epoch), 'k-', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('Stability'); title('Stability Over Time');
    ylim([-0.1 1.1]); grid off;
    
    sgtitle('LSTM Inverse Controller Training Metrics');
end

%% General Helper Functions (same as before)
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

function y_norm = linear_interpolation(y, y_min, y_max, low, high)
    % Linear interpolation function
    y_norm = low + (y - y_min) * (high - low) / (y_max - y_min);
end