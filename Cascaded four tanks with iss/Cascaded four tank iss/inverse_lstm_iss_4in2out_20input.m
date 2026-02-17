function [inverse_controller, scaling_params, history] = inverse_lstm_iss_4in2out_20input()
    %% ISS-Stable MIMO LSTM Inverse Controller with 20-input architecture
    % Uses thae same 20-input structure as the LSTM controller
    % Learns mapping: [h1, h2, h3, h4] -> [u1, u2]
    
    fprintf('=== Starting ISS-Stable Inverse LSTM Controller (20-input) ===\n');
    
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

        %% Create 20-input features (same as LSTM controller)
        fprintf('=== Creating 20-Input Features ===\n');
        
        Ndata = size(X, 1);
        
        % Initialize regressor matrices (20 inputs)
        Regressors = zeros(20, Ndata);
        Targets = zeros(num_outputs, Ndata);

        % Create the exact same 20-input structure as LSTM controller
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
        valid_start = 3;  % Need at least 2 time steps for t-2
        Regressors = Regressors(:, valid_start:end-1);  % Remove last for future prediction
        Targets = Targets(:, valid_start:end-1);

        %% Prepare test data with same 20-input structure
        test_data_size = size(X_test_un, 1);
        X_test = 2 * (X_test_un - scaling_params.X_min) ./ (scaling_params.X_max - scaling_params.X_min) - 1;
        Y_test = 2 * (Y_test_un - scaling_params.Y_min) ./ (scaling_params.Y_max - scaling_params.Y_min) - 1;

        % Create test regressors
        Regressors_test = zeros(20, test_data_size);
        Targets_test = zeros(num_outputs, test_data_size);

        for t = 1:test_data_size
            % Future tank levels
            if t+1 <= test_data_size
                Regressors_test(1:4, t) = X_test(t+1, :)';
            else
                Regressors_test(1:4, t) = Xo_scaled';
            end
            
            % Current tank levels
            Regressors_test(5:8, t) = X_test(t, :)';
            
            % Previous tank levels at t-1
            if t-1 > 0
                Regressors_test(9:12, t) = X_test(t-1, :)';
            else
                Regressors_test(9:12, t) = Xo_scaled';
            end
            
            % Previous flow rates at t-1
            if t-1 > 0
                Regressors_test(13:14, t) = Y_test(t-1, :)';
            else
                Regressors_test(13:14, t) = Yo_scaled';
            end
            
            % Previous tank levels at t-2
            if t-2 > 0
                Regressors_test(15:18, t) = X_test(t-2, :)';
            else
                Regressors_test(15:18, t) = Xo_scaled';
            end
            
            % Previous flow rates at t-2
            if t-2 > 0
                Regressors_test(19:20, t) = Y_test(t-2, :)';
            else
                Regressors_test(19:20, t) = Yo_scaled';
            end
            
            Targets_test(:, t) = Y_test(t, :)';
        end

        % Remove initial time steps
        Regressors_test = Regressors_test(:, valid_start:end-1);
        Targets_test = Targets_test(:, valid_start:end-1);

        time_train = train.train4.time(valid_start:size(X_train_un,1)-1);
        time_test = test.test4.time(valid_start:size(X_test_un,1)-1);

        %% Train ISS-Stable LSTM with 20 inputs
        fprintf('=== Training ISS-Stable LSTM with 20 Inputs ===\n');
        
        trainOpts = struct();
        trainOpts.maxEpochs = 500;
        trainOpts.miniBatchSize = 32;
        trainOpts.learningRate = 0.001;
        trainOpts.lambda = 0.03;
        trainOpts.gradClipThreshold = 1.0;
        num_hidden_units = 32;  % Increased for 20 inputs
        
        umax = 2;
        
        % Initialize LSTM with 20 inputs
        num_regressors = 20;
        num_control_outputs = 2;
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
        fprintf('=== Saving 20-Input ISS LSTM Controller ===\n');
        save('inverse_lstm_controller_iss_20input.mat', 'inverse_controller', 'scaling_params', 'history', 'metrics_train', 'metrics_test');
        
        %% Export for Simulink
        fprintf('\n=== Exporting Inverse Controller for Simulink ===\n');
        dlInverseNet = createDlMIMONetwork(inverse_controller);
        inverseModelInfo = exportNetworkToSimulink(dlInverseNet);
        save('Inverse_Controller_ISS_LSTM_20input.mat', 'dlInverseNet', 'inverseModelInfo', 'scaling_params');
        
        fprintf('\n=== 20-Input ISS-Stable LSTM Controller Training Completed ===\n');

    catch ME
        fprintf('\n!!! Error Encountered !!!\n');
        fprintf('Error Message: %s\n', ME.message);
        fprintf('Line %d in file %s\n', ME.stack(1).line, ME.stack(1).file);
        
        if exist('inverse_controller', 'var')
            save('partial_20input_results_error.mat', 'inverse_controller', 'scaling_params', 'history');
        end
        rethrow(ME);
    end
end

%% LSTM-Specific Helper Functions
function net = initializeMIMOLSTM(input_size, hidden_units, output_size)
    % Initialize MIMO LSTM network with Xavier/Glorot initialization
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

function [loss, grads, states] = lstmForwardBackward(net, X, Y, input_scale, lambda)
    % Forward pass for LSTM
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
    
    % Backward pass through time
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
            df = dc .* zeros(size(c(:, 1)));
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
        net.Wf = net.Wf * scale_factor;
        net.Wi = net.Wi * scale_factor;
        net.Wc = net.Wc * scale_factor;
        net.Wo = net.Wo * scale_factor;
        
        net.Uf = net.Uf * scale_factor;
        net.Ui = net.Ui * scale_factor;
        net.Uc = net.Uc * scale_factor;
        net.Uo = net.Uo * scale_factor;
    end
end

function isStable = checkStabilityLSTM(net, input_scale)
    % Check δISS condition for LSTM with numerical safety
    try
        epsilon = 1e-10;
        
        % Calculate gate activations with bounds
        sigma_f = min(sigmoid(norm([net.Wf * input_scale, net.Uf], 'fro') + norm(net.bf, 2)), 1-epsilon);
        sigma_i = min(sigmoid(norm([net.Wi * input_scale, net.Ui], 'fro') + norm(net.bi, 2)), 1-epsilon);
        sigma_o = min(sigmoid(norm([net.Wo * input_scale, net.Uo], 'fro') + norm(net.bo, 2)), 1-epsilon);
        sigma_c = min(tanh(norm([net.Wc * input_scale, net.Uc], 'fro') + norm(net.bc, 2)), 1-epsilon);
        
        % Calculate stability scores with protection
        if sigma_f > 1 - epsilon
            sigma_x = 1;
            alpha = sigma_i * norm(net.Uc, 'fro') + 0.25 * norm(net.Ui, 'fro') * sigma_c;
        else
            sigma_x = tanh(sigma_i * sigma_c / (1 - sigma_f));
            alpha = 0.25 * norm(net.Uf, 'fro') * sigma_i * sigma_c / (1 - sigma_f) + ...
                   sigma_i * norm(net.Uc, 'fro') + 0.25 * norm(net.Ui, 'fro') * sigma_c;
        end
        
        score1 = -1 + sigma_f + alpha * sigma_o + 0.25 * sigma_x * norm(net.Uo, 'fro');
        score2 = 0.25 * sigma_f * sigma_x * norm(net.Uo, 'fro');
        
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
        % Calculate with safer numerical approach
        epsilon = 1e-10;
        
        % Calculate gate activations with bounds
        sigma_f = min(sigmoid(norm([net.Wf * input_scale, net.Uf], 'fro') + norm(net.bf, 2)), 1-epsilon);
        sigma_i = min(sigmoid(norm([net.Wi * input_scale, net.Ui], 'fro') + norm(net.bi, 2)), 1-epsilon);
        sigma_o = min(sigmoid(norm([net.Wo * input_scale, net.Uo], 'fro') + norm(net.bo, 2)), 1-epsilon);
        sigma_c = min(tanh(norm([net.Wc * input_scale, net.Uc], 'fro') + norm(net.bc, 2)), 1-epsilon);
        
        % Calculate stability scores with protection
        if sigma_f > 1 - epsilon
            sigma_x = 1;
            alpha = sigma_i * norm(net.Uc, 'fro') + 0.25 * norm(net.Ui, 'fro') * sigma_c;
        else
            sigma_x = tanh(sigma_i * sigma_c / (1 - sigma_f));
            alpha = 0.25 * norm(net.Uf, 'fro') * sigma_i * sigma_c / (1 - sigma_f) + ...
                   sigma_i * norm(net.Uc, 'fro') + 0.25 * norm(net.Ui, 'fro') * sigma_c;
        end
        
        score1 = -1 + sigma_f + alpha * sigma_o + 0.25 * sigma_x * norm(net.Uo, 'fro');
        score2 = 0.25 * sigma_f * sigma_x * norm(net.Uo, 'fro');
        
        % Apply constraints with soft penalties
        loss = max(score1 - score2, 0)^2 + max(score2 - 1, 0)^2;
        
    catch
        loss = 1e6; % Large penalty if calculation fails
    end
end

function y_pred = predictStableLSTM(net, X)
    % Make predictions with the stable LSTM
    T = size(X, 2);
    n = size(net.Wf, 1);
    
    h = zeros(n, 1);
    c = zeros(n, 1);
    y_pred = zeros(size(net.Wy,1), T);
    
    for t = 1:T
        % LSTM gates
        f = sigmoid(net.Wf * X(:, t) + net.Uf * h + net.bf);
        i = sigmoid(net.Wi * X(:, t) + net.Ui * h + net.bi);
        o = sigmoid(net.Wo * X(:, t) + net.Uo * h + net.bo);
        c_tilde = tanh(net.Wc * X(:, t) + net.Uc * h + net.bc);
        
        % Cell state
        c = f .* c + i .* c_tilde;
        
        % Hidden state
        h = o .* tanh(c);
        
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
    patience = 500;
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
            best_net = net; % Save best model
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
            net = best_net; % Restore best model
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

function dlNet = createDlMIMONetwork(net)
    % Convert to dlnetwork for Simulink
    numHidden = size(net.Wf, 1);
    numInputs = size(net.Wf, 2);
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
    inputWeights = [net.Wi; net.Wf; net.Wc; net.Wo];  % Concatenate gate weights (4*numHidden x numInputs)
    recurrentWeights = [net.Ui; net.Uf; net.Uc; net.Uo];  % 4*numHidden x numHidden
    bias = [net.bi; net.bf; net.bc; net.bo];  % 4*numHidden x 1
    
    % Assign to learnables
    dlNet.Learnables.Value{1} = dlarray(inputWeights);  % InputWeights
    dlNet.Learnables.Value{2} = dlarray(recurrentWeights);  % RecurrentWeights
    dlNet.Learnables.Value{3} = dlarray(bias);  % Bias
    dlNet.Learnables.Value{4} = dlarray(net.Wy);  % Output weights
    dlNet.Learnables.Value{5} = dlarray(net.by);  % Output bias
end

%% Visualization function
function generateInverseVisualizations(net, time_train, u_train, train_pred, time_test, u_test, test_pred, history, num_hidden_units, output_names, valid_start)
    % Create visualizations for inverse controller
    
    % Training results
    figure(1);
    set(gcf, 'Position', [100, 100, 1200, 600]);
    for i = 1:2
        subplot(2, 1, i);
        plot(time_train, u_train(i,:), 'r-', 'LineWidth', 1.5); hold on;
        plot(time_train, train_pred(i,1:length(time_train)), 'b--', 'LineWidth', 1.5);
        xlabel('Time (s)'); 
        ylabel(output_names{i}); 
        title(['Training Data - ' output_names{i}]);
        legend('Actual', 'Predicted', 'Location', 'best'); 
        grid on;
    end
    sgtitle('Inverse LSTM Controller: Training Data - Actual vs Predicted Flow Rates');

    % Testing results
    figure(2);
    set(gcf, 'Position', [100, 100, 1200, 600]);
    for i = 1:2
        subplot(2, 1, i);
        plot(time_test, u_test(i,:), 'r-', 'LineWidth', 1.5); hold on;
        plot(time_test, test_pred(i,1:length(time_test)), 'b--', 'LineWidth', 1.5);
        xlabel('Time (s)'); 
        ylabel(output_names{i}); 
        title(['Test Data - ' output_names{i}]);
        legend('Actual', 'Predicted', 'Location', 'best'); 
        grid on;
    end
    sgtitle('Inverse LSTM Controller: Test Data - Actual vs Predicted Flow Rates');

    % Training progress
    figure(3);
    set(gcf, 'Position', [100, 100, 1200, 800]);
    epoch = length(history.train_loss);
    
    subplot(3,1,1);
    plot(1:epoch, history.train_loss(1:epoch), 'b-', 'LineWidth', 1.5); hold on;
    plot(1:epoch, history.test_loss(1:epoch), 'r-', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('Loss (MSE)'); title('Inverse LSTM Controller Training Progress');
    legend('Train Loss', 'Test Loss', 'Location', 'best'); grid on;

    subplot(3,1,2);
    colors = ['r', 'g'];
    for i = 1:2
        plot(1:epoch, history.fit(i,1:epoch), [colors(i) '-'], 'LineWidth', 1.5); hold on;
    end
    xlabel('Epoch'); ylabel('FIT Index'); title('FIT Index Over Time'); 
    legend(output_names, 'Location', 'best');
    grid on;

    subplot(3,1,3);
    for i = 1:2
        plot(1:epoch, history.r2(i,1:epoch), [colors(i) '-'], 'LineWidth', 1.5); hold on;
    end
    xlabel('Epoch'); ylabel('R²'); title('R² Over Time');
    legend(output_names, 'Location', 'best');
    grid on;
    
    sgtitle('Inverse LSTM Controller Training Metrics');
end

%% General Helper Functions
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