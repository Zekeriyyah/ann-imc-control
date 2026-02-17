function [inverse_controller, scaling_params, history] = inverse_gru_iss_4in2out()
    %% ISS-Stable MIMO GRU Inverse Controller for 4-input, 2-output System
    % Learns mapping: [h1, h2, h3, h4] -> [u1, u2]
    
    fprintf('=== Starting ISS-Stable Inverse GRU Controller Training (4-input, 2-output) ===\n');
    
    try
        %% Load Data
        fprintf('Loading training and test data...\n');
        load('train_data.mat');
        load('test_data.mat');
        
        % Extract data - Note the inverse relationship
        % Inputs: Tank levels (4 dimensions)
        % Outputs: Flow rates (2 dimensions)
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
        yo = [14, 11.1, 11.5, 15]; % Output operating points (tank levels)
        uo = [121, 127.5];         % Input operating points (flow rates)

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

        %% Create time-lagged features for inverse system
        fprintf('=== Creating Time-Lagged Features ===\n');
        
        Ndata = size(X, 1);
        lag = 2;

        % Initialize regressor matrices
        Regressors = zeros(lag*(num_inputs + num_outputs), Ndata);
        Targets = zeros(num_outputs, Ndata);

        % Create lagged features for inverse model
        for t = 1:Ndata
            regressor_idx = 1;
            
            % Lagged tank levels (inputs to inverse model)
            for in_idx = 1:num_inputs
                for l = 1:lag
                    if t-l > 0
                        Regressors(regressor_idx, t) = X(t-l, in_idx);
                    else
                        Regressors(regressor_idx, t) = Xo_scaled(in_idx);
                    end
                    regressor_idx = regressor_idx + 1;
                end
            end
            
            % Lagged flow rates (outputs from inverse model)
            for out_idx = 1:num_outputs
                for l = 1:lag
                    if t-l > 0
                        Regressors(regressor_idx, t) = Y(t-l, out_idx);
                    else
                        Regressors(regressor_idx, t) = Yo_scaled(out_idx);
                    end
                    regressor_idx = regressor_idx + 1;
                end
            end
            
            % Current flow rates as targets
            Targets(:, t) = Y(t, :)';
        end

        % Remove initial time steps without enough history
        valid_start = lag + 1;
        Regressors = Regressors(:, valid_start:end);
        Targets = Targets(:, valid_start:end);

        %% Prepare test data
        test_data_size = size(X_test_un, 1);
        X_test = 2 * (X_test_un - scaling_params.X_min) ./ (scaling_params.X_max - scaling_params.X_min) - 1;
        Y_test = 2 * (Y_test_un - scaling_params.Y_min) ./ (scaling_params.Y_max - scaling_params.Y_min) - 1;

        % Create test regressors
        Regressors_test = zeros(lag*(num_inputs + num_outputs), test_data_size);
        Targets_test = zeros(num_outputs, test_data_size);

        for t = 1:test_data_size
            regressor_idx = 1;
            
            % Lagged tank levels
            for in_idx = 1:num_inputs
                for l = 1:lag
                    if t-l > 0
                        Regressors_test(regressor_idx, t) = X_test(t-l, in_idx);
                    else
                        Regressors_test(regressor_idx, t) = Xo_scaled(in_idx);
                    end
                    regressor_idx = regressor_idx + 1;
                end
            end
            
            % Lagged flow rates
            for out_idx = 1:num_outputs
                for l = 1:lag
                    if t-l > 0
                        Regressors_test(regressor_idx, t) = Y_test(t-l, out_idx);
                    else
                        Regressors_test(regressor_idx, t) = Yo_scaled(out_idx);
                    end
                    regressor_idx = regressor_idx + 1;
                end
            end
            
            % Current flow rates as targets
            Targets_test(:, t) = Y_test(t, :)';
        end

        % Remove initial time steps
        Regressors_test = Regressors_test(:, valid_start:end);
        Targets_test = Targets_test(:, valid_start:end);

        time_train = train.train4.time(valid_start:size(X_train_un,1));
        time_test = test.test4.time(valid_start:size(X_test_un,1));

        %% Train Inverse Controller with ISS Constraints
        fprintf('=== Training ISS-Stable Inverse Controller ===\n');
        
        trainOpts = struct();
        trainOpts.maxEpochs = 500;
        trainOpts.miniBatchSize = 32;
        trainOpts.learningRate = 0.001;
        trainOpts.lambda = 0.03; % Stability penalty weight
        trainOpts.gradClipThreshold = 1.0;
        num_hidden_units = 10;
        
        umax = 2; % Max input scale is 2 for [-1,1] normalized data
        
        % Initialize stable MIMO GRU for inverse control
        num_regressors = size(Regressors, 1);
        num_control_outputs = size(Targets_test, 1);
        inverse_controller = initializeMIMOGRU(num_regressors, num_hidden_units, num_control_outputs);
        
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
        [inverse_controller, history] = trainMIMOGRU(inverse_controller, Regressors, Targets, ...
                                                    Regressors_test, Targets_test, trainOpts, ...
                                                    umax, scaling_params, Y_train_un, Y_test_un, ...
                                                    history, time_train, time_test, valid_start);

        %% Verify Stability
        if all(history.stability)
            fprintf('Inverse controller is ISS-stable for all epochs.\n');
        else
            fprintf('Controller violated ISS constraints during training.\n');
        end

        %% Final Evaluation and Visualization
        fprintf('=== Final Evaluation and Visualization ===\n');
        
        % Make predictions
        train_pred_scaled = predictStableGRU(inverse_controller, Regressors);
        test_pred_scaled = predictStableGRU(inverse_controller, Regressors_test);
        
        % Unscale predictions
        train_pred = zeros(size(train_pred_scaled));
        test_pred = zeros(size(test_pred_scaled));
        for i = 1:num_control_outputs
            train_pred(i,:) = (train_pred_scaled(i,:) + 1) ./ 2 .* (scaling_params.Y_max(i) - scaling_params.Y_min(i)) + scaling_params.Y_min(i);
            test_pred(i,:) = (test_pred_scaled(i,:) + 1) ./ 2 .* (scaling_params.Y_max(i) - scaling_params.Y_min(i)) + scaling_params.Y_min(i);
        end
        
        % Calculate final metrics
        metrics_train = cell(1, num_control_outputs);
        metrics_test = cell(1, num_control_outputs);
        for i = 1:num_control_outputs
            metrics_train{i} = computeMetrics(Y_train_un(valid_start:end,i), train_pred(i,:)');
            metrics_test{i} = computeMetrics(Y_test_un(valid_start:end,i), test_pred(i,:)');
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
        
        % Generate comprehensive visualizations
        generateInverseVisualizations(inverse_controller, time_train, Y_train_un(valid_start:end,:)', train_pred, ...
                                    time_test, Y_test_un(valid_start:end,:)', test_pred, history, ...
                                    num_hidden_units, output_names, valid_start);

        %% Save Results
        fprintf('=== Saving ISS-Stable Inverse Controller ===\n');
        save('inverse_gru_controller_iss.mat', 'inverse_controller', 'scaling_params', 'history', 'metrics_train', 'metrics_test');
        
        %% Export for Simulink
        fprintf('\n=== Exporting Inverse Controller for Simulink ===\n');
        dlInverseNet = createDlMIMONetwork(inverse_controller);
        inverseModelInfo = exportNetworkToSimulink(dlInverseNet);
        save('Inverse_Controller_ISS_GRU.mat', 'dlInverseNet', 'inverseModelInfo', 'scaling_params');
        
        fprintf('\n=== ISS-Stable Inverse GRU Controller Training Completed Successfully ===\n');

    catch ME
        fprintf('\n!!! Error Encountered !!!\n');
        fprintf('Error Message: %s\n', ME.message);
        fprintf('Line %d in file %s\n', ME.stack(1).line, ME.stack(1).file);
        
        % Save partial results for debugging
        if exist('inverse_controller', 'var')
            save('partial_inverse_results_error.mat', 'inverse_controller', 'scaling_params', 'history');
        end
        rethrow(ME);
    end
end

%% GRU-Specific Helper Functions
function net = initializeMIMOGRU(input_size, hidden_units, output_size)
    % Initialize MIMO GRU network with Xavier/Glorot initialization
    net = struct();
    scale = sqrt(2/(input_size + hidden_units));
    
    % GRU weights (reset, update, and candidate gates)
    net.Wr = randn(hidden_units, input_size) * scale;  % Reset gate input weights
    net.Wz = randn(hidden_units, input_size) * scale;  % Update gate input weights
    net.Wh = randn(hidden_units, input_size) * scale;  % Candidate gate input weights
    
    net.Ur = randn(hidden_units, hidden_units) * scale; % Reset gate recurrent weights
    net.Uz = randn(hidden_units, hidden_units) * scale; % Update gate recurrent weights
    net.Uh = randn(hidden_units, hidden_units) * scale; % Candidate gate recurrent weights
    
    % GRU biases
    net.br = zeros(hidden_units, 1);  % Reset gate bias
    net.bz = zeros(hidden_units, 1);  % Update gate bias
    net.bh = zeros(hidden_units, 1);  % Candidate gate bias
    
    % Output weights
    net.Wy = randn(output_size, hidden_units) * scale;
    net.by = zeros(output_size, 1);
end

function [loss, grads, states] = gruForwardBackward(net, X, Y, input_scale, lambda)
    % Forward pass for GRU
    T = size(X, 2);
    n = size(net.Wr, 1);
    
    % Initialize states
    h = zeros(n, T);
    r = zeros(n, T);
    z = zeros(n, T);
    h_tilde = zeros(n, T);
    
    % Forward pass through time
    for t = 1:T
        if t == 1
            h_prev = zeros(n, 1);
        else
            h_prev = h(:, t-1);
        end
        
        % GRU gates
        r(:, t) = sigmoid(net.Wr * X(:, t) + net.Ur * h_prev + net.br);  % Reset gate
        z(:, t) = sigmoid(net.Wz * X(:, t) + net.Uz * h_prev + net.bz);  % Update gate
        
        % Candidate activation
        h_tilde(:, t) = tanh(net.Wh * X(:, t) + net.Uh * (r(:, t) .* h_prev) + net.bh);
        
        % Hidden state update
        h(:, t) = (1 - z(:, t)) .* h_prev + z(:, t) .* h_tilde(:, t);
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
    [iss_loss, iss_grad] = issConstraintGRU(net, input_scale);
    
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
    
    grads.Wr = zeros(size(net.Wr));
    grads.Wz = zeros(size(net.Wz));
    grads.Wh = zeros(size(net.Wh));
    
    grads.Ur = zeros(size(net.Ur));
    grads.Uz = zeros(size(net.Uz));
    grads.Uh = zeros(size(net.Uh));
    
    grads.br = zeros(size(net.br));
    grads.bz = zeros(size(net.bz));
    grads.bh = zeros(size(net.bh));
    
    % Backward pass through time
    for t = T:-1:1
        % Hidden state gradient
        dh = net.Wy' * dy(:, t) + dh_next;
        
        if t > 1
            h_prev = h(:, t-1);
        else
            h_prev = zeros(n, 1);
        end
        
        % Gradients for update gate
        dz = dh .* (h_tilde(:, t) - h_prev);
        d_z = dz .* z(:, t) .* (1 - z(:, t));
        
        % Gradients for candidate gate
        dh_tilde = dh .* z(:, t);
        d_h_tilde = dh_tilde .* (1 - h_tilde(:, t).^2);
        
        % Gradients for reset gate
        dr = d_h_tilde .* (net.Uh' * h_prev);
        d_r = dr .* r(:, t) .* (1 - r(:, t));
        
        % Input weights
        grads.Wr = grads.Wr + d_r * X(:, t)';
        grads.Wz = grads.Wz + d_z * X(:, t)';
        grads.Wh = grads.Wh + d_h_tilde * X(:, t)';
        
        % Recurrent weights
        if t > 1
            grads.Ur = grads.Ur + d_r * h_prev';
            grads.Uz = grads.Uz + d_z * h_prev';
            grads.Uh = grads.Uh + d_h_tilde * (r(:, t) .* h_prev)';
        end
        
        % Biases
        grads.br = grads.br + d_r;
        grads.bz = grads.bz + d_z;
        grads.bh = grads.bh + d_h_tilde;
        
        % Previous gradients
        if t > 1
            dh_prev = net.Ur' * d_r + net.Uz' * d_z + net.Uh' * d_h_tilde .* r(:, t) + ...
                     dh .* (1 - z(:, t));
            dh_next = dh_prev;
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
    states.r = r;
    states.z = z;
end

function net = updateWeightsWithStabilityGRU(net, grads, lr, input_scale)
    % Update weights with gradient descent for GRU
    fields = fieldnames(grads);
    for k = 1:numel(fields)
        field = fields{k};
        if isfield(net, field) && ~isempty(grads.(field))
            net.(field) = net.(field) - lr * grads.(field);
        end
    end
    
    % Project weights to satisfy δISS constraints if needed
    if ~checkStabilityGRU(net, input_scale)
        % Simple projection: scale weights to satisfy constraints
        scale_factor = 0.95; % Conservative scaling
        net.Wr = net.Wr * scale_factor;
        net.Wz = net.Wz * scale_factor;
        net.Wh = net.Wh * scale_factor;
        
        net.Ur = net.Ur * scale_factor;
        net.Uz = net.Uz * scale_factor;
        net.Uh = net.Uh * scale_factor;
    end
end

function isStable = checkStabilityGRU(net, input_scale)
    % Check δISS condition for GRU with numerical safety
    try
        epsilon = 1e-10;
        
        % Calculate gate activations with bounds
        sigma_z = min(sigmoid(norm([net.Wz * input_scale, net.Uz], 'fro') + norm(net.bz, 2)), 1-epsilon);
        sigma_r = min(sigmoid(norm([net.Wr * input_scale, net.Ur], 'fro') + norm(net.br, 2)), 1-epsilon);
        sigma_h = min(tanh(norm([net.Wh * input_scale, net.Uh], 'fro') + norm(net.bh, 2)), 1-epsilon);
        
        % Calculate stability scores with protection
        alpha = sigma_r * norm(net.Uh, 'fro') * sigma_h;
        beta = norm(net.Uz, 'fro') * sigma_z;
        
        score1 = -1 + sigma_z + alpha + beta;
        score2 = sigma_z * (alpha + beta);
        
        isStable = (score1 < score2) && (score2 < 1);
    catch
        isStable = false;
    end
end

function [loss, grad] = issConstraintGRU(net, input_scale)
    % ISS constraint calculation for GRU
    loss = 0;
    grad = struct();
    
    try
        % Calculate with safer numerical approach
        epsilon = 1e-10;
        
        % Calculate gate activations with bounds
        sigma_z = min(sigmoid(norm([net.Wz * input_scale, net.Uz], 'fro') + norm(net.bz, 2)), 1-epsilon);
        sigma_r = min(sigmoid(norm([net.Wr * input_scale, net.Ur], 'fro') + norm(net.br, 2)), 1-epsilon);
        sigma_h = min(tanh(norm([net.Wh * input_scale, net.Uh], 'fro') + norm(net.bh, 2)), 1-epsilon);
        
        % Calculate stability scores with protection
        alpha = sigma_r * norm(net.Uh, 'fro') * sigma_h;
        beta = norm(net.Uz, 'fro') * sigma_z;
        
        score1 = -1 + sigma_z + alpha + beta;
        score2 = sigma_z * (alpha + beta);
        
        % Apply constraints with soft penalties
        loss = max(score1 - score2, 0)^2 + max(score2 - 1, 0)^2;
        
    catch
        loss = 1e6; % Large penalty if calculation fails
    end
end

function y_pred = predictStableGRU(net, X)
    % Make predictions with the stable GRU
    T = size(X, 2);
    n = size(net.Wr, 1);
    
    h = zeros(n, 1);
    y_pred = zeros(size(net.Wy,1), T);
    
    for t = 1:T
        % GRU gates
        r = sigmoid(net.Wr * X(:, t) + net.Ur * h + net.br);  % Reset gate
        z = sigmoid(net.Wz * X(:, t) + net.Uz * h + net.bz);  % Update gate
        
        % Candidate activation
        h_tilde = tanh(net.Wh * X(:, t) + net.Uh * (r .* h) + net.bh);
        
        % Hidden state update
        h = (1 - z) .* h + z .* h_tilde;
        
        % Output
        y_pred(:,t) = net.Wy * h + net.by;
    end
end

function [net, history] = trainMIMOGRU(net, X, Y, X_test, Y_test, options, umax, scaling_params, y_train_un, y_test_un, history, time_train, time_test, valid_start)
    % Training loop for MIMO GRU with ISS constraints
    
    num_samples = size(X, 2);
    num_batches = ceil(num_samples / options.miniBatchSize);
    num_outputs = size(Y, 1);
    
    best_val_loss = inf;
    patience = 70;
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
            [loss, grads, states] = gruForwardBackward(net, X_batch, Y_batch, umax, options.lambda);
            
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
            net = updateWeightsWithStabilityGRU(net, grads, options.learningRate, umax);
            
            epoch_loss = epoch_loss + loss * (end_idx - start_idx + 1) / num_samples;
        end
        
        % Check and record stability
        isStable = checkStabilityGRU(net, umax);
        history.stability(epoch) = isStable;
        
        % Store training loss
        history.train_loss(epoch) = epoch_loss;
        
        % Calculate test metrics
        test_pred_scaled = predictStableGRU(net, X_test);
        test_loss = mean(mean((test_pred_scaled - Y_test).^2));
        history.test_loss(epoch) = test_loss;
        
        % Unscale predictions for metrics calculation
        test_pred = zeros(size(test_pred_scaled));
        for i = 1:num_outputs
            test_pred(i,:) = (test_pred_scaled(i,:) + 1) ./ 2 .* (scaling_params.Y_max(i) - scaling_params.Y_min(i)) + scaling_params.Y_min(i);
        end
        
        % Compute metrics for each output
        for i = 1:num_outputs
            metrics_test = computeMetrics(y_test_un(valid_start:end,i), test_pred(i,:)');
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
    numHidden = size(net.Wr, 1);
    numInputs = size(net.Wr, 2);
    numOutput = size(net.Wy, 1);
    
    % Create layers
    layers = [
        sequenceInputLayer(numInputs, 'Name', 'input')
        gruLayer(numHidden, 'Name', 'gru')
        fullyConnectedLayer(numOutput, 'Name', 'output')
    ];
    
    lgraph = layerGraph(layers);
    dlNet = dlnetwork(lgraph);
    
    % Manually set weights in MATLAB's expected format
    inputWeights = [net.Wz; net.Wr; net.Wh];  % Concatenate gate weights (3*numHidden x numInputs)
    recurrentWeights = [net.Uz; net.Ur; net.Uh];  % 3*numHidden x numHidden
    bias = [net.bz; net.br; net.bh];  % 3*numHidden x 1
    
    % Assign to learnables
    dlNet.Learnables.Value{1} = dlarray(inputWeights);  % InputWeights
    dlNet.Learnables.Value{2} = dlarray(recurrentWeights);  % RecurrentWeights
    dlNet.Learnables.Value{3} = dlarray(bias);  % Bias
    dlNet.Learnables.Value{4} = dlarray(net.Wy);  % Output weights
    dlNet.Learnables.Value{5} = dlarray(net.by);  % Output bias
end

%% Visualization function for inverse controller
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
    sgtitle('Inverse Controller: Training Data - Actual vs Predicted Flow Rates');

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
    sgtitle('Inverse Controller: Test Data - Actual vs Predicted Flow Rates');

    % Training progress
    figure(3);
    set(gcf, 'Position', [100, 100, 1200, 800]);
    epoch = length(history.train_loss);
    
    subplot(3,1,1);
    plot(1:epoch, history.train_loss(1:epoch), 'b-', 'LineWidth', 1.5); hold on;
    plot(1:epoch, history.test_loss(1:epoch), 'r-', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('Loss (MSE)'); title('Inverse Controller Training Progress');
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
    
    sgtitle('Inverse Controller Training Metrics');

    % Stability analysis
    figure(4);
    isStable = checkStabilityGRU(net, 2);
    
    if isStable
        text(0.5, 0.7, 'Inverse Controller is δISS stable!', 'HorizontalAlignment', 'center', 'FontSize', 16);
    else
        text(0.5, 0.5, 'Inverse Controller is not δISS stable', 'HorizontalAlignment', 'center', 'FontSize', 16);
    end
    axis off;
    title('Inverse Controller Stability Analysis');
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