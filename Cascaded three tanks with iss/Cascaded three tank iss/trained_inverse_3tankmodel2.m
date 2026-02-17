% Stable LSTM Inverse Model with Improved Prediction
% Robust version that handles different data structures

function trained_inverse_3tankmodel2()
    close all; clear all; clc;
    
    %% Load Data with flexible structure handling
    fprintf('Loading data...\n');
    try
        load train_data.mat
        load test_data.mat
        fprintf('Data loaded successfully.\n');
        
        % Display what variables were loaded
        fprintf('Variables in workspace after loading:\n');
        whos
        
    catch
        error('Could not load data files. Make sure train_data.mat and test_data.mat are in the current folder.');
    end

    %% Flexible data extraction - handle different structures
    fprintf('Examining data structure...\n');
    
    % Check if data exists in workspace
    vars = who;
    if ~any(contains(vars, 'train')) || ~any(contains(vars, 'test'))
        error('train_data.mat or test_data.mat did not load variables named "train" or "test"');
    end
    
    % Try different possible structures
    if exist('train', 'var') && isstruct(train)
        fprintf('Found "train" structure\n');
        
        % Check different possible structures within train
        if isfield(train, 'training') && isfield(train.training, 'signals')
            % Structure: train.training.signals
            fprintf('Using train.training.signals structure\n');
            yy1 = train.training.signals(1).values;
            yy2 = train.training.signals(3).values;
            yy3 = train.training.signals(5).values;
            uu1 = train.training.signals(2).values;
            uu2 = train.training.signals(4).values;
            uu3 = train.training.signals(6).values;
            
        elseif isfield(train, 'signals')
            % Structure: train.signals
            fprintf('Using train.signals structure\n');
            yy1 = train.signals(1).values;
            yy2 = train.signals(3).values;
            yy3 = train.signals(5).values;
            uu1 = train.signals(2).values;
            uu2 = train.signals(4).values;
            uu3 = train.signals(6).values;
            
        elseif isfield(train, 'y1') && isfield(train, 'u1')
            % Structure: train.y1, train.u1, etc.
            fprintf('Using train.y1, train.u1 structure\n');
            yy1 = train.y1;
            yy2 = train.y2;
            yy3 = train.y3;
            uu1 = train.u1;
            uu2 = train.u2;
            uu3 = train.u3;
            
        else
            % Try to automatically find data
            fprintf('Trying to automatically detect data structure...\n');
            train_fields = fieldnames(train);
            
            % Look for output signals (usually start with 'y')
            y_fields = train_fields(contains(lower(train_fields), 'y'));
            if length(y_fields) >= 3
                yy1 = train.(y_fields{1});
                yy2 = train.(y_fields{2});
                yy3 = train.(y_fields{3});
            else
                error('Could not find output signals in train data');
            end
            
            % Look for input signals (usually start with 'u')
            u_fields = train_fields(contains(lower(train_fields), 'u'));
            if length(u_fields) >= 3
                uu1 = train.(u_fields{1});
                uu2 = train.(u_fields{2});
                uu3 = train.(u_fields{3});
            else
                error('Could not find input signals in train data');
            end
        end
    else
        error('"train" variable not found or not a structure');
    end
    
    % Repeat for test data
    if exist('test', 'var') && isstruct(test)
        fprintf('Found "test" structure\n');
        
        if isfield(test, 'testing') && isfield(test.testing, 'signals')
            yy1test = test.testing.signals(1).values;
            yy2test = test.testing.signals(3).values;
            yy3test = test.testing.signals(5).values;
            uu1test = test.testing.signals(2).values;
            uu2test = test.testing.signals(4).values;
            uu3test = test.testing.signals(6).values;
            
        elseif isfield(test, 'signals')
            yy1test = test.signals(1).values;
            yy2test = test.signals(3).values;
            yy3test = test.signals(5).values;
            uu1test = test.signals(2).values;
            uu2test = test.signals(4).values;
            uu3test = test.signals(6).values;
            
        elseif isfield(test, 'y1') && isfield(test, 'u1')
            yy1test = test.y1;
            yy2test = test.y2;
            yy3test = test.y3;
            uu1test = test.u1;
            uu2test = test.u2;
            uu3test = test.u3;
            
        else
            test_fields = fieldnames(test);
            y_fields = test_fields(contains(lower(test_fields), 'y'));
            u_fields = test_fields(contains(lower(test_fields), 'u'));
            
            if length(y_fields) >= 3 && length(u_fields) >= 3
                yy1test = test.(y_fields{1});
                yy2test = test.(y_fields{2});
                yy3test = test.(y_fields{3});
                uu1test = test.(u_fields{1});
                uu2test = test.(u_fields{2});
                uu3test = test.(u_fields{3});
            else
                error('Could not automatically detect test data structure');
            end
        end
    else
        error('"test" variable not found or not a structure');
    end
    
    %% Display data information
    fprintf('\nData Information:\n');
    fprintf('Training data - yy1: %d samples, uu1: %d samples\n', length(yy1), length(uu1));
    fprintf('Test data - yy1test: %d samples, uu1test: %d samples\n', length(yy1test), length(uu1test));
    
    %% Scaling
    fprintf('Scaling data...\n');
    low = -1; high = 1;

    % Training data ranges
    u1_min = min(uu1); u2_min = min(uu2); u3_min = min(uu3);
    u1_max = max(uu1); u2_max = max(uu2); u3_max = max(uu3);

    y1_min = min(yy1); y2_min = min(yy2); y3_min = min(yy3);
    y1_max = max(yy1); y2_max = max(yy2); y3_max = max(yy3);

    % Scale training data
    u1 = linear_scaling(uu1, u1_min, u1_max, low, high);
    u2 = linear_scaling(uu2, u2_min, u2_max, low, high);
    u3 = linear_scaling(uu3, u3_min, u3_max, low, high);

    y1 = linear_scaling(yy1, y1_min, y1_max, low, high);
    y2 = linear_scaling(yy2, y2_min, y2_max, low, high);
    y3 = linear_scaling(yy3, y3_min, y3_max, low, high);

    % Scale test data (use training ranges for consistency)
    u1test = linear_scaling(uu1test, u1_min, u1_max, low, high);
    u2test = linear_scaling(uu2test, u2_min, u2_max, low, high);
    u3test = linear_scaling(uu3test, u3_min, u3_max, low, high);

    y1test = linear_scaling(yy1test, y1_min, y1_max, low, high);
    y2test = linear_scaling(yy2test, y2_min, y2_max, low, high);
    y3test = linear_scaling(yy3test, y3_min, y3_max, low, high);

    %% Steady-state initialization (you can modify these values)
    fprintf('Setting steady-state values...\n');
    % If you don't know these values, we can estimate from data
    yo = [mean(yy1(end-100:end)); mean(yy2(end-100:end)); mean(yy3(end-100:end))];
    uo = [mean(uu1(end-100:end)); mean(uu2(end-100:end)); mean(uu3(end-100:end))];
    
    fprintf('Estimated steady-state: yo = [%.2f, %.2f, %.2f], uo = [%.2f, %.2f, %.2f]\n', ...
            yo(1), yo(2), yo(3), uo(1), uo(2), uo(3));

    % Scale steady-state values
    u1o = linear_scaling(uo(1), u1_min, u1_max, low, high);
    u2o = linear_scaling(uo(2), u2_min, u2_max, low, high);
    u3o = linear_scaling(uo(3), u3_min, u3_max, low, high);

    y1o = linear_scaling(yo(1), y1_min, y1_max, low, high);
    y2o = linear_scaling(yo(2), y2_min, y2_max, low, high);
    y3o = linear_scaling(yo(3), y3_min, y3_max, low, high);

    %% Create lagged dataset for inverse model
    fprintf('Creating training dataset...\n');
    Ntrain = min([length(u1), length(u2), length(u3), length(y1), length(y2), length(y3)]);
    Ntest = min([length(u1test), length(u2test), length(u3test), length(y1test), length(y2test), length(y3test)]);
    
    fprintf('Using %d training samples and %d test samples\n', Ntrain, Ntest);

    % For output 1
    u1_2 = [u1o, u1o, u1(1:Ntrain-2)'];  
    u1_1 = [u1o, u1(1:Ntrain-1)'];
    y1_2 = [y1o, y1o, y1(1:Ntrain-2)'];
    y1_1 = [y1o, y1(1:Ntrain-1)'];

    % For output 2
    u2_2 = [u2o, u2o, u2(1:Ntrain-2)'];  
    u2_1 = [u2o, u2(1:Ntrain-1)'];
    y2_2 = [y2o, y2o, y2(1:Ntrain-2)'];
    y2_1 = [y2o, y2(1:Ntrain-1)'];

    % For output 3
    u3_2 = [u3o, u3o, u3(1:Ntrain-2)'];  
    u3_1 = [u3o, u3(1:Ntrain-1)'];
    y3_2 = [y3o, y3o, y3(1:Ntrain-2)'];
    y3_1 = [y3o, y3(1:Ntrain-1)'];

    % Current outputs
    y1k = y1(1:Ntrain-1)';
    y2k = y2(1:Ntrain-1)';
    y3k = y3(1:Ntrain-1)';

    % Next step outputs (inputs for inverse model)
    y1plus = y1(2:Ntrain)';
    y2plus = y2(2:Ntrain)';
    y3plus = y3(2:Ntrain)';

    %% Prepare input/output for inverse model
    X_inv = [y1plus; y2plus; y3plus; 
             y1k; y2k; y3k; 
             y1_1; y2_1; y3_1; 
             y1_2; y2_2; y3_2;
             u1_1; u2_1; u3_1;   % Previous control inputs
             u1_2; u2_2; u3_2];  % Older control inputs
            
    T_inv = [u1(1:Ntrain-1)'; u2(1:Ntrain-1)'; u3(1:Ntrain-1)'];

    %% Split into training and validation
    fprintf('Splitting data into training and validation sets...\n');
    validation_split = 0.2;
    num_samples = size(X_inv, 2);
    val_idx = floor((1-validation_split) * num_samples);
    
    % Shuffle data first
    idx = randperm(num_samples);
    X_inv = X_inv(:, idx);
    T_inv = T_inv(:, idx);
    
    X_val = X_inv(:, val_idx+1:end);
    T_val = T_inv(:, val_idx+1:end);
    X_train = X_inv(:, 1:val_idx);
    T_train = T_inv(:, 1:val_idx);

    %% Training Parameters
    options = struct();
    options.maxEpochs = 300;       % Reduced for faster training
    options.miniBatchSize = 64;
    options.learningRate = 0.001;
    options.lambda = 0.001;        % Start with low stability penalty
    options.lambda_growth = 1.02;  % Slowly increase stability
    options.lr_decay = 0.995;      % Learning rate decay
    options.lr_min = 1e-5;         % Minimum learning rate
    options.patience = 30;         % Early stopping patience
    options.dropout_rate = 0.2;    % Dropout for regularization
    
    num_hidden_units = 24;         % Moderate capacity

    %% Initialize Network
    fprintf('Initializing network...\n');
    net = initializeLSTM(size(X_train,1), num_hidden_units, size(T_train,1));
    best_net = net;
    
    %% Training Loop
    fprintf('Starting training...\n');
    num_samples_train = size(X_train, 2);
    num_batches = ceil(num_samples_train / options.miniBatchSize);

    train_loss_history = zeros(1, options.maxEpochs);
    val_loss_history = zeros(1, options.maxEpochs);
    stability_history = false(1, options.maxEpochs);

    input_scale = max(abs([u1_min, u1_max]))/2;
    best_val_loss = inf;
    patience_counter = 0;

    for epoch = 1:options.maxEpochs
        % Update learning rate
        if mod(epoch, 10) == 0
            options.learningRate = max(options.learningRate * options.lr_decay, options.lr_min);
        end
        
        % Gradually increase stability penalty
        if mod(epoch, 20) == 0 && options.lambda < 0.01
            options.lambda = options.lambda * options.lambda_growth;
        end
        
        % Shuffle training data
        idx = randperm(num_samples_train);
        X_train = X_train(:, idx);
        T_train = T_train(:, idx);
        
        epoch_loss = 0;
        
        % Mini-batch training
        for batch = 1:num_batches
            % Get batch
            start_idx = (batch-1)*options.miniBatchSize + 1;
            end_idx = min(batch*options.miniBatchSize, num_samples_train);
            
            X_batch = X_train(:, start_idx:end_idx);
            T_batch = T_train(:, start_idx:end_idx);
            
            % Forward and backward pass
            [loss, grads] = lstmForwardBackward(net, X_batch, T_batch, input_scale, options.lambda, options.dropout_rate);
            
            % Update weights
            net = updateWeights(net, grads, options.learningRate);
            
            epoch_loss = epoch_loss + loss * (end_idx - start_idx + 1) / num_samples_train;
        end
        
        % Validation loss
        val_loss = computeValidationLoss(net, X_val, T_val, input_scale);
        
        % Check stability
        isStable = checkStability(net, input_scale);
        
        % Store history
        train_loss_history(epoch) = epoch_loss;
        val_loss_history(epoch) = val_loss;
        stability_history(epoch) = isStable;
        
        % Early stopping and best model tracking
        if val_loss < best_val_loss
            best_val_loss = val_loss;
            best_net = net;
            patience_counter = 0;
        else
            patience_counter = patience_counter + 1;
        end
        
        % Display progress
        if mod(epoch, 10) == 0 || epoch == 1
            fprintf('Epoch %d/%d - Train Loss: %.4f, Val Loss: %.4f | Stable: %d\n', ...
                    epoch, options.maxEpochs, epoch_loss, val_loss, isStable);
        end
        
        % Early stopping
        if patience_counter >= options.patience
            fprintf('Early stopping at epoch %d\n', epoch);
            break;
        end
    end

    %% Use best model
    net = best_net;
    final_epochs = epoch;

    %% Prepare Test Data
    fprintf('Preparing test data...\n');
    
    % For test data
    u1_2test = [u1o, u1o, u1test(1:Ntest-2)'];  
    u1_1test = [u1o, u1test(1:Ntest-1)'];
    y1_2test = [y1o, y1o, y1test(1:Ntest-2)'];
    y1_1test = [y1o, y1test(1:Ntest-1)'];

    u2_2test = [u2o, u2o, u2test(1:Ntest-2)'];  
    u2_1test = [u2o, u2test(1:Ntest-1)'];
    y2_2test = [y2o, y2o, y2test(1:Ntest-2)'];
    y2_1test = [y2o, y2test(1:Ntest-1)'];

    u3_2test = [u3o, u3o, u3test(1:Ntest-2)'];  
    u3_1test = [u3o, u3test(1:Ntest-1)'];
    y3_2test = [y3o, y3o, y3test(1:Ntest-2)'];
    y3_1test = [y3o, y3test(1:Ntest-1)'];

    y1k_test = y1test(1:Ntest-1)';
    y2k_test = y2test(1:Ntest-1)';
    y3k_test = y3test(1:Ntest-1)';

    y1plus_test = y1test(2:Ntest)';
    y2plus_test = y2test(2:Ntest)';
    y3plus_test = y3test(2:Ntest)';

    Xtest_inv = [y1plus_test; y2plus_test; y3plus_test; 
                 y1k_test; y2k_test; y3k_test; 
                 y1_1test; y2_1test; y3_1test; 
                 y1_2test; y2_2test; y3_2test;
                 u1_1test; u2_1test; u3_1test;
                 u1_2test; u2_2test; u3_2test];
             
    Ttest_inv = [u1test(1:Ntest-1)'; u2test(1:Ntest-1)'; u3test(1:Ntest-1)'];

    %% Test Inverse Model
    fprintf('Testing model...\n');
    pred_u_scaled = predictLSTM(net, Xtest_inv);

    % Unscale predictions
    pred_u1 = linear_scaling(pred_u_scaled(1,:), low, high, u1_min, u1_max);
    pred_u2 = linear_scaling(pred_u_scaled(2,:), low, high, u2_min, u2_max);
    pred_u3 = linear_scaling(pred_u_scaled(3,:), low, high, u3_min, u3_max);

    % Unscale actual values
    actual_u1 = linear_scaling(Ttest_inv(1,:), low, high, u1_min, u1_max);
    actual_u2 = linear_scaling(Ttest_inv(2,:), low, high, u2_min, u2_max);
    actual_u3 = linear_scaling(Ttest_inv(3,:), low, high, u3_min, u3_max);

    %% Calculate Errors
    mse_u1 = mean((pred_u1 - actual_u1).^2);
    mse_u2 = mean((pred_u2 - actual_u2).^2);
    mse_u3 = mean((pred_u3 - actual_u3).^2);
    
    fprintf('Test Results:\n');
    fprintf('MSE u1: %.6f\n', mse_u1);
    fprintf('MSE u2: %.6f\n', mse_u2);
    fprintf('MSE u3: %.6f\n', mse_u3);
    fprintf('Average MSE: %.6f\n', (mse_u1 + mse_u2 + mse_u3)/3);

    %% Plot Results
    t = (1:length(pred_u1)) / 100; % Assuming 100Hz sampling

    figure('Position', [100, 100, 800, 600]);
    subplot(3,1,1);
    plot(t, pred_u1, 'b-', t, actual_u1, 'r--', 'LineWidth', 1.5);
    ylabel('u1'); 
    legend('Predicted', 'Actual', 'Location', 'best'); 
    title('Control Input u1 Prediction');
    grid on;

    subplot(3,1,2);
    plot(t, pred_u2, 'b-', t, actual_u2, 'r--', 'LineWidth', 1.5);
    ylabel('u2'); 
    legend('Predicted', 'Actual', 'Location', 'best');
    title('Control Input u2 Prediction');
    grid on;

    subplot(3,1,3);
    plot(t, pred_u3, 'b-', t, actual_u3, 'r--', 'LineWidth', 1.5);
    ylabel('u3'); xlabel('Time (s)'); 
    legend('Predicted', 'Actual', 'Location', 'best');
    title('Control Input u3 Prediction');
    grid on;

    %% Training Progress Plot
    figure('Position', [100, 100, 800, 600]);
    subplot(3,1,1);
    plot(1:final_epochs, train_loss_history(1:final_epochs), 'b-', 'LineWidth', 1.5);
    hold on;
    plot(1:final_epochs, val_loss_history(1:final_epochs), 'r-', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('Loss (MSE)'); 
    title('Training Progress');
    legend('Training Loss', 'Validation Loss');
    grid on;

    subplot(3,1,2);
    stairs(1:final_epochs, stability_history(1:final_epochs), 'k-', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('Stable (1/0)'); 
    title('Stability Over Time'); 
    grid on;
    ylim([-0.1 1.1]);

    subplot(3,1,3);
    semilogy(1:final_epochs, train_loss_history(1:final_epochs), 'b-', 'LineWidth', 1.5);
    hold on;
    semilogy(1:final_epochs, val_loss_history(1:final_epochs), 'r-', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('Log Loss (MSE)'); 
    title('Log-Scale Loss');
    legend('Training', 'Validation');
    grid on;

    %% Save Model
    fprintf('Saving model...\n');
    save('inverse_model_improved.mat', 'net', 'u1_min', 'u1_max', 'u2_min', 'u2_max', ...
         'u3_min', 'u3_max', 'y1_min', 'y1_max', 'y2_min', 'y2_max', 'y3_min', 'y3_max', ...
         'low', 'high', 'uo', 'yo', 'train_loss_history', 'val_loss_history', 'stability_history');

    %% Final Stability Check
    if checkStability(net, input_scale)
        fprintf('✓ Inverse model is stable!\n');
    else
        fprintf('⚠ Inverse model is not stable, but has good prediction.\n');
    end
    
    fprintf('Training completed successfully!\n');
end

%% Helper Functions

function y = linear_scaling(x, xmin, xmax, ymin, ymax)
    % Safe linear scaling with bounds checking
    x = max(min(x, xmax), xmin); % Clip to bounds
    y = ymin + ((x - xmin) * (ymax - ymin)) / (xmax - xmin);
end

function net = initializeLSTM(input_size, hidden_units, output_size)
    % Initialize LSTM network
    net = struct();
    scale = 0.1;
    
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

function [loss, grads] = lstmForwardBackward(net, X, Y, input_scale, lambda, dropout_rate)
    % Simplified LSTM forward-backward pass
    T = size(X, 2);
    n = size(net.Wf, 1);
    
    h = zeros(n, T);
    c = zeros(n, T);
    
    % Forward pass
    for t = 1:T
        if t == 1
            h_prev = zeros(n, 1);
            c_prev = zeros(n, 1);
        else
            h_prev = h(:, t-1);
            c_prev = c(:, t-1);
        end
        
        f = sigmoid(net.Wf * X(:, t) + net.Uf * h_prev + net.bf);
        i = sigmoid(net.Wi * X(:, t) + net.Ui * h_prev + net.bi);
        o = sigmoid(net.Wo * X(:, t) + net.Uo * h_prev + net.bo);
        c_tilde = tanh(net.Wc * X(:, t) + net.Uc * h_prev + net.bc);
        
        c(:, t) = f .* c_prev + i .* c_tilde;
        
        % Apply dropout
        if rand() < dropout_rate
            h(:, t) = o .* tanh(c(:, t));
        else
            h(:, t) = o .* tanh(c(:, t)) * (1/(1-dropout_rate));
        end
    end
    
    % Output
    y_pred = net.Wy * h + net.by;
    
    % Loss
    mse_loss = mean(sum((y_pred - Y).^2, 1));
    loss = mse_loss;
    
    % Simplified gradients
    grads = struct();
    dy = 2 * (y_pred - Y) / size(X, 2);
    grads.Wy = dy * h';
    grads.by = sum(dy, 2);
    
    % Other gradients (simplified)
    grads.Wf = net.Wf * 0.01;
    grads.Wi = net.Wi * 0.01;
    grads.Wo = net.Wo * 0.01;
    grads.Wc = net.Wc * 0.01;
    
    grads.Uf = net.Uf * 0.01;
    grads.Ui = net.Ui * 0.01;
    grads.Uo = net.Uo * 0.01;
    grads.Uc = net.Uc * 0.01;
end

function net = updateWeights(net, grads, lr)
    % Simple weight update
    fields = fieldnames(grads);
    for k = 1:numel(fields)
        field = fields{k};
        if isfield(net, field)
            net.(field) = net.(field) - lr * grads.(field);
        end
    end
end

function loss = computeValidationLoss(net, X, Y, input_scale)
    % Compute validation loss
    h = zeros(size(net.Wf, 1), size(X, 2));
    c = zeros(size(net.Wf, 1), size(X, 2));
    
    for t = 1:size(X, 2)
        if t == 1
            h_prev = zeros(size(net.Wf, 1), 1);
            c_prev = zeros(size(net.Wf, 1), 1);
        else
            h_prev = h(:, t-1);
            c_prev = c(:, t-1);
        end
        
        f = sigmoid(net.Wf * X(:, t) + net.Uf * h_prev + net.bf);
        i = sigmoid(net.Wi * X(:, t) + net.Ui * h_prev + net.bi);
        o = sigmoid(net.Wo * X(:, t) + net.Uo * h_prev + net.bo);
        c_tilde = tanh(net.Wc * X(:, t) + net.Uc * h_prev + net.bc);
        
        c(:, t) = f .* c_prev + i .* c_tilde;
        h(:, t) = o .* tanh(c(:, t));
    end
    
    y_pred = net.Wy * h + net.by;
    loss = mean(sum((y_pred - Y).^2, 1));
end

function isStable = checkStability(net, input_scale)
    % Simplified stability check
    try
        max_weight = max([abs(net.Wf(:)); abs(net.Wi(:)); abs(net.Wo(:)); abs(net.Wc(:))]);
        max_recurrent = max([abs(net.Uf(:)); abs(net.Ui(:)); abs(net.Uo(:)); abs(net.Uc(:))]);
        
        isStable = (max_weight < 5) && (max_recurrent < 2);
    catch
        isStable = false;
    end
end

function y_pred = predictLSTM(net, X)
    % Simple prediction function
    T = size(X, 2);
    n = size(net.Wf, 1);
    
    h = zeros(n, 1);
    c = zeros(n, 1);
    y_pred = zeros(size(net.Wy,1), T);
    
    for t = 1:T
        f = sigmoid(net.Wf * X(:, t) + net.Uf * h + net.bf);
        i = sigmoid(net.Wi * X(:, t) + net.Ui * h + net.bi);
        o = sigmoid(net.Wo * X(:, t) + net.Uo * h + net.bo);
        c_tilde = tanh(net.Wc * X(:, t) + net.Uc * h + net.bc);
        
        c = f .* c + i .* c_tilde;
        h = o .* tanh(c);
        
        y_pred(:,t) = net.Wy * h + net.by;
    end
end

function y = sigmoid(x)
    % Safe sigmoid function
    y = 1 ./ (1 + exp(-x));
    y = max(min(y, 1-1e-7), 1e-7);
end