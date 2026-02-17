% LSTM Inverse Model with ISS Stability
% Complete MATLAB 

function trained_inverse_3tank_enhanced()
    % Clear everything and close all figures
    close all; 
    clear all; 
    clc;
    
    fprintf('Starting LSTM Inverse Model Training...\n');
    
    %% Load Data
    fprintf('Loading data...\n');
    try
        load train_data.mat
        load test_data.mat
        fprintf('Data loaded successfully!\n');
    catch
        error('Could not load data files. Make sure train_data.mat and test_data.mat are in your current folder.');
    end

    %% Extract Data from Loaded Files
    fprintf('Extracting data...\n');
    
    % Training data
    yy1 = train.training.signals(1).values; % Output 1
    yy2 = train.training.signals(3).values; % Output 2
    yy3 = train.training.signals(5).values; % Output 3

    uu1 = train.training.signals(2).values; % Input 1
    uu2 = train.training.signals(4).values; % Input 2
    uu3 = train.training.signals(6).values; % Input 3

    % Test data
    yy1test = test.testing.signals(1).values;
    yy2test = test.testing.signals(3).values;
    yy3test = test.testing.signals(5).values;

    uu1test = test.testing.signals(2).values;
    uu2test = test.testing.signals(4).values;
    uu3test = test.testing.signals(6).values;

    %% Z-Score Normalization (Better for machine learning)
    fprintf('Normalizing data...\n');
    
    % Calculate mean and standard deviation for training data
    u_mean = mean([uu1, uu2, uu3]);
    u_std = std([uu1, uu2, uu3]);
    y_mean = mean([yy1, yy2, yy3]);
    y_std = std([yy1, yy2, yy3]);

    % Normalize training data
    u1 = (uu1 - u_mean(1)) / u_std(1);
    u2 = (uu2 - u_mean(2)) / u_std(2);
    u3 = (uu3 - u_mean(3)) / u_std(3);

    y1 = (yy1 - y_mean(1)) / y_std(1);
    y2 = (yy2 - y_mean(2)) / y_std(2);
    y3 = (yy3 - y_mean(3)) / y_std(3);

    % Normalize test data using training statistics
    u1test = (uu1test - u_mean(1)) / u_std(1);
    u2test = (uu2test - u_mean(2)) / u_std(2);
    u3test = (uu3test - u_mean(3)) / u_std(3);

    y1test = (yy1test - y_mean(1)) / y_std(1);
    y2test = (yy2test - y_mean(2)) / y_std(2);
    y3test = (yy3test - y_mean(3)) / y_std(3);

    %% Steady-state Initialization
    fprintf('Setting up initial conditions...\n');
    
    % Original steady-state values
    yo = [14.29; 13.51; 16.06];  % Outputs at steady state
    uo = [100; 0.4; 0.2];        % Inputs at steady state

    % Normalize steady-state values using training statistics
    u1o = (uo(1) - u_mean(1)) / u_std(1);
    u2o = (uo(2) - u_mean(2)) / u_std(2);
    u3o = (uo(3) - u_mean(3)) / u_std(3);

    y1o = (yo(1) - y_mean(1)) / y_std(1);
    y2o = (yo(2) - y_mean(2)) / y_std(2);
    y3o = (yo(3) - y_mean(3)) / y_std(3);

    %% Prepare Data for Training
    fprintf('Preparing training data...\n');
    
    Ntrain = length(u1);
    Ntest = length(u1test);

    % Create lagged data for training (past values)
    % For output 1
    y1_2 = [y1o, y1o, y1(1:Ntrain-2-1)'];  % y(k-2)
    y1_1 = [y1o, y1(1:Ntrain-1-1)'];       % y(k-1)
    y1k = y1(1:Ntrain-1)';                 % y(k)
    y1plus = y1(2:Ntrain)';                % y(k+1)

    % For output 2
    y2_2 = [y2o, y2o, y2(1:Ntrain-2-1)'];
    y2_1 = [y2o, y2(1:Ntrain-1-1)'];
    y2k = y2(1:Ntrain-1)';
    y2plus = y2(2:Ntrain)';

    % For output 3
    y3_2 = [y3o, y3o, y3(1:Ntrain-2-1)'];
    y3_1 = [y3o, y3(1:Ntrain-1-1)'];
    y3k = y3(1:Ntrain-1)';
    y3plus = y3(2:Ntrain)';

    % Prepare input/output for the inverse model
    % Inputs: future outputs and past outputs
    X_inv = [y1plus; y2plus; y3plus; y1k; y2k; y3k; y1_1; y2_1; y3_1; y1_2; y2_2; y3_2];
    
    % Targets: current inputs
    T_inv = [u1(1:Ntrain-1)'; u2(1:Ntrain-1)'; u3(1:Ntrain-1)'];

    %% Set Up Training Parameters
    fprintf('Setting up training parameters...\n');
    
    options = struct();
    options.maxEpochs = 500;          % Maximum training iterations
    options.miniBatchSize = 32;       % Data samples per update
    options.learningRate = 0.001;     % How fast to learn
    options.lambda = 0.01;            % Stability penalty weight
    options.gradClipThreshold = 1.0;  % Prevent exploding gradients
    
    num_hidden_units = 40;            % Number of LSTM cells

    %% Initialize the LSTM Network
    fprintf('Initializing LSTM network...\n');
    net = initializeMIMOLSTM(size(X_inv,1), num_hidden_units, size(T_inv,1));

    %% Training Setup
    num_samples = size(X_inv, 2);
    num_batches = ceil(num_samples / options.miniBatchSize);

    % History tracking
    train_loss_history = zeros(1, options.maxEpochs);
    test_loss_history = zeros(1, options.maxEpochs);
    stability_history = false(1, options.maxEpochs);
    
    % Performance metrics
    fit_history = zeros(3, options.maxEpochs);
    r2_history = zeros(3, options.maxEpochs);
    mae_history = zeros(3, options.maxEpochs);
    rmse_history = zeros(3, options.maxEpochs);

    input_scale = max(u_std); % For stability constraint
    learning_rate = options.learningRate;

    %% Prepare Test Data for Evaluation
    fprintf('Preparing test data...\n');
    [Xtest_inv, Ttest_inv] = prepareTestData(u1test, u2test, u3test, y1test, y2test, y3test, ...
                                            u1o, u2o, u3o, y1o, y2o, y3o, Ntest);

    %% Training Loop
    fprintf('Starting training...\n');
    fprintf('Epoch | Train Loss | Test Loss | FIT 1-3 | R² 1-3 | Stable\n');
    fprintf('----------------------------------------------------------\n');
    
    for epoch = 1:options.maxEpochs
        % Shuffle data each epoch to learn better
        idx = randperm(num_samples);
        X_inv = X_inv(:, idx);
        T_inv = T_inv(:, idx);
        
        epoch_loss = 0;
        
        % Process data in batches
        for batch = 1:num_batches
            % Get a batch of data
            start_idx = (batch-1)*options.miniBatchSize + 1;
            end_idx = min(batch*options.miniBatchSize, num_samples);
            
            X_batch = X_inv(:, start_idx:end_idx);
            T_batch = T_inv(:, start_idx:end_idx);
            
            % Train on this batch
            [loss, grads, states] = lstmForwardBackward(net, X_batch, T_batch, input_scale, options.lambda);
            
            % Prevent gradient explosion
            fields = fieldnames(grads);
            for k = 1:numel(fields)
                field = fields{k};
                grad_norm = norm(grads.(field)(:));
                if grad_norm > options.gradClipThreshold
                    grads.(field) = grads.(field) * (options.gradClipThreshold/grad_norm);
                end
            end
            
            % Update weights
            net = updateWeightsWithStability(net, grads, learning_rate, input_scale);
            
            % Accumulate loss
            epoch_loss = epoch_loss + loss * (end_idx - start_idx + 1) / num_samples;
        end
        
        % Check stability
        isStable = checkStability(net, input_scale);
        stability_history(epoch) = isStable;
        
        % Store training loss
        train_loss_history(epoch) = epoch_loss;
        
        % Test the model
        pred_u_scaled = predictStableLSTM(net, Xtest_inv);
        
        % Calculate performance metrics
        [pred_u1, pred_u2, pred_u3, actual_u1, actual_u2, actual_u3] = ...
            unscalePredictions(pred_u_scaled, Ttest_inv, u_mean, u_std);
        
        % FIXED: Correct syntax for computeMetrics calls
        actual_data = [actual_u1; actual_u2; actual_u3];
        pred_data = [pred_u1; pred_u2; pred_u3];
        
        for i = 1:3
            % Extract the i-th row and transpose to column vectors
            actual_i = actual_data(i, :)';
            pred_i = pred_data(i, :)';
            
            % Now call computeMetrics correctly
            metrics = computeMetrics(actual_i, pred_i);
            fit_history(i, epoch) = metrics.FIT;
            r2_history(i, epoch) = metrics.R2;
            mae_history(i, epoch) = metrics.MAE;
            rmse_history(i, epoch) = metrics.RMSE;
        end
        
        % Store test loss
        test_loss_history(epoch) = mean(mean((pred_u_scaled - Ttest_inv).^2));
        
        % Display progress every 10 epochs
        if mod(epoch, 10) == 0 || epoch == 1
            fprintf('%5d | %10.4f | %9.4f | ', epoch, epoch_loss, test_loss_history(epoch));
            fprintf('%.1f/%.1f/%.1f | ', fit_history(1, epoch), fit_history(2, epoch), fit_history(3, epoch));
            fprintf('%.3f/%.3f/%.3f | %d\n', r2_history(1, epoch), r2_history(2, epoch), r2_history(3, epoch), isStable);
        end
        
        % Simple early stopping
        if epoch > 100 && abs(train_loss_history(epoch)-train_loss_history(epoch-20)) < 1e-5
            fprintf('Early stopping at epoch %d\n', epoch);
            break;
        end
    end

    %% Final Evaluation
    fprintf('Final evaluation...\n');
    
    pred_u_scaled = predictStableLSTM(net, Xtest_inv);
    [pred_u1, pred_u2, pred_u3, actual_u1, actual_u2, actual_u3] = ...
        unscalePredictions(pred_u_scaled, Ttest_inv, u_mean, u_std);

    % Compute final metrics
    metrics_test = cell(1, 3);
    actual_data = [actual_u1; actual_u2; actual_u3];
    pred_data = [pred_u1; pred_u2; pred_u3];
    
    for i = 1:3
        actual_i = actual_data(i, :)';
        pred_i = pred_data(i, :)';
        metrics_test{i} = computeMetrics(actual_i, pred_i);
    end

    %% Plot Results
    fprintf('Creating plots...\n');
    
    t = test.testing.time(1:length(pred_u1));

    % Prediction vs Actual
    figure('Name', 'Inverse Model Predictions', 'Position', [100, 100, 800, 600]);
    subplot(3,1,1);
    plot(t, pred_u1, 'k-', t, actual_u1, ':r', 'LineWidth', 1.5);
    ylabel('u1'); legend('Predicted', 'Actual', 'Location', 'best'); 
    title('Inverse Model Predictions'); grid on;

    subplot(3,1,2);
    plot(t, pred_u2, 'k-', t, actual_u2, ':r', 'LineWidth', 1.5);
    ylabel('u2'); legend('Predicted', 'Actual', 'Location', 'best'); grid on;

    subplot(3,1,3);
    plot(t, pred_u3, 'k-', t, actual_u3, ':r', 'LineWidth', 1.5);
    ylabel('u3'); xlabel('Time (s)'); 
    legend('Predicted', 'Actual', 'Location', 'best'); grid on;

    % Training Progress
    figure('Name', 'Training Progress', 'Position', [200, 200, 800, 600]);
    subplot(2,1,1);
    plot(1:epoch, train_loss_history(1:epoch), 'b-', 'LineWidth', 1.5); hold on;
    plot(1:epoch, test_loss_history(1:epoch), 'r-', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('Loss (MSE)'); title('Training Progress');
    legend('Train Loss', 'Test Loss', 'Location', 'best'); grid on;

    subplot(2,1,2);
    stairs(1:epoch, stability_history(1:epoch), 'k-', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('Stable (1/0)'); 
    title('Stability Over Time'); grid on;
    ylim([-0.1 1.1]);

    %% Save the Model
    fprintf('Saving model...\n');
    
    % Extract weights for analysis
    Wu1 = [net.Wi; net.Wf; net.Wc; net.Wo];
    WR1 = [net.Ui; net.Uf; net.Uc; net.Uo];
    b1 = [net.bi; net.bf; net.bc; net.bo];
    Wy = net.Wy;
    by = net.by;

    save('inverse_model_iss_enhanced.mat', 'net', 'u_mean', 'u_std', 'y_mean', 'y_std', ...
         'metrics_test', 'train_loss_history', 'test_loss_history', 'stability_history', ...
         'fit_history', 'r2_history', 'mae_history', 'rmse_history', '-v7.3');

    %% Final Stability Check
    isStable = checkStability(net, input_scale);
    if isStable
        fprintf('✓ Inverse model is δISS stable!\n');
    else
        fprintf('✗ Inverse model is not δISS stable.\n');
    end

    fprintf('Training completed successfully!\n');
    fprintf('Model saved as: inverse_model_iss_enhanced.mat\n');
end

%% Helper Functions

function [Xtest_inv, Ttest_inv] = prepareTestData(u1test, u2test, u3test, y1test, y2test, y3test, ...
                                                 u1o, u2o, u3o, y1o, y2o, y3o, Ntest)
    % Prepare test data in the same format as training data
    
    % For output 1
    y1_2test = [y1o, y1o, y1test(1:Ntest-2-1)'];
    y1_1test = [y1o, y1test(1:Ntest-1-1)'];
    y1k_test = y1test(1:Ntest-1)';
    y1plus_test = y1test(2:Ntest)';

    % For output 2
    y2_2test = [y2o, y2o, y2test(1:Ntest-2-1)'];
    y2_1test = [y2o, y2test(1:Ntest-1-1)'];
    y2k_test = y2test(1:Ntest-1)';
    y2plus_test = y2test(2:Ntest)';

    % For output 3
    y3_2test = [y3o, y3o, y3test(1:Ntest-2-1)'];
    y3_1test = [y3o, y3test(1:Ntest-1-1)'];
    y3k_test = y3test(1:Ntest-1)';
    y3plus_test = y3test(2:Ntest)';

    % Create input matrix
    Xtest_inv = [y1plus_test; y2plus_test; y3plus_test; y1k_test; y2k_test; y3k_test; ...
                 y1_1test; y2_1test; y3_1test; y1_2test; y2_2test; y3_2test];
    
    % Create target matrix
    Ttest_inv = [u1test(1:Ntest-1)'; u2test(1:Ntest-1)'; u3test(1:Ntest-1)'];
end

function [pred_u1, pred_u2, pred_u3, actual_u1, actual_u2, actual_u3] = ...
    unscalePredictions(pred_u_scaled, Ttest_inv, u_mean, u_std)
    % Convert normalized predictions back to original scale
    
    pred_u1 = pred_u_scaled(1,:) * u_std(1) + u_mean(1);
    pred_u2 = pred_u_scaled(2,:) * u_std(2) + u_mean(2);
    pred_u3 = pred_u_scaled(3,:) * u_std(3) + u_mean(3);

    actual_u1 = Ttest_inv(1,:) * u_std(1) + u_mean(1);
    actual_u2 = Ttest_inv(2,:) * u_std(2) + u_mean(2);
    actual_u3 = Ttest_inv(3,:) * u_std(3) + u_mean(3);
end

function metrics = computeMetrics(y_true, y_pred)
    % Calculate various performance metrics
    
    y_true = y_true(:);
    y_pred = y_pred(:);
    
    % Remove any NaN values
    valid_idx = ~isnan(y_true) & ~isnan(y_pred);
    y_true = y_true(valid_idx);
    y_pred = y_pred(valid_idx);
    
    residuals = y_true - y_pred;
    y_avg = mean(y_true);
    
    % FIT Index (0-100%, higher is better)
    numerator = norm(y_true - y_pred);
    denominator = norm(y_true - y_avg);
    if denominator > 0
        metrics.FIT = 100 * (1 - numerator/denominator);
    else
        metrics.FIT = NaN;
    end
    
    % R² (0-1, higher is better)
    SS_res = sum(residuals.^2);
    SS_tot = sum((y_true - y_avg).^2);
    if SS_tot > 0
        metrics.R2 = 1 - SS_res/SS_tot;
    else
        metrics.R2 = NaN;
    end
    
    % MAE (Mean Absolute Error, lower is better)
    metrics.MAE = mean(abs(residuals));
    
    % RMSE (Root Mean Square Error, lower is better)
    metrics.RMSE = sqrt(mean(residuals.^2));
end

function net = initializeMIMOLSTM(input_size, hidden_units, output_size)
    % Initialize LSTM network weights
    
    net = struct();
    scale = sqrt(1/(input_size + hidden_units));
    
    % Input weights
    net.Wf = randn(hidden_units, input_size) * scale; % Forget gate
    net.Wi = randn(hidden_units, input_size) * scale; % Input gate
    net.Wc = randn(hidden_units, input_size) * scale; % Cell state
    net.Wo = randn(hidden_units, input_size) * scale; % Output gate
    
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

function [loss, grads, states] = lstmForwardBackward(net, X, Y, input_scale, lambda)
    % Forward and backward pass through LSTM
    
    T = size(X, 2); % Number of time steps
    n = size(net.Wf, 1); % Number of hidden units
    
    % Initialize states
    h = zeros(n, T); % Hidden states
    c = zeros(n, T); % Cell states
    f = zeros(n, T); % Forget gate
    i = zeros(n, T); % Input gate
    o = zeros(n, T); % Output gate
    c_tilde = zeros(n, T); % Candidate cell state
    
    % Forward pass through time
    for t = 1:T
        if t == 1
            h_prev = zeros(n, 1);
            c_prev = zeros(n, 1);
        else
            h_prev = h(:, t-1);
            c_prev = c(:, t-1);
        end
        
        % LSTM gates calculations
        f(:, t) = sigmoid(net.Wf * X(:, t) + net.Uf * h_prev + net.bf);
        i(:, t) = sigmoid(net.Wi * X(:, t) + net.Ui * h_prev + net.bi);
        o(:, t) = sigmoid(net.Wo * X(:, t) + net.Uo * h_prev + net.bo);
        c_tilde(:, t) = tanh(net.Wc * X(:, t) + net.Uc * h_prev + net.bc);
        
        % Update cell state
        c(:, t) = f(:, t) .* c_prev + i(:, t) .* c_tilde(:, t);
        
        % Update hidden state
        h(:, t) = o(:, t) .* tanh(c(:, t));
    end
    
    % Calculate output
    y_pred = net.Wy * h + net.by;
    
    % Calculate loss (mean squared error)
    mse_loss = mean(sum((y_pred - Y).^2, 1));
    
    % Add stability constraint
    [iss_loss, iss_grad] = issConstraint(net, input_scale);
    loss = mse_loss + lambda * iss_loss;
    
    % Backward pass (gradient calculation)
    grads = struct();
    dy = 2 * (y_pred - Y) / size(X, 2);
    grads.Wy = dy * h';
    grads.by = sum(dy, 2);
    
    % Initialize gradients for next time step
    dh_next = zeros(n, 1);
    dc_next = zeros(n, 1);
    
    % Initialize weight gradients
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
        
        % Output gate gradient
        do = dh .* tanh(c(:, t));
        d_o = do .* o(:, t) .* (1 - o(:, t));
        
        % Cell state gradient
        dc = dh .* o(:, t) .* (1 - tanh(c(:, t)).^2) + dc_next;
        
        % Forget gate gradient
        if t > 1
            df = dc .* c(:, t-1);
        else
            df = dc .* zeros(size(c(:, 1)));
        end
        d_f = df .* f(:, t) .* (1 - f(:, t));
        
        % Input gate gradient
        di = dc .* c_tilde(:, t);
        d_i = di .* i(:, t) .* (1 - i(:, t));
        
        % Candidate cell state gradient
        dc_tilde = dc .* i(:, t);
        d_c_tilde = dc_tilde .* (1 - c_tilde(:, t).^2);
        
        % Update weight gradients
        grads.Wf = grads.Wf + d_f * X(:, t)';
        grads.Wi = grads.Wi + d_i * X(:, t)';
        grads.Wo = grads.Wo + d_o * X(:, t)';
        grads.Wc = grads.Wc + d_c_tilde * X(:, t)';
        
        if t > 1
            grads.Uf = grads.Uf + d_f * h(:, t-1)';
            grads.Ui = grads.Ui + d_i * h(:, t-1)';
            grads.Uo = grads.Uo + d_o * h(:, t-1)';
            grads.Uc = grads.Uc + d_c_tilde * h(:, t-1)';
        end
        
        % Update bias gradients
        grads.bf = grads.bf + d_f;
        grads.bi = grads.bi + d_i;
        grads.bo = grads.bo + d_o;
        grads.bc = grads.bc + d_c_tilde;
        
        % Prepare for next time step
        dh_next = net.Uf' * d_f + net.Ui' * d_i + net.Uo' * d_o + net.Uc' * d_c_tilde;
        if t > 1
            dc_next = f(:, t) .* dc;
        end
    end
    
    % Add stability constraint gradients
    if lambda > 0
        fields = fieldnames(iss_grad);
        for k = 1:numel(fields)
            field = fields{k};
            if ~isempty(iss_grad.(field))
                grads.(field) = grads.(field) + lambda * iss_grad.(field);
            end
        end
    end
    
    % Store states for debugging
    states.h = h;
    states.c = c;
end

function net = updateWeightsWithStability(net, grads, lr, input_scale)
    % Update weights with gradient descent
    
    fields = fieldnames(grads);
    for k = 1:numel(fields)
        field = fields{k};
        if ~isempty(grads.(field))
            net.(field) = net.(field) - lr * grads.(field);
        end
    end
    
    % Ensure stability by scaling weights if needed
    if ~checkStability(net, input_scale)
        scale_factor = 0.9;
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

function isStable = checkStability(net, input_scale)
    % Check if the network satisfies stability conditions
    
    try
        % Calculate stability metrics for each gate
        sigma_f = sigmoid(norm([net.Wf * input_scale, net.Uf, net.bf], 'inf'));
        sigma_i = sigmoid(norm([net.Wi * input_scale, net.Ui, net.bi], 'inf'));
        sigma_o = sigmoid(norm([net.Wo * input_scale, net.Uo, net.bo], 'inf'));
        sigma_c = tanh(norm([net.Wc * input_scale, net.Uc, net.bc], 'inf'));
        
        % Handle numerical edge cases
        if (1 - sigma_f) < 1e-10
            sigma_x = 1;
        else
            sigma_x = tanh(sigma_i * sigma_c / (1 - sigma_f));
        end
        
        % Calculate stability terms
        term1 = 0.25 * norm(net.Uf, 'inf') * sigma_i * sigma_c;
        term2 = sigma_i * norm(net.Uc, 'inf');
        term3 = 0.25 * norm(net.Ui, 'inf') * sigma_c;
        
        if (1 - sigma_f) < 1e-10
            alpha = term2 + term3;
        else
            alpha = term1/(1 - sigma_f) + term2 + term3;
        end
        
        % Final stability scores
        score1 = -1 + sigma_f + alpha * sigma_o + 0.25 * sigma_x * norm(net.Uo, 'inf');
        score2 = 0.25 * sigma_f * sigma_x * norm(net.Uo, 'inf');
        
        % Check stability conditions
        isStable = (score1 < score2) && (score2 < 1);
    catch
        isStable = false;
    end
end

function y_pred = predictStableLSTM(net, X)
    % Make predictions with the trained LSTM
    
    T = size(X, 2);
    n = size(net.Wf, 1);
    
    h = zeros(n, 1);
    c = zeros(n, 1);
    y_pred = zeros(size(net.Wy,1), T);
    
    for t = 1:T
        % LSTM forward pass
        f = sigmoid(net.Wf * X(:, t) + net.Uf * h + net.bf);
        i = sigmoid(net.Wi * X(:, t) + net.Ui * h + net.bi);
        o = sigmoid(net.Wo * X(:, t) + net.Uo * h + net.bo);
        c_tilde = tanh(net.Wc * X(:, t) + net.Uc * h + net.bc);
        
        % Update states
        c = f .* c + i .* c_tilde;
        h = o .* tanh(c);
        
        % Calculate output
        y_pred(:,t) = net.Wy * h + net.by;
    end
end

function [loss, grad] = issConstraint(net, input_scale)
    % Calculate stability constraint loss
    
    try
        % Calculate stability metrics
        sigma_f = sigmoid(norm([net.Wf * input_scale, net.Uf, net.bf], 'inf'));
        sigma_i = sigmoid(norm([net.Wi * input_scale, net.Ui, net.bi], 'inf'));
        sigma_o = sigmoid(norm([net.Wo * input_scale, net.Uo, net.bo], 'inf'));
        sigma_c = tanh(norm([net.Wc * input_scale, net.Uc, net.bc], 'inf'));
        
        % Handle numerical edge cases
        if (1 - sigma_f) < 1e-10
            sigma_x = 1;
        else
            sigma_x = tanh(sigma_i * sigma_c / (1 - sigma_f));
        end
        
        % Calculate stability terms
        term1 = 0.25 * norm(net.Uf, 'inf') * sigma_i * sigma_c;
        term2 = sigma_i * norm(net.Uc, 'inf');
        term3 = 0.25 * norm(net.Ui, 'inf') * sigma_c;
        
        if (1 - sigma_f) < 1e-10
            alpha = term2 + term3;
        else
            alpha = term1/(1 - sigma_f) + term2 + term3;
        end
        
        % Final stability scores
        score1 = -1 + sigma_f + alpha * sigma_o + 0.25 * sigma_x * norm(net.Uo, 'inf');
        score2 = 0.25 * sigma_f * sigma_x * norm(net.Uo, 'inf');
        
        % Penalty for violating stability conditions
        loss = max(score1 - score2, 0) + max(score2 - 1, 0);
        grad = struct(); % Empty gradient (we use numerical gradients if needed)
    catch
        loss = 1e6; % Large penalty if calculation fails
        grad = struct();
    end
end

function y = sigmoid(x)
    % Sigmoid activation function
    y = 1 ./ (1 + exp(-x));
end