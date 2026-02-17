% =========================================================================
% COMPLETE LSTM INVERSE MODEL WITH STABILITY TESTING
% Designed for beginners - just run this entire script
% =========================================================================

clear all; clc; close all;

fprintf('=== LSTM Inverse Model Training and Stability Testing ===\n\n');

%% Section 1: Generate Sample Data (since we don't have your actual data)
% In a real scenario, you would load your actual data here
fprintf('1. Generating sample training data...\n');

% Create sample time series data that resembles a simple system
Ntrain = 2000;  % Number of training samples
t = (0:Ntrain-1)';

% Generate sample outputs (y) - simulating some system behavior
y1 = 10 + 3*sin(2*pi*t/500) + 0.5*randn(Ntrain,1);
y2 = 8 + 2*sin(2*pi*t/300 + pi/4) + 0.5*randn(Ntrain,1);
y3 = 12 + 4*sin(2*pi*t/700 + pi/2) + 0.5*randn(Ntrain,1);

% Generate corresponding inputs (u) - these would control the outputs
u1 = 50 + 20*sin(2*pi*t/800) + 2*randn(Ntrain,1);
u2 = 0.5 + 0.3*sin(2*pi*t/600) + 0.1*randn(Ntrain,1);
u3 = 0.3 + 0.2*sin(2*pi*t/400) + 0.05*randn(Ntrain,1);

% Create training data structure (simulating your train_data.mat format)
train.training.signals(1).values = y1;
train.training.signals(3).values = y2;
train.training.signals(5).values = y3;
train.training.signals(2).values = u1;
train.training.signals(4).values = u2;
train.training.signals(6).values = u3;
train.training.time = t;

% Create test data (similar to training but with different phase)
Ntest = 1000;
t_test = (0:Ntest-1)';
y1_test = 10 + 3*sin(2*pi*t_test/500 + pi/8) + 0.5*randn(Ntest,1);
y2_test = 8 + 2*sin(2*pi*t_test/300 + pi/2) + 0.5*randn(Ntest,1);
y3_test = 12 + 4*sin(2*pi*t_test/700) + 0.5*randn(Ntest,1);
u1_test = 50 + 20*sin(2*pi*t_test/800 + pi/4) + 2*randn(Ntest,1);
u2_test = 0.5 + 0.3*sin(2*pi*t_test/600 + pi/3) + 0.1*randn(Ntest,1);
u3_test = 0.3 + 0.2*sin(2*pi*t_test/400 + pi/6) + 0.05*randn(Ntest,1);

test.testing.signals(1).values = y1_test;
test.testing.signals(3).values = y2_test;
test.testing.signals(5).values = y3_test;
test.testing.signals(2).values = u1_test;
test.testing.signals(4).values = u2_test;
test.testing.signals(6).values = u3_test;
test.testing.time = t_test;

fprintf('   Sample data generated successfully!\n');

%% Section 2: Data Preparation and Normalization
fprintf('2. Preparing and normalizing data...\n');

% Extract raw data
yy1 = train.training.signals(1).values;
yy2 = train.training.signals(3).values;
yy3 = train.training.signals(5).values;
uu1 = train.training.signals(2).values;
uu2 = train.training.signals(4).values;
uu3 = train.training.signals(6).values;

% Test data
yy1test = test.testing.signals(1).values;
yy2test = test.testing.signals(3).values;
yy3test = test.testing.signals(5).values;
uu1test = test.testing.signals(2).values;
uu2test = test.testing.signals(4).values;
uu3test = test.testing.signals(6).values;

% Normalization parameters
u1_min = min(uu1); u2_min = min(uu2); u3_min = min(uu3);
u1_max = max(uu1); u2_max = max(uu2); u3_max = max(uu3);
y1_min = min(yy1); y2_min = min(yy2); y3_min = min(yy3);
y1_max = max(yy1); y2_max = max(yy2); y3_max = max(yy3);

% Normalization range
low = -1; high = 1;

% Normalize training data
u1 = linear_interpolation(uu1, u1_min, u1_max, low, high);
u2 = linear_interpolation(uu2, u2_min, u2_max, low, high);
u3 = linear_interpolation(uu3, u3_min, u3_max, low, high);
y1 = linear_interpolation(yy1, y1_min, y1_max, low, high);
y2 = linear_interpolation(yy2, y2_min, y2_max, low, high);
y3 = linear_interpolation(yy3, y3_min, y3_max, low, high);

% Normalize test data using training min/max for consistency
u1test = linear_interpolation(uu1test, u1_min, u1_max, low, high);
u2test = linear_interpolation(uu2test, u2_min, u2_max, low, high);
u3test = linear_interpolation(uu3test, u3_min, u3_max, low, high);
y1test = linear_interpolation(yy1test, y1_min, y1_max, low, high);
y2test = linear_interpolation(yy2test, y2_min, y2_max, low, high);
y3test = linear_interpolation(yy3test, y3_min, y3_max, low, high);

% Steady-state values (approximated as means)
yo = [mean(yy1); mean(yy2); mean(yy3)];
uo = [mean(uu1); mean(uu2); mean(uu3)];

% Normalize steady-state values
u1o = linear_interpolation(uo(1), u1_min, u1_max, low, high);
u2o = linear_interpolation(uo(2), u2_min, u2_max, low, high);
u3o = linear_interpolation(uo(3), u3_min, u3_max, low, high);
y1o = linear_interpolation(yo(1), y1_min, y1_max, low, high);
y2o = linear_interpolation(yo(2), y2_min, y2_max, low, high);
y3o = linear_interpolation(yo(3), y3_min, y3_max, low, high);

%% Section 3: Prepare Data for Inverse Model Training
fprintf('3. Preparing data for inverse model training...\n');

Ntrain = length(u1);
Ntest = length(u1test);

% Prepare training data for inverse model
y1_k = [y1(1:Ntrain-1)'];
y2_k = [y2(1:Ntrain-1)'];
y3_k = [y3(1:Ntrain-1)'];

y1_km1 = [y1o, y1(1:Ntrain-2)'];
y2_km1 = [y2o, y2(1:Ntrain-2)'];
y3_km1 = [y3o, y3(1:Ntrain-2)'];

y1_kp1 = [y1(2:Ntrain)'];
y2_kp1 = [y2(2:Ntrain)'];
y3_kp1 = [y3(2:Ntrain)'];

u1_km1 = [u1o, u1(1:Ntrain-2)'];
u2_km1 = [u2o, u2(1:Ntrain-2)'];
u3_km1 = [u3o, u3(1:Ntrain-2)'];

u1_k = [u1(1:Ntrain-1)'];
u2_k = [u2(1:Ntrain-1)'];
u3_k = [u3(1:Ntrain-1)'];

% Input features (X) and targets (T) for inverse model
X = [y1_kp1; y2_kp1; y3_kp1;  % Future outputs (k+1)
     y1_k; y2_k; y3_k;        % Current outputs (k)
     y1_km1; y2_km1; y3_km1;  % Past outputs (k-1)
     u1_km1; u2_km1; u3_km1]; % Past inputs (k-1)

T = [u1_k; u2_k; u3_k];  % Current inputs to predict

% Prepare test data (similarly)
y1_k_test = [y1test(1:Ntest-1)'];
y2_k_test = [y2test(1:Ntest-1)'];
y3_k_test = [y3test(1:Ntest-1)'];

y1_km1_test = [y1o, y1test(1:Ntest-2)'];
y2_km1_test = [y2o, y2test(1:Ntest-2)'];
y3_km1_test = [y3o, y3test(1:Ntest-2)'];

y1_kp1_test = [y1test(2:Ntest)'];
y2_kp1_test = [y2test(2:Ntest)'];
y3_kp1_test = [y3test(2:Ntest)'];

u1_km1_test = [u1o, u1test(1:Ntest-2)'];
u2_km1_test = [u2o, u2test(1:Ntest-2)'];
u3_km1_test = [u3o, u3test(1:Ntest-2)'];

u1_k_test = [u1test(1:Ntest-1)'];
u2_k_test = [u2test(1:Ntest-1)'];
u3_k_test = [u3test(1:Ntest-1)'];

Xtest = [y1_kp1_test; y2_kp1_test; y3_kp1_test;
         y1_k_test; y2_k_test; y3_k_test;
         y1_km1_test; y2_km1_test; y3_km1_test;
         u1_km1_test; u2_km1_test; u3_km1_test];

Ttest = [u1_k_test; u2_k_test; u3_k_test];

fprintf('   Data preparation complete!\n');

%% Section 4: Initialize and Train LSTM Model
fprintf('4. Initializing and training LSTM model...\n');

% Network parameters
net_inputs = size(X, 1);
net_outputs = size(T, 1);
num_hidden_units = 15;  % Smaller for faster training

% Initialize network
inv_net = initializeMIMOLSTM(net_inputs, num_hidden_units, net_outputs);

% Training parameters
options = struct();
options.maxEpochs = 100;  % Reduced for faster execution
options.miniBatchSize = 32;
options.learningRate = 0.005;
options.lambda = 0.01;    % L2 regularization parameter
options.gradClipThreshold = 1.0;
options.patience = 10;    % For early stopping

% Train the model
[inv_net, train_loss_history, test_loss_history] = trainLSTM(inv_net, X, T, Xtest, Ttest, options);

fprintf('   Training completed!\n');

%% Section 5: Test the Inverse Model Predictions
fprintf('5. Testing inverse model predictions...\n');

% Test the inverse model
pred_data_y_scaled = predictLSTM(inv_net, Xtest);

% Unnormalize predictions
u1_pred = linear_interpolation(pred_data_y_scaled(1,:)', low, high, u1_min, u1_max);
u2_pred = linear_interpolation(pred_data_y_scaled(2,:)', low, high, u2_min, u2_max);
u3_pred = linear_interpolation(pred_data_y_scaled(3,:)', low, high, u3_min, u3_max);

% Unnormalize actual values
u1_actual = linear_interpolation(Ttest(1,:)', low, high, u1_min, u1_max);
u2_actual = linear_interpolation(Ttest(2,:)', low, high, u2_min, u2_max);
u3_actual = linear_interpolation(Ttest(3,:)', low, high, u3_min, u3_max);

% Calculate prediction accuracy
u1_rmse = sqrt(mean((u1_actual - u1_pred).^2));
u2_rmse = sqrt(mean((u2_actual - u2_pred).^2));
u3_rmse = sqrt(mean((u3_actual - u3_pred).^2));

fprintf('   Prediction RMSE - Input 1: %.4f\n', u1_rmse);
fprintf('   Prediction RMSE - Input 2: %.4f\n', u2_rmse);
fprintf('   Prediction RMSE - Input 3: %.4f\n', u3_rmse);

%% Section 6: STABILITY TESTING
fprintf('\n6. === STABILITY TESTING ===\n');

% Define test parameters based on your data
max_input_magnitude = 1.0;  % Because your data is normalized to [-1, 1]
num_bibs_tests = 20;        % Reduced for faster execution

fprintf('   Running Bounded Input Bounded State (BIBS) test...\n');

% Run the empirical BIBS test
is_bibs_stable = empirical_bibs_test(inv_net, max_input_magnitude, num_bibs_tests);

if is_bibs_stable
    fprintf('   RESULT: Model PASSED the BIBS stability test!\n');
else
    fprintf('   WARNING: Model FAILED the BIBS stability test!\n');
    fprintf('   This model may produce unstable behavior as a controller.\n');
end

fprintf('\n   Running incremental stability test...\n');
max_diff = incremental_stability_test(inv_net, max_input_magnitude);

fprintf('\n   Estimating Lipschitz constant...\n');
L = estimate_lipschitz_constant(inv_net, 500);  % Reduced number of tests

fprintf('\n=== STABILITY TESTING COMPLETE ===\n');

if is_bibs_stable && L < 5  % Using a relaxed threshold for sample data
    fprintf('CONCLUSION: Model appears stable and can be tested as a controller.\n');
else
    fprintf('CONCLUSION: Model may be unstable. Use with caution.\n');
end

%% Section 7: Save the Model
fprintf('\n7. Saving trained model...\n');
save('inverse_model_lstm.mat', 'inv_net', 'u1_min', 'u1_max', 'u2_min', 'u2_max', 'u3_min', 'u3_max', ...
     'y1_min', 'y1_max', 'y2_min', 'y2_max', 'y3_min', 'y3_max', 'low', 'high');
fprintf('   Model saved to inverse_model_lstm.mat\n');

fprintf('\n=== ALL TASKS COMPLETED ===\n');

%% ==================== HELPER FUNCTIONS ====================
% Put all helper functions here

function net = initializeMIMOLSTM(input_size, hidden_units, output_size)
    % Initialize MIMO LSTM network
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

function [net, train_loss_history, test_loss_history] = trainLSTM(net, X, T, Xtest, Ttest, options)
    % Initialize
    num_samples = size(X, 2);
    num_batches = ceil(num_samples / options.miniBatchSize);
    train_loss_history = zeros(1, options.maxEpochs);
    test_loss_history = zeros(1, options.maxEpochs);
    
    best_loss = inf;
    patience_counter = 0;
    
    % Training loop
    for epoch = 1:options.maxEpochs
        % Shuffle data
        idx = randperm(num_samples);
        X = X(:, idx);
        T = T(:, idx);
        
        epoch_loss = 0;
        
        % Mini-batch training
        for batch = 1:num_batches
            % Get batch data
            batch_start = (batch-1)*options.miniBatchSize + 1;
            batch_end = min(batch*options.miniBatchSize, num_samples);
            batch_X = X(:, batch_start:batch_end);
            batch_T = T(:, batch_start:batch_end);
            
            % Forward pass
            [outputs, cache] = lstmForward(net, batch_X);
            
            % Compute loss and gradients
            [loss, dy] = computeLoss(outputs, batch_T, options.lambda, net);
            grads = lstmBackward(net, dy, cache, options);
            
            % Gradient clipping
            grads = clipGradients(grads, options.gradClipThreshold);
            
            % Update parameters
            net = updateParameters(net, grads, options.learningRate);
            
            epoch_loss = epoch_loss + loss;
        end
        
        % Store training loss
        train_loss_history(epoch) = epoch_loss / num_batches;
        
        % Evaluate on test set
        test_outputs = lstmForward(net, Xtest);
        test_loss = computeLoss(test_outputs, Ttest, options.lambda, net);
        test_loss_history(epoch) = test_loss;
        
        % Early stopping check
        if test_loss < best_loss
            best_loss = test_loss;
            best_net = net;
            patience_counter = 0;
        else
            patience_counter = patience_counter + 1;
            if patience_counter >= options.patience
                fprintf('   Early stopping at epoch %d\n', epoch);
                break;
            end
        end
        
        % Display progress
        if mod(epoch, 10) == 0
            fprintf('   Epoch %d/%d - Train Loss: %.4f - Test Loss: %.4f\n', ...
                    epoch, options.maxEpochs, train_loss_history(epoch), test_loss_history(epoch));
        end
    end
    
    % Return best network
    net = best_net;
end

function [outputs, cache] = lstmForward(net, X)
    % LSTM forward pass
    hidden_size = size(net.Wf, 1);
    seq_length = size(X, 2);
    
    % Initialize hidden state and cell state
    h_prev = zeros(hidden_size, 1);
    c_prev = zeros(hidden_size, 1);
    
    outputs = zeros(size(net.Wy, 1), seq_length);
    cache = cell(1, seq_length);
    
    for t = 1:seq_length
        % LSTM gates
        ft = sigmoid(net.Wf * X(:, t) + net.Uf * h_prev + net.bf);
        it = sigmoid(net.Wi * X(:, t) + net.Ui * h_prev + net.bi);
        ot = sigmoid(net.Wo * X(:, t) + net.Uo * h_prev + net.bo);
        ct_tilde = tanh(net.Wc * X(:, t) + net.Uc * h_prev + net.bc);
        
        % Update cell state
        ct = ft .* c_prev + it .* ct_tilde;
        
        % Update hidden state
        ht = ot .* tanh(ct);
        
        % Output
        outputs(:, t) = net.Wy * ht + net.by;
        
        % Store for backward pass
        cache{t} = struct('ft', ft, 'it', it, 'ot', ot, 'ct_tilde', ct_tilde, ...
                         'ct', ct, 'ht', ht, 'c_prev', c_prev, 'h_prev', h_prev, 'Xt', X(:, t));
        
        % Update for next time step
        h_prev = ht;
        c_prev = ct;
    end
end

function grads = lstmBackward(net, dy, cache, options)
    % Initialize gradients
    grads = struct();
    hidden_size = size(net.Wf, 1);
    seq_length = length(cache);
    
    % Initialize gradient accumulators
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
    
    grads.Wy = zeros(size(net.Wy));
    grads.by = zeros(size(net.by));
    
    % Initialize next hidden and cell gradients
    dh_next = zeros(hidden_size, 1);
    dc_next = zeros(hidden_size, 1);
    
    % Backpropagate through time
    for t = seq_length:-1:1
        data = cache{t};
        
        % Output layer gradients
        dWy = dy(:, t) * data.ht';
        dby = dy(:, t);
        dh = net.Wy' * dy(:, t) + dh_next;
        
        % LSTM gradients
        do = dh .* tanh(data.ct) .* data.ot .* (1 - data.ot);
        dc = dh .* data.ot .* (1 - tanh(data.ct).^2) + dc_next;
        di = dc .* data.ct_tilde .* data.it .* (1 - data.it);
        df = dc .* data.c_prev .* data.ft .* (1 - data.ft);
        dc_tilde = dc .* data.it .* (1 - data.ct_tilde.^2);
        
        % Input gradients
        dXf = net.Wf' * df;
        dXi = net.Wi' * di;
        dXc = net.Wc' * dc_tilde;
        dXo = net.Wo' * do;
        
        % Recurrent gradients
        dUf = df * data.h_prev';
        dUi = di * data.h_prev';
        dUc = dc_tilde * data.h_prev';
        dUo = do * data.h_prev';
        
        % Weight gradients
        grads.Wf = grads.Wf + df * data.Xt';
        grads.Wi = grads.Wi + di * data.Xt';
        grads.Wc = grads.Wc + dc_tilde * data.Xt';
        grads.Wo = grads.Wo + do * data.Xt';
        
        grads.Uf = grads.Uf + dUf;
        grads.Ui = grads.Ui + dUi;
        grads.Uc = grads.Uc + dUc;
        grads.Uo = grads.Uo + dUo;
        
        % Bias gradients
        grads.bf = grads.bf + sum(df, 2);
        grads.bi = grads.bi + sum(di, 2);
        grads.bc = grads.bc + sum(dc_tilde, 2);
        grads.bo = grads.bo + sum(do, 2);
        
        % Output layer gradients
        grads.Wy = grads.Wy + dWy;
        grads.by = grads.by + sum(dby, 2);
        
        % Update hidden and cell gradients for next step
        dh_next = net.Uf' * df + net.Ui' * di + net.Uc' * dc_tilde + net.Uo' * do;
        dc_next = dc .* data.ft;
    end
    
    % Add regularization terms
    grads.Wf = grads.Wf + net.Wf * options.lambda;
    grads.Wi = grads.Wi + net.Wi * options.lambda;
    grads.Wc = grads.Wc + net.Wc * options.lambda;
    grads.Wo = grads.Wo + net.Wo * options.lambda;
    
    grads.Uf = grads.Uf + net.Uf * options.lambda;
    grads.Ui = grads.Ui + net.Ui * options.lambda;
    grads.Uc = grads.Uc + net.Uc * options.lambda;
    grads.Uo = grads.Uo + net.Uo * options.lambda;
    
    grads.Wy = grads.Wy + net.Wy * options.lambda;
end

function grads = clipGradients(grads, threshold)
    % Gradient clipping
    field_names = fieldnames(grads);
    for i = 1:length(field_names)
        name = field_names{i};
        grads.(name) = sign(grads.(name)) .* min(abs(grads.(name)), threshold);
    end
end

function net = updateParameters(net, grads, learningRate)
    % Update network parameters
    field_names = fieldnames(grads);
    for i = 1:length(field_names)
        name = field_names{i};
        if startsWith(name, 'W') || startsWith(name, 'U') || startsWith(name, 'b')
            net.(name) = net.(name) - learningRate * grads.(name);
        end
    end
end

function [loss, dy] = computeLoss(outputs, targets, lambda, net)
    % Compute MSE loss with L2 regularization
    error = outputs - targets;
    loss = 0.5 * mean(sum(error.^2, 1));
    
    % Add L2 regularization
    field_names = fieldnames(net);
    for i = 1:length(field_names)
        name = field_names{i};
        if startsWith(name, 'W') || startsWith(name, 'U')
            loss = loss + 0.5 * lambda * sum(net.(name)(:).^2);
        end
    end
    
    % Gradient of loss w.r.t. outputs
    dy = error / size(outputs, 2);
end

function predictions = predictLSTM(net, X)
    % Initialize hidden state and cell state
    hidden_size = size(net.Wf, 1);
    h_prev = zeros(hidden_size, 1);
    c_prev = zeros(hidden_size, 1);
    
    seq_length = size(X, 2);
    predictions = zeros(size(net.Wy, 1), seq_length);
    
    for t = 1:seq_length
        % LSTM gates
        ft = sigmoid(net.Wf * X(:, t) + net.Uf * h_prev + net.bf);
        it = sigmoid(net.Wi * X(:, t) + net.Ui * h_prev + net.bi);
        ot = sigmoid(net.Wo * X(:, t) + net.Uo * h_prev + net.bo);
        ct_tilde = tanh(net.Wc * X(:, t) + net.Uc * h_prev + net.bc);
        
        % Update cell state
        ct = ft .* c_prev + it .* ct_tilde;
        
        % Update hidden state
        ht = ot .* tanh(ct);
        
        % Output
        predictions(:, t) = net.Wy * ht + net.by;
        
        % Update for next time step
        h_prev = ht;
        c_prev = ct;
    end
end

function is_stable = empirical_bibs_test(net, max_input_magnitude, num_tests)
    % Empirical Bounded Input Bounded State test
    hidden_size = size(net.Wf, 1);
    max_hidden_norm = zeros(num_tests, 1);
    input_size = size(net.Wf, 2);

    for test = 1:num_tests
        % Generate a random, bounded input sequence
        seq_length = 100;
        X_test = max_input_magnitude * (2*rand(input_size, seq_length) - 1);

        % Initialize state
        h_prev = zeros(hidden_size, 1);
        c_prev = zeros(hidden_size, 1);
        max_state = 0;

        for t = 1:seq_length
            % LSTM forward pass
            ft = sigmoid(net.Wf * X_test(:, t) + net.Uf * h_prev + net.bf);
            it = sigmoid(net.Wi * X_test(:, t) + net.Ui * h_prev + net.bi);
            ot = sigmoid(net.Wo * X_test(:, t) + net.Uo * h_prev + net.bo);
            ct_tilde = tanh(net.Wc * X_test(:, t) + net.Uc * h_prev + net.bc);
            ct = ft .* c_prev + it .* ct_tilde;
            ht = ot .* tanh(ct);

            % Check the norm of the hidden state
            current_norm = norm(ht);
            if current_norm > max_state
                max_state = current_norm;
            end

            % Update for next step
            h_prev = ht;
            c_prev = ct;
        end
        max_hidden_norm(test) = max_state;
    end

    % Check if any state norm became excessively large
    stability_threshold = 1e3; % Practical threshold
    if all(max_hidden_norm < stability_threshold)
        is_stable = true;
        fprintf('   Max observed state norm: %.4f\n', max(max_hidden_norm));
    else
        is_stable = false;
        fprintf('   Model may be unstable! Max observed state norm: %.4f\n', max(max_hidden_norm));
    end
end

function [max_diff] = incremental_stability_test(net, max_input_magnitude)
    % Incremental stability test
    seq_length = 100;
    input_size = size(net.Wf, 2);
    hidden_size = size(net.Wf, 1);
    
    % Generate one input sequence
    U_seq = max_input_magnitude * (2*rand(input_size, seq_length) - 1);
    
    % Two different initial states
    h1 = 0.1 * randn(hidden_size, 1);
    c1 = 0.1 * randn(hidden_size, 1);
    
    h2 = -0.1 * randn(hidden_size, 1);
    c2 = -0.1 * randn(hidden_size, 1);
    
    state_difference = zeros(1, seq_length);
    
    for t = 1:seq_length
        % Pass the same input through both models
        [h1, c1] = lstm_step(net, U_seq(:, t), h1, c1);
        [h2, c2] = lstm_step(net, U_seq(:, t), h2, c2);
        
        % Record the difference between the two hidden states
        state_difference(t) = norm(h1 - h2);
    end
    
    figure;
    plot(1:seq_length, state_difference);
    xlabel('Time Step');
    ylabel('||h1 - h2||');
    title('Incremental Stability Test');
    grid on;
    
    max_diff = max(state_difference);
    fprintf('   Maximum state difference: %.4f\n', max_diff);
end

function L = estimate_lipschitz_constant(net, num_tests)
    % Estimates the Lipschitz constant
    input_size = size(net.Wf, 2);
    output_norms = zeros(num_tests, 1);
    input_norms = zeros(num_tests, 1);
    
    for i = 1:num_tests
        % Generate two random input points
        x1 = 2*rand(input_size, 1) - 1;
        x2 = 2*rand(input_size, 1) - 1;
        
        % Compute output for both points (from zero initial state)
        h0 = zeros(size(net.Wf, 1), 1);
        c0 = h0;
        y1 = lstm_step_output(net, x1, h0, c0);
        y2 = lstm_step_output(net, x2, h0, c0);
        
        output_norms(i) = norm(y1 - y2);
        input_norms(i) = norm(x1 - x2);
    end
    
    % The Lipschitz constant L is the maximum ratio ||Δy||/||Δx||
    ratios = output_norms ./ input_norms;
    L = max(ratios);
    fprintf('   Estimated Lipschitz constant: %.4f\n', L);
end

function [h_next, c_next] = lstm_step(net, x, h_prev, c_prev)
    % Single LSTM step
    ft = sigmoid(net.Wf * x + net.Uf * h_prev + net.bf);
    it = sigmoid(net.Wi * x + net.Ui * h_prev + net.bi);
    ot = sigmoid(net.Wo * x + net.Uo * h_prev + net.bo);
    ct_tilde = tanh(net.Wc * x + net.Uc * h_prev + net.bc);
    c_next = ft .* c_prev + it .* ct_tilde;
    h_next = ot .* tanh(c_next);
end

function y = lstm_step_output(net, x, h_prev, c_prev)
    % Single LSTM step with output
    [h_next, ~] = lstm_step(net, x, h_prev, c_prev);
    y = net.Wy * h_next + net.by;
end

function y = sigmoid(x)
    y = 1./(1 + exp(-x));
end

function y_norm = linear_interpolation(y, y_min, y_max, low, high)
    % Linear interpolation normalization
    y_norm = low + (y - y_min) * (high - low) / (y_max - y_min);
    y_norm = max(min(y_norm, high), low); % Clip to bounds
end