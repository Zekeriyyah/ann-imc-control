% =========================================================================
% COMPLETE LSTM INVERSE MODEL WITH STABILITY TESTING
% Modified for Simulink Stateful Predict compatibility
% =========================================================================

clear all; clc; close all;

fprintf('=== LSTM Inverse Model Training and Stability Testing ===\n\n');
fprintf('Modified for Simulink Stateful Predict compatibility\n\n');

%% Section 1: Load and Prepare Your Data
fprintf('1. Loading and preparing your data...\n');

% Load data
load train_data;
load test_data;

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

Ntrain = length(u1);
Ntest = length(u1test);

% Steady-state values
yo = [14.29; 13.51; 16.06];
uo = [100; 0.4; 0.2]; 

% Normalize steady-state values using training min/max
u1o = linear_interpolation(uo(1), u1_min, u1_max, low, high);
u2o = linear_interpolation(uo(2), u2_min, u2_max, low, high);
u3o = linear_interpolation(uo(3), u3_min, u3_max, low, high);
y1o = linear_interpolation(yo(1), y1_min, y1_max, low, high);
y2o = linear_interpolation(yo(2), y2_min, y2_max, low, high);
y3o = linear_interpolation(yo(3), y3_min, y3_max, low, high);

fprintf('   Data loaded and normalized successfully!\n');
fprintf('   Training samples: %d, Test samples: %d\n', Ntrain, Ntest);

%% Section 2: Prepare Data for Inverse Model
fprintf('2. Preparing data for inverse model training...\n');

% Prepare training data for inverse model
y1_k = [y1(1:Ntrain-1)'];
y2_k = [y2(1:Ntrain-1)'];
y3_k = [y3(1:Ntrain-1)'];

y1_km1 = [y1o, y1(1:Ntrain-2)'];
y2_km1 = [y2o, y2(1:Ntrain-2)'];
y3_km1 = [y3o, y3(1:Ntrain-2)'];

y1_km2 = [y1o, y1o, y1(1:Ntrain-3)'];
y2_km2 = [y2o, y2o, y2(1:Ntrain-3)'];
y3_km2 = [y3o, y3o, y3(1:Ntrain-3)'];

% Future outputs (targets for inverse model)
y1_kp1 = [y1(2:Ntrain)'];
y2_kp1 = [y2(2:Ntrain)'];
y3_kp1 = [y3(2:Ntrain)'];

% Past inputs (features)
u1_km1 = [u1o, u1(1:Ntrain-2)'];
u2_km1 = [u2o, u2(1:Ntrain-2)'];
u3_km1 = [u3o, u3(1:Ntrain-2)'];

u1_km2 = [u1o, u1o, u1(1:Ntrain-3)'];
u2_km2 = [u2o, u2o, u2(1:Ntrain-3)'];
u3_km2 = [u3o, u3o, u3(1:Ntrain-3)'];

% Current inputs (targets for inverse model)
u1_k = [u1(1:Ntrain-1)'];
u2_k = [u2(1:Ntrain-1)'];
u3_k = [u3(1:Ntrain-1)'];

% Input features (X) and targets (T) for inverse model
X = [y1_kp1; y2_kp1; y3_kp1;  % Future outputs (k+1)
     y1_k; y2_k; y3_k;        % Current outputs (k)
     y1_km1; y2_km1; y3_km1;  % Past outputs (k-1)
     y1_km2; y2_km2; y3_km2;  % Past outputs (k-2)
     u1_km1; u2_km1; u3_km1;  % Past inputs (k-1)
     u1_km2; u2_km2; u3_km2]; % Past inputs (k-2)

T = [u1_k; u2_k; u3_k];  % Current inputs to predict

% Prepare test data for inverse model
y1_k_test = [y1test(1:Ntest-1)'];
y2_k_test = [y2test(1:Ntest-1)'];
y3_k_test = [y3test(1:Ntest-1)'];

y1_km1_test = [y1o, y1test(1:Ntest-2)'];
y2_km1_test = [y2o, y2test(1:Ntest-2)'];
y3_km1_test = [y3o, y3test(1:Ntest-2)'];

y1_km2_test = [y1o, y1o, y1test(1:Ntest-3)'];
y2_km2_test = [y2o, y2o, y2test(1:Ntest-3)'];
y3_km2_test = [y3o, y3o, y3test(1:Ntest-3)'];

% Future outputs (targets for inverse model)
y1_kp1_test = [y1test(2:Ntest)'];
y2_kp1_test = [y2test(2:Ntest)'];
y3_kp1_test = [y3test(2:Ntest)'];

% Past inputs (features)
u1_km1_test = [u1o, u1test(1:Ntest-2)'];
u2_km1_test = [u2o, u2test(1:Ntest-2)'];
u3_km1_test = [u3o, u3test(1:Ntest-2)'];

u1_km2_test = [u1o, u1o, u1test(1:Ntest-3)'];
u2_km2_test = [u2o, u2o, u2test(1:Ntest-3)'];
u3_km2_test = [u3o, u3o, u3test(1:Ntest-3)'];

% Current inputs (targets for inverse model)
u1_k_test = [u1test(1:Ntest-1)'];
u2_k_test = [u2test(1:Ntest-1)'];
u3_k_test = [u3test(1:Ntest-1)'];

% Test input features (Xtest) and targets (Ttest)
Xtest = [y1_kp1_test; y2_kp1_test; y3_kp1_test;  % Future outputs (k+1)
         y1_k_test; y2_k_test; y3_k_test;        % Current outputs (k)
         y1_km1_test; y2_km1_test; y3_km1_test;  % Past outputs (k-1)
         y1_km2_test; y2_km2_test; y3_km2_test;  % Past outputs (k-2)
         u1_km1_test; u2_km1_test; u3_km1_test;  % Past inputs (k-1)
         u1_km2_test; u2_km2_test; u3_km2_test]; % Past inputs (k-2)

Ttest = [u1_k_test; u2_k_test; u3_k_test];  % Current inputs to predict

fprintf('   Data preparation complete!\n');
fprintf('   Input feature size: %d, Output size: %d\n', size(X, 1), size(T, 1));

%% Section 3: Initialize and Train LSTM Model
fprintf('3. Initializing and training LSTM model...\n');

% Network parameters
net_inputs = size(X, 1);
net_outputs = size(T, 1);
num_hidden_units = 20;

% Initialize network
inv_net = initializeMIMOLSTM(net_inputs, num_hidden_units, net_outputs);

% Training parameters
options = struct();
options.maxEpochs = 500;
options.miniBatchSize = 64;
options.learningRate = 0.001;
options.lambda = 0.01;    % L2 regularization parameter
options.gradClipThreshold = 1.0;
options.patience = 20;    % For early stopping

% Train the model
[inv_net, train_loss_history, test_loss_history] = trainLSTM(inv_net, X, T, Xtest, Ttest, options);

% Plot training progress
figure;
plot(1:length(train_loss_history), train_loss_history, 'b-', 'LineWidth', 1.5);
hold on;
plot(1:length(test_loss_history), test_loss_history, 'r-', 'LineWidth', 1.5);
xlabel('Epoch');
ylabel('Loss');
title('Training Progress');
legend('Training Loss', 'Test Loss');
grid on;

fprintf('   Training completed!\n');

%% Section 4: Test the Inverse Model Predictions
fprintf('4. Testing inverse model predictions...\n');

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

% Plot predictions vs actual
t_test = 1:length(u1_pred);
figure;
subplot(3,1,1);
plot(t_test, u1_actual, 'b-', t_test, u1_pred, 'r--', 'LineWidth', 1.5);
legend('Actual', 'Predicted');
title('Input 1 Prediction');
ylabel('Value');
grid on;

subplot(3,1,2);
plot(t_test, u2_actual, 'b-', t_test, u2_pred, 'r--', 'LineWidth', 1.5);
legend('Actual', 'Predicted');
title('Input 2 Prediction');
ylabel('Value');
grid on;

subplot(3,1,3);
plot(t_test, u3_actual, 'b-', t_test, u3_pred, 'r--', 'LineWidth', 1.5);
legend('Actual', 'Predicted');
title('Input 3 Prediction');
ylabel('Value');
xlabel('Time Step');
grid on;

%% Section 5: STABILITY TESTING
fprintf('\n5. === STABILITY TESTING ===\n');

% Define test parameters based on your data
max_input_magnitude = 1.0;  % Because your data is normalized to [-1, 1]
num_bibs_tests = 30;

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
L = estimate_lipschitz_constant(inv_net, 1000);

fprintf('\n=== STABILITY TESTING COMPLETE ===\n');

if is_bibs_stable && L < 10  % Using a practical threshold
    fprintf('CONCLUSION: Model appears stable and can be tested as a controller.\n');
else
    fprintf('CONCLUSION: Model may be unstable. Use with caution.\n');
    fprintf('Consider retraining with stronger regularization or stability constraints.\n');
end

%% Section 6: Convert and Save the Model for Simulink
fprintf('\n6. Converting and saving trained model for Simulink...\n');

%% Section 6: Convert and Save the Model for Simulink
fprintf('\n6. Converting and saving trained model for Simulink...\n');

% Convert custom LSTM to a format compatible with Simulink
try
    simulink_net = convertToSimulinkCompatible(inv_net, size(X, 1), size(T, 1));
    
    % Save only the network for Simulink compatibility
    save('inverse_model_lstm_trained.mat', 'simulink_net');
    
    % Save normalization parameters separately
    save('normalization_params.mat', 'u1_min', 'u1_max', 'u2_min', 'u2_max', 'u3_min', 'u3_max', ...
         'y1_min', 'y1_max', 'y2_min', 'y2_max', 'y3_min', 'y3_max', 'low', 'high', ...
         'train_loss_history', 'test_loss_history');
    
    fprintf('   Model saved to inverse_model_lstm_trained.mat for Simulink\n');
    fprintf('   Normalization parameters saved to normalization_params.mat\n');
    
    % Test the converted network
    fprintf('   Testing converted network...\n');
    
    % Prepare input in correct format for Simulink (sequence input)
    test_input = Xtest(:,1);  % Get first test sample
    test_input_dl = dlarray(test_input, 'CT');  % Format as Channels × Time
    
    test_output = predict(simulink_net, test_input_dl);
    fprintf('   Converted network test prediction: [%.4f, %.4f, %.4f]\n', test_output);
    
catch ME
    fprintf('Error during conversion: %s\n', ME.message);
    fprintf('Consider using dlnetwork format instead :cite[1]\n');
    
    % Fallback: Save custom network structure and use MATLAB Function block
    save('inverse_model_custom.mat', 'inv_net');
    fprintf('   Custom network saved to inverse_model_custom.mat\n');
    fprintf('   You can use a MATLAB Function block with predictLSTM function\n');
end

fprintf('\n=== ALL TASKS COMPLETED ===\n');%% ==================== HELPER FUNCTIONS ====================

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
    % After training, extract the weights
fprintf('Extracting trained weights...\n');

% Display the weights (you'll copy these into the initializeNetwork function)
fprintf('net.Wf = \n'); disp(inv_net.Wf);
fprintf('net.Wi = \n'); disp(inv_net.Wi);
fprintf('net.Wc = \n'); disp(inv_net.Wc);
fprintf('net.Wo = \n'); disp(inv_net.Wo);

fprintf('net.Uf = \n'); disp(inv_net.Uf);
fprintf('net.Ui = \n'); disp(inv_net.Ui);
fprintf('net.Uc = \n'); disp(inv_net.Uc);
fprintf('net.Uo = \n'); disp(inv_net.Uo);

fprintf('net.bf = \n'); disp(inv_net.bf);
fprintf('net.bi = \n'); disp(inv_net.bi);
fprintf('net.bc = \n'); disp(inv_net.bc);
fprintf('net.bo = \n'); disp(inv_net.bo);

fprintf('net.Wy = \n'); disp(inv_net.Wy);
fprintf('net.by = \n'); disp(inv_net.by);

% Also update the normalization parameters with your actual values
fprintf('Update these normalization parameters:\n');
fprintf('u1_min = %.6f; u1_max = %.6f;\n', u1_min, u1_max);
fprintf('u2_min = %.6f; u2_max = %.6f;\n', u2_min, u2_max);
fprintf('u3_min = %.6f; u3_max = %.6f;\n', u3_min, u3_max);
fprintf('y1_min = %.6f; y1_max = %.6f;\n', y1_min, y1_max);
fprintf('y2_min = %.6f; y2_max = %.6f;\n', y2_min, y2_max);
fprintf('y3_min = %.6f; y3_max = %.6f;\n', y3_min, y3_max);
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
        X_shuffled = X(:, idx);
        T_shuffled = T(:, idx);
        
        epoch_loss = 0;
        
        % Mini-batch training
        for batch = 1:num_batches
            % Get batch data
            batch_start = (batch-1)*options.miniBatchSize + 1;
            batch_end = min(batch*options.miniBatchSize, num_samples);
            batch_X = X_shuffled(:, batch_start:batch_end);
            batch_T = T_shuffled(:, batch_start:batch_end);
            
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
    % Trim the loss history arrays
    train_loss_history = train_loss_history(1:epoch);
    test_loss_history = test_loss_history(1:epoch);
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

function simulink_net = convertToSimulinkCompatible(net, input_size, output_size)
    % Create a dlnetwork for better Simulink compatibility :cite[1]
    
    hidden_units = size(net.Wf, 1);
    
    % Create layers
    layers = [
        sequenceInputLayer(input_size, 'Name', 'input')
        lstmLayer(hidden_units, 'Name', 'lstm')
        fullyConnectedLayer(output_size, 'Name', 'fc')
        regressionLayer('Name', 'output')
    ];
    
    % Create and assemble network
    simulink_net = assembleNetwork(layers);
    
    % Extract the internal layers to set weights
    lstmLayerObj = simulink_net.Layers(2);
    fcLayerObj = simulink_net.Layers(3);
    
    % Set LSTM weights (combine gate weights)
    lstmLayerObj.InputWeights = [net.Wf; net.Wi; net.Wo; net.Wc];
    lstmLayerObj.RecurrentWeights = [net.Uf; net.Ui; net.Uo; net.Uc];
    lstmLayerObj.Bias = [net.bf; net.bi; net.bo; net.bc];
    
    % Set fully connected layer weights
    fcLayerObj.Weights = net.Wy;
    fcLayerObj.Bias = net.by;
    
    % Reassemble the network with updated weights
    layers = [
        sequenceInputLayer(input_size, 'Name', 'input')
        lstmLayerObj
        fcLayerObj
        regressionLayer('Name', 'output')
    ];
    
    simulink_net = assembleNetwork(layers);
    
    fprintf('   Network converted to dlnetwork format for Simulink\n');
end