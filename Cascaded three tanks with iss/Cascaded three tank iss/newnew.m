%clear all
%clc

load train_data
load test_data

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

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Normalization parameters
u1_min = min(uu1); u2_min = min(uu2); u3_min = min(uu3);
u1_max = max(uu1); u2_max = max(uu2); u3_max = max(uu3);

y1_min = min(yy1); y2_min = min(yy2); y3_min = min(yy3);
y1_max = max(yy1); y2_max = max(yy2); y3_max = max(yy3);

%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Normalization range
low = -1; high = 1;

% Normalize training data
u1 = linear_interpolation(uu1, u1_min, u1_max, low, high);
u2 = linear_interpolation(uu2, u2_min, u2_max, low, high);
u3 = linear_interpolation(uu3, u3_min, u3_max, low, high);

y1 = linear_interpolation(yy1, y1_min, y1_max, low, high);
y2 = linear_interpolation(yy2, y2_min, y2_max, low, high);
y3 = linear_interpolation(yy3, y3_min, y3_max, low, high);

% Normalize test data
u1test = linear_interpolation(uu1test, min(uu1test), max(uu1test), low, high);
u2test = linear_interpolation(uu2test, min(uu2test), max(uu2test), low, high);
u3test = linear_interpolation(uu3test, min(uu3test), max(uu3test), low, high);

y1test = linear_interpolation(yy1test, min(yy1test), max(yy1test), low, high);
y2test = linear_interpolation(yy2test, min(yy2test), max(yy2test), low, high);
y3test = linear_interpolation(yy3test, min(yy3test), max(yy3test), low, high);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
Ntrain = length(u1);
Ntest = length(u1test);

% Steady-state values
yo = [14.29; 13.51; 16.06];
uo = [100; 0.4; 0.2]; 

% Normalize steady-state values
u1o = linear_interpolation(uo(1), u1_min, u1_max, low, high);
u2o = linear_interpolation(uo(2), u2_min, u2_max, low, high);
u3o = linear_interpolation(uo(3), u3_min, u3_max, low, high);

y1o = linear_interpolation(yo(1), y1_min, y1_max, low, high);
y2o = linear_interpolation(yo(2), y2_min, y2_max, low, high);
y3o = linear_interpolation(yo(3), y3_min, y3_max, low, high);

%% Prepare training data for inverse model
% Current and past outputs (features)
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

%% Prepare test data for inverse model
% Current and past outputs (features)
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

%% Network parameters
net_inputs = size(X, 1);
net_outputs = size(T, 1);
num_hidden_units = 20;

%% Initialize and train inverse model LSTM
inv_net = initializeMIMOLSTM(net_inputs, num_hidden_units, net_outputs);

% Training parameters
options = struct();
options.maxEpochs = 500;
options.miniBatchSize = 64;
options.learningRate = 0.001;
options.lambda = 0.01; % Stability penalty weight
options.gradClipThreshold = 1.0;

% Train the inverse model
[inv_net, train_loss_history, test_loss_history] = trainLSTM(inv_net, X, T, Xtest, Ttest, options);

%% Test the inverse model
pred_data_y_scaled = predictStableLSTM(inv_net, Xtest);

% Unnormalize predictions
u1_pred = linear_interpolation(pred_data_y_scaled(1,:)', low, high, u1_min, u1_max);
u2_pred = linear_interpolation(pred_data_y_scaled(2,:)', low, high, u2_min, u2_max);
u3_pred = linear_interpolation(pred_data_y_scaled(3,:)', low, high, u3_min, u3_max);

% Unnormalize actual values
u1_actual = linear_interpolation(Ttest(1,:)', low, high, u1_min, u1_max);
u2_actual = linear_interpolation(Ttest(2,:)', low, high, u2_min, u2_max);
u3_actual = linear_interpolation(Ttest(3,:)', low, high, u3_min, u3_max);

%% Plot results
t = test.testing.time(1:length(u1_pred));

figure;
subplot(3,1,1);
plot(t, u1_actual, 'b-', t, u1_pred, 'r--');
legend('Actual u1', 'Predicted u1');
title('Inverse Model Performance - Input 1');

subplot(3,1,2);
plot(t, u2_actual, 'b-', t, u2_pred, 'r--');
legend('Actual u2', 'Predicted u2');
title('Inverse Model Performance - Input 2');

subplot(3,1,3);
plot(t, u3_actual, 'b-', t, u3_pred, 'r--');
legend('Actual u3', 'Predicted u3');
title('Inverse Model Performance - Input 3');

%% Save inverse model
save('inverse_model_lstm.mat', 'inv_net', 'u1_min', 'u1_max', 'u2_min', 'u2_max', 'u3_min', 'u3_max', ...
     'y1_min', 'y1_max', 'y2_min', 'y2_max', 'y3_min', 'y3_max', 'low', 'high');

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
function [net, train_loss_history, test_loss_history] = trainLSTM(net, X, T, Xtest, Ttest, options)
    % Initialize
    num_samples = size(X, 2);
    num_batches = ceil(num_samples / options.miniBatchSize);
    train_loss_history = zeros(1, options.maxEpochs);
    test_loss_history = zeros(1, options.maxEpochs);
    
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
            grads = lstmBackward(net, dy, cache);
            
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
        
        % Display progress
        fprintf('Epoch %d/%d - Train Loss: %.4f - Test Loss: %.4f\n', ...
                epoch, options.maxEpochs, train_loss_history(epoch), test_loss_history(epoch));
    end
end

function [outputs, cache] = lstmForward(net, X)
    % Implement LSTM forward pass
    % This is a simplified version - you'll need to expand it
    hidden_size = size(net.Wf, 1);
    seq_length = size(X, 2);
    batch_size = 1; % Assuming batch size of 1 for simplicity
    
    % Initialize hidden state and cell state
    h_prev = zeros(hidden_size, batch_size);
    c_prev = zeros(hidden_size, batch_size);
    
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

function grads = lstmBackward(net, dy, cache)
    % Implement LSTM backward pass
    % This needs to be properly implemented
    grads = struct();
    % Placeholder - you'll need to implement the full backpropagation through time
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

function y = sigmoid(x)
    y = 1./(1 + exp(-x));
end