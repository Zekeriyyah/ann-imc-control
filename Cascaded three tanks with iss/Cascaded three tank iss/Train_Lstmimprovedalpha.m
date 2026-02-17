clc
close all
clear all

% Load training data
load('training_data_simple');

% Get initial operating point
[~, q3_init_ss] = get_init_op();
yss = 7;

% Prepare training data
u_train_un = train_dataset.u.signals(1).values(:,1);
y_train_un = train_dataset.x.signals(3).values(:,1);

% Scaling parameters
xmin = min(u_train_un); xmax = max(u_train_un);
ymin = min(y_train_un); ymax = max(y_train_un);

% Scale data between -1 and 1
uo = scale_input(q3_init_ss, xmin, xmax, -1, 1);
u = scale_input(u_train_un, xmin, xmax, -1, 1);
yo = scale_input(yss, ymin, ymax, -1, 1);
y = scale_input(y_train_un, ymin, ymax, -1, 1);

data_size = numel(u);
Ndata = data_size;

% Create time-lagged features
y_2 = [yo, yo, y(1:Ndata-2)'];  
y_1 = [yo, y(1:Ndata-1)'];
u_2 = [uo, uo, u(1:Ndata-2)'];  
u_1 = [uo, u(1:Ndata-1)'];

% Input and output matrices
X = [y_1; y_2; u_1; u_2];
Y = y(1:Ndata)';

% Network parameters
net_inputs = size(X,1);
net_outputs = size(Y,1);
num_hidden_units = 10;

% Prepare test data
u_test_un = test_dataset.u.signals(1).values(:,1);
y_test_un = test_dataset.x.signals(3).values(:,1);
test_data_size = numel(u_test_un);
u_test = scale_input(u_test_un, xmin, xmax, -1, 1);
y_test = scale_input(y_test_un, ymin, ymax, -1, 1);

y_2_test = [yo, yo, y_test(1:test_data_size-2)'];  
y_1_test = [yo, y_test(1:test_data_size-1)'];
u_2_test = [uo, uo, u_test(1:test_data_size-2)'];  
u_1_test = [uo, u_test(1:test_data_size-1)'];

test_data_u = [y_1_test; y_2_test; u_1_test; u_2_test];
test_data_y = y_test(1:end)';

time = train_dataset.u.time';
time2 = test_dataset.u.time';

%% Train Stable LSTM Network with Improved δISS
% Parameters for stable training
umax = 1; % Normalized maximum input
options = struct();
options.maxEpochs = 2000;
options.miniBatchSize = 32;
options.learningRate = 0.01;
options.lambda = 0.1; % Penalty weight for δISS violation

% Train with stability enforcement
[pH_net_stable, stability_info] = trainStableLSTM(X, Y, num_hidden_units, umax, options);

% Save the network
save('improvedalphapH_net_simple.mat', 'pH_net_stable', 'xmin', 'xmax', 'ymin', 'ymax'); 

%% Make Predictions and Evaluate
% Training predictions
train_pred = predictStableLSTM(pH_net_stable, X);
train_pred_unscaled = ymin + (train_pred - (-1)) * (ymax - ymin)/2;
train_mse = mean((train_pred_unscaled - y_train_un(1:Ndata)).^2);

% Test predictions
test_pred_scaled = predictStableLSTM(pH_net_stable, test_data_u);
test_pred = ymin + (test_pred_scaled - (-1)) * (ymax - ymin)/2;
test_mse = mean((test_pred - y_test_un).^2);

disp(['Training MSE: ', num2str(train_mse)]);
disp(['Test MSE: ', num2str(test_mse)]);

% Plot results
figure;
plot(time2, test_pred, 'k-', 'LineWidth', 1.4);
hold on;
plot(time2, y_test_un, 'r--', 'LineWidth', 1.4);
xlabel('Time (s)');
ylabel('pH');
grid on;
legend('Predicted', 'Actual');
title('Test Data Prediction');

%% Stability Verification
if stability_info.isStable
    disp('Network is δISS stable!');
else
    disp('Network is not δISS stable - consider increasing training iterations or adjusting lambda');
end

% save("pH_net_simple", "pH_net_simple")
% Load your trained network
load('improvedalphapH_net_simple.mat'); % Contains pH_net_stable (or pH_net_simple)

% Verify what's in your workspace
whos

% After loading pH_net_stable
if exist('pH_net_stable','var')
    net = pH_net_stable;
    
    % Extract weights from your custom structure
    Wu1 = [net.Wi; net.Wf; net.Wc; net.Wo];  % Combined input weights
    WR1 = [net.Ui; net.Uf; net.Uc; net.Uo];  % Combined recurrent weights
    b1 = [net.bi; net.bf; net.bc; net.bo];   % Combined biases
    
    % Output weights
    Wy = net.Wy;
    by = net.by;
    
    % Verify dimensions
    disp(['Wu1 dimensions: ', mat2str(size(Wu1))]);
    disp(['WR1 dimensions: ', mat2str(size(WR1))]);
    disp(['b1 dimensions: ', mat2str(size(b1))]);
    disp(['Wy dimensions: ', mat2str(size(Wy))]);
    
    % Save extracted weights
    save('improvedalphaisslstm_pH_data.mat', 'Wu1', 'WR1', 'b1', 'Wy', 'by', '-v7.3');
else
    error('pH_net_stable not found in workspace');
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

load('improvedalphaisslstm_pH_data.mat')

num_hidden_units=10;

disp(['Wu1 already exists with size: ', mat2str(size(Wu1))])



%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Define the model weights and biases for each LSTM layer
% First LSTM Layer
Wi1 = Wu1(1:num_hidden_units,:);  % Forget gate input weights (layer 1)
Ui1 = WR1(1:num_hidden_units,:);  % Forget gate recurrent weights (layer 1)
bi1 = b1(1:num_hidden_units,:);  % Forget gate biases (layer 1)

Wf1 = Wu1(num_hidden_units+1:2*num_hidden_units,:);  % Input gate input weights (layer 1)
Uf1 = WR1(num_hidden_units+1:2*num_hidden_units,:);  % Input gate recurrent weights (layer 1)
bf1 = b1(num_hidden_units+1:2*num_hidden_units,:);  % Input gate biases (layer 1)

Wc1 = Wu1(2*num_hidden_units+1:3*num_hidden_units,:);  % Output gate input weights (layer 1)
Uc1 = WR1(2*num_hidden_units+1:3*num_hidden_units,:);  % Output gate recurrent weights (layer 1)
bc1 = b1(2*num_hidden_units+1:3*num_hidden_units,:);  % Output gate biases (layer 1)

Wo1 = Wu1(3*num_hidden_units+1:4*num_hidden_units,:);  % Cell state input weights (layer 1)
Uo1 = WR1(3*num_hidden_units+1:4*num_hidden_units,:);  % Cell state recurrent weights (layer 1)
bo1 = b1(3*num_hidden_units+1:4*num_hidden_units,:);  % Cell state biases (layer 1)


%% Helper Functions
function scaled = scale_input(x, xmin, xmax, ymin, ymax)
    scaled = ymin + (ymax-ymin)*(x-xmin)/(xmax-xmin);
end

function [net, info] = trainStableLSTM(X, Y, num_hidden_units, umax, options)
    % Initialize network
    net = struct();
    net.Wf = randn(num_hidden_units, size(X,1)) * 0.01;
    net.Wi = randn(num_hidden_units, size(X,1)) * 0.01;
    net.Wc = randn(num_hidden_units, size(X,1)) * 0.01;
    net.Wo = randn(num_hidden_units, size(X,1)) * 0.01;
    
    net.Uf = randn(num_hidden_units, num_hidden_units) * 0.01;
    net.Ui = randn(num_hidden_units, num_hidden_units) * 0.01;
    net.Uc = randn(num_hidden_units, num_hidden_units) * 0.01;
    net.Uo = randn(num_hidden_units, num_hidden_units) * 0.01;
    
    net.bf = zeros(num_hidden_units, 1);
    net.bi = zeros(num_hidden_units, 1);
    net.bc = zeros(num_hidden_units, 1);
    net.bo = zeros(num_hidden_units, 1);
    
    net.Wy = randn(1, num_hidden_units) * 0.01;
    net.by = 0;
    
    % Training loop
    num_samples = size(X, 2);
    num_batches = ceil(num_samples / options.miniBatchSize);
    
    for epoch = 1:options.maxEpochs
        % Shuffle data
        idx = randperm(num_samples);
        X_shuffled = X(:, idx);
        Y_shuffled = Y(:, idx);
        
        epoch_loss = 0;
        
        for batch = 1:num_batches
            % Get batch
            start_idx = (batch-1)*options.miniBatchSize + 1;
            end_idx = min(batch*options.miniBatchSize, num_samples);
            
            X_batch = X_shuffled(:, start_idx:end_idx);
            Y_batch = Y_shuffled(:, start_idx:end_idx);
            
            % Forward pass with backpropagation
            [loss, grads, states] = lstmForwardBackward(net, X_batch, Y_batch, umax, options.lambda);
            epoch_loss = epoch_loss + loss * (end_idx - start_idx + 1) / num_samples;
            
            % Update weights with stability projection
            net = updateWeightsWithStability(net, grads, options.learningRate, umax);
        end
        
        % Check stability
        isStable = checkStability(net, umax);
        
        % Display progress
        fprintf('Epoch %d/%d - Loss: %.4f - Stable: %d\n', ...
                epoch, options.maxEpochs, epoch_loss, isStable);
        
        % Early stopping if stable
        if isStable && epoch > 5000
            break;
        end
    end
    
    info.isStable = checkStability(net, umax);
    info.finalLoss = epoch_loss;
end

function [loss, grads, states] = lstmForwardBackward(net, X, Y, umax, lambda)
    % Forward pass
    T = size(X, 2);
    n = size(net.Wf, 1);
    
    % Initialize states
    h = zeros(n, T);
    c = zeros(n, T);
    f = zeros(n, T);
    i = zeros(n, T);
    o = zeros(n, T);
    c_tilde = zeros(n, T);
    h_prev = zeros(n, 1);
    c_prev = zeros(n, 1);
    
    % Store inputs and states for backprop
    states.X_inputs = cell(1, T);
    states.h_prev_states = cell(1, T);
    
    % Forward pass through time
    for t = 1:T
        states.X_inputs{t} = X(:, t);
        states.h_prev_states{t} = h_prev;
        
        % LSTM gates
        f(:, t) = sigmoid(net.Wf * X(:, t) + net.Uf * h_prev + net.bf);
        i(:, t) = sigmoid(net.Wi * X(:, t) + net.Ui * h_prev + net.bi);
        o(:, t) = sigmoid(net.Wo * X(:, t) + net.Uo * h_prev + net.bo);
        c_tilde(:, t) = tanh(net.Wc * X(:, t) + net.Uc * h_prev + net.bc);
        
        % Cell state
        c(:, t) = f(:, t) .* c_prev + i(:, t) .* c_tilde(:, t);
        
        % Hidden state
        h(:, t) = o(:, t) .* tanh(c(:, t));
        
        % Update previous states
        h_prev = h(:, t);
        c_prev = c(:, t);
    end
    
    % Output
    y_pred = net.Wy * h + net.by;
    
    % MSE loss
    mse_loss = mean(sum((y_pred - Y).^2, 1));
    
    % Store states
    states.h = h;
    states.c = c;
    states.f = f;
    states.i = i;
    states.o = o;
    states.c_tilde = c_tilde;
    
    % δISS constraint loss
    [iss_loss, iss_grad] = issConstraint(net, umax);
    
    % Total loss
    loss = mse_loss + lambda * iss_loss;
    
    % Backward pass for MSE loss
    grads = backpropagate(net, X, Y, states);
    
    % Add δISS constraint gradients
    fields = fieldnames(iss_grad);
    for k = 1:numel(fields)
        field = fields{k};
        if isfield(grads, field)
            grads.(field) = grads.(field) + lambda * iss_grad.(field);
        end
    end
end

function grads = backpropagate(net, X, Y, states)
    T = size(X, 2);
    n = size(net.Wf, 1);
    
    % Initialize gradients
    grads = struct();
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
    
    % Initialize next delta states
    delta_h_next = zeros(n, 1);
    delta_c_next = zeros(n, 1);
    
    % Backward pass through time
    for t = T:-1:1
        % Output layer gradient (FIXED DIMENSION)
        output_error = (net.Wy * states.h(:,t) + net.by - Y(t));
        dy = 2 * output_error / T;
        
        % Hidden state gradient
        delta_h = net.Wy' * dy + delta_h_next;
        
        % Output gate gradient
        delta_o = delta_h .* tanh(states.c(:,t)) .* dsigmoid(states.o(:,t));
        
        % Cell state gradient
        tanh_c = tanh(states.c(:,t));
        delta_c = delta_h .* states.o(:,t) .* (1 - tanh_c.^2) + delta_c_next;
        
        % Candidate cell state gradient
        delta_c_tilde = delta_c .* states.i(:,t) .* (1 - states.c_tilde(:,t).^2);
        
        % Input gate gradient
        delta_i = delta_c .* states.c_tilde(:,t) .* dsigmoid(states.i(:,t));
        
        % Forget gate gradient
        delta_f = delta_c .* states.h_prev_states{t} .* dsigmoid(states.f(:,t));
        
        % Update gradients for weights and biases (FIXED DIMENSIONS)
        grads.Wf = grads.Wf + delta_f * states.X_inputs{t}';
        grads.Wi = grads.Wi + delta_i * states.X_inputs{t}';
        grads.Wc = grads.Wc + delta_c_tilde * states.X_inputs{t}';
        grads.Wo = grads.Wo + delta_o * states.X_inputs{t}';
        
        grads.Uf = grads.Uf + delta_f * states.h_prev_states{t}';
        grads.Ui = grads.Ui + delta_i * states.h_prev_states{t}';
        grads.Uc = grads.Uc + delta_c_tilde * states.h_prev_states{t}';
        grads.Uo = grads.Uo + delta_o * states.h_prev_states{t}';
        
        grads.bf = grads.bf + delta_f;
        grads.bi = grads.bi + delta_i;
        grads.bc = grads.bc + delta_c_tilde;
        grads.bo = grads.bo + delta_o;
        
        % Update gradients for output layer (FIXED)
        grads.Wy = grads.Wy + dy * states.h(:,t)';
        grads.by = grads.by + dy;
        
        % Prepare for next time step
        delta_h_next = net.Uf' * delta_f + net.Ui' * delta_i + ...
                      net.Uc' * delta_c_tilde + net.Uo' * delta_o;
        delta_c_next = states.f(:,t) .* delta_c;
    end
end

%% Updated issConstraint Function (No Recursion)
function [loss, grad] = issConstraint(net, umax)
    % Calculate constraint loss without recursion
    loss = constraintLoss(net, umax);
    
    % Initialize gradients
    grad = struct();
    fields = {'Wf', 'Wi', 'Wc', 'Wo', 'Uf', 'Ui', 'Uc', 'Uo', 'bf', 'bi', 'bc', 'bo'};
    for k = 1:length(fields)
        grad.(fields{k}) = zeros(size(net.(fields{k})));
    end
    
    % Only compute gradients if constraint is violated
    if loss > 0
        epsilon = 1e-5;
        for k = 1:length(fields)
            param = fields{k};
            original_value = net.(param);
            grad_param = zeros(size(original_value));
            
            for idx = 1:numel(original_value)
                % Positive perturbation
                net.(param)(idx) = original_value(idx) + epsilon;
                loss_plus = constraintLoss(net, umax);
                
                % Negative perturbation
                net.(param)(idx) = original_value(idx) - epsilon;
                loss_minus = constraintLoss(net, umax);
                
                % Central difference
                grad_param(idx) = (loss_plus - loss_minus) / (2 * epsilon);
                
                % Reset parameter
                net.(param) = original_value;
            end
            grad.(param) = grad_param;
        end
    end
end

%% New constraintLoss Function
function loss = constraintLoss(net, umax)
    % Calculate δISS condition without gradient computation
    [sigma_f, sigma_i, sigma_o, sigma_c] = compute_sigma_bounds(net, umax);
    sigma_x = tanh(sigma_i * sigma_c / (1 - sigma_f));
    
    % Compute alpha
    J_f = norm(net.Uf, 2);
    J_i = norm(net.Ui, 2);
    J_c = norm(net.Uc, 2);
    alpha = J_f * (sigma_i * sigma_c) / (1 - sigma_f) + ...
            sigma_i * J_c + ...
            J_i * sigma_c;
    
    % Stability conditions
    score1 = -1 + sigma_f + alpha * sigma_o + 0.25 * sigma_x * norm(net.Uo, 2);
    score2 = 0.25 * sigma_f * sigma_x * norm(net.Uo, 2);
    
    % Penalize violations
    loss = max(score1 - score2, 0) + max(score2 - 1, 0);
end

function [sigma_f, sigma_i, sigma_o, sigma_c] = compute_sigma_bounds(net, umax)
    % Input bound (max of input and hidden state bounds)
    input_bound = max(umax, 1);
    
    % Compute gate bounds using infinity norm
    sigma_f = sigmoid(norm([net.Wf, net.Uf], inf) * input_bound + norm(net.bf, inf));
    sigma_i = sigmoid(norm([net.Wi, net.Ui], inf) * input_bound + norm(net.bi, inf));
    sigma_o = sigmoid(norm([net.Wo, net.Uo], inf) * input_bound + norm(net.bo, inf));
    sigma_c = tanh(norm([net.Wc, net.Uc], inf) * input_bound + norm(net.bc, inf));
end

function net = updateWeightsWithStability(net, grads, lr, umax)
    % Update weights with gradient descent
    fields = fieldnames(grads);
    for k = 1:numel(fields)
        field = fields{k};
        if isfield(net, field)
            net.(field) = net.(field) - lr * grads.(field);
        end
    end
    
    % Project weights to satisfy δISS constraints if needed
    [sigma_f, ~, ~, ~] = compute_sigma_bounds(net, umax);
    if sigma_f >= 1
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

function isStable = checkStability(net, umax)
    % Check δISS condition
    [sigma_f, sigma_i, sigma_o, sigma_c] = compute_sigma_bounds(net, umax);
    sigma_x = tanh(sigma_i * sigma_c / (1 - sigma_f));
    
    J_f = norm(net.Uf, 2);
    J_i = norm(net.Ui, 2);
    J_c = norm(net.Uc, 2);
    alpha = J_f * (sigma_i * sigma_c) / (1 - sigma_f) + ...
            sigma_i * J_c + ...
            J_i * sigma_c;
    
    score1 = -1 + sigma_f + alpha * sigma_o + 0.25 * sigma_x * norm(net.Uo, 2);
    score2 = 0.25 * sigma_f * sigma_x * norm(net.Uo, 2);
    
    isStable = (score1 < score2) && (score2 < 1);
end

function y_pred = predictStableLSTM(net, X)
    % Forward pass for prediction
    T = size(X, 2);
    n = size(net.Wf, 1);
    h = zeros(n, T);
    c = zeros(n, T);
    h_prev = zeros(n, 1);
    c_prev = zeros(n, 1);
    
    for t = 1:T
        % LSTM gates
        f = sigmoid(net.Wf * X(:, t) + net.Uf * h_prev + net.bf);
        i = sigmoid(net.Wi * X(:, t) + net.Ui * h_prev + net.bi);
        o = sigmoid(net.Wo * X(:, t) + net.Uo * h_prev + net.bo);
        c_tilde = tanh(net.Wc * X(:, t) + net.Uc * h_prev + net.bc);
        
        % Cell state
        c(:, t) = f .* c_prev + i .* c_tilde;
        
        % Hidden state
        h(:, t) = o .* tanh(c(:, t));
        
        % Update previous states
        h_prev = h(:, t);
        c_prev = c(:, t);
    end
    
    % Output
    y_pred = net.Wy * h + net.by;
end

function y = sigmoid(x)
    y = 1 ./ (1 + exp(-x));
end

function dy = dsigmoid(x)
    y = sigmoid(x);
    dy = y .* (1 - y);
end
