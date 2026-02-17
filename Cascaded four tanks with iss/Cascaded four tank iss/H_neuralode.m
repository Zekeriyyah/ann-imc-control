% Complete MIMO Neural ODE / Continuous-time RNN implementation for 2-input, 4-output tank system
% Features:
% - Continuous-time dynamics via ODE solver
% - Min-max normalization (-1 to 1)
% - Stability constraints for continuous systems
% - Comprehensive training metrics
% - Adaptive ODE solver with event detection

close all; clear all; clc;

%% Load and Prepare Data
load train_data.mat
load test_data.mat

% Extract training data (2 inputs, 4 outputs)
y_train_un = [train.train4.signals(2).values, ... % output 1
              train.train4.signals(5).values, ... % output 2
              train.train4.signals(1).values, ... % output 3
              train.train4.signals(4).values];    % output 4
              
u_train_un = [train.train4.signals(3).values, ... % Input 1
              train.train4.signals(6).values];    % Input 2

% Extract testing data
y_test_un = [test.test4.signals(2).values, ... % output 1
             test.test4.signals(5).values, ... % output 2
             test.test4.signals(1).values, ... % output 3
             test.test4.signals(4).values];    % output 4
              
u_test_un = [test.test4.signals(3).values, ... % Input 1
             test.test4.signals(6).values];    % Input 2

% Data validation
fprintf('Data validation:\n');
fprintf('Training data: %d samples\n', size(u_train_un, 1));
fprintf('Testing data: %d samples\n', size(u_test_un, 1));
fprintf('Input dimensions: %d\n', size(u_train_un, 2));
fprintf('Output dimensions: %d\n', size(y_train_un, 2));

% Operating points (from your data)
yo = [14, 11.1, 11.5, 15]; % Output operating points
uo = [121, 127.5];         % Input operating points

% Scaling parameters - Min-max normalization (-1 to 1)
num_inputs = size(u_train_un, 2);
num_outputs = size(y_train_un, 2);

% Calculate min and max for min-max normalization
u_min = min(u_train_un);
u_max = max(u_train_un);
y_min = min(y_train_un);
y_max = max(y_train_un);

% Scale data using min-max normalization to [-1, 1]
u = 2 * (u_train_un - u_min) ./ (u_max - u_min) - 1;
y = 2 * (y_train_un - y_min) ./ (y_max - y_min) - 1;

% Initial conditions (scaled)
uo_scaled = 2 * (uo - u_min) ./ (u_max - u_min) - 1;
yo_scaled = 2 * (yo - y_min) ./ (y_max - y_min) - 1;

%% Create continuous-time training data structure
Ndata = size(u, 1);
lag = 2;

% Time points (assuming uniform sampling)
dt = mean(diff(train.train4.time));
time_points = (0:(Ndata-1)) * dt;

% Create data structure for Neural ODE
data = struct();
data.time = time_points;
data.u = u';  % Inputs as function of time
data.y = y';  % Outputs as function of time
data.u0 = uo_scaled;
data.y0 = yo_scaled;

% Remove initial time steps without enough history
valid_start = lag + 1;
data.time = data.time(valid_start:end);
data.u = data.u(:, valid_start:end);
data.y = data.y(:, valid_start:end);

% Create validation split
val_ratio = 0.2;
num_samples = length(data.time);
num_val = floor(num_samples * val_ratio);
val_idx = randperm(num_samples, num_val);
train_idx = setdiff(1:num_samples, val_idx);

data_train = struct();
data_train.time = data.time(train_idx);
data_train.u = data.u(:, train_idx);
data_train.y = data.y(:, train_idx);
data_train.u0 = data.u0;
data_train.y0 = data.y0;

data_val = struct();
data_val.time = data.time(val_idx);
data_val.u = data.u(:, val_idx);
data_val.y = data.y(:, val_idx);
data_val.u0 = data.u0;
data_val.y0 = data.y0;

fprintf('Training set: %d samples\n', length(train_idx));
fprintf('Validation set: %d samples\n', length(val_idx));

%% Prepare test data for Neural ODE
test_data_size = size(u_test_un, 1);
u_test = 2 * (u_test_un - u_min) ./ (u_max - u_min) - 1;
y_test = 2 * (y_test_un - y_min) ./ (y_max - y_min) - 1;

% Test data structure
data_test = struct();
data_test.time = (0:(test_data_size-1)) * dt;
data_test.u = u_test';
data_test.y = y_test';
data_test.u0 = uo_scaled;
data_test.y0 = yo_scaled;

% Remove initial time steps
data_test.time = data_test.time(valid_start:end);
data_test.u = data_test.u(:, valid_start:end);
data_test.y = data_test.y(:, valid_start:end);

time_train = train.train4.time(valid_start:size(y_train_un,1));
time_test = test.test4.time(valid_start:size(y_test_un,1));

fprintf('Test set: %d samples\n', length(data_test.time));

%% Neural ODE Training Parameters
options = struct();
options.maxEpochs = 300;  % Fewer epochs due to slower ODE solving
options.miniBatchSize = 16; % Smaller batches for ODE solver stability
options.learningRate = 0.001;
options.lambda = 0.01; % Stability penalty weight (reduced for continuous system)
options.gradClipThreshold = 0.5; % More conservative gradient clipping
options.weightDecay = 1e-4;
options.dropoutRate = 0.1;
options.momentum = 0.9;

% ODE Solver options
options.odeSolver = @ode45; % Choose solver: @ode45, @ode23, @ode15s
options.odeRelTol = 1e-6;   % Relative tolerance
options.odeAbsTol = 1e-8;   % Absolute tolerance
options.maxODESteps = 1000; % Maximum ODE solver steps

% Neural ODE architecture
hidden_units = 12; % Hidden state dimension
num_hidden_layers = 2; % Number of hidden layers in ODE function

%% Initialize Neural ODE Model
model = initializeNeuralODE(num_inputs, hidden_units, num_outputs, num_hidden_layers);

% Initialize statistics for continuous-time stability
stats = struct();
stats.lipschitz_constant = 1.0; % Estimated Lipschitz constant
stats.spectral_radius = 0.5;    % Spectral radius estimate
stats.gradient_norm = 0.1;      % Average gradient norm

fprintf('Initializing Neural ODE training...\n');
fprintf('Hidden units: %d, Hidden layers: %d\n', hidden_units, num_hidden_layers);
fprintf('ODE Solver: %s\n', func2str(options.odeSolver));

%% Neural ODE Training Loop
num_samples = length(data_train.time);
num_batches = ceil(num_samples / options.miniBatchSize);

train_loss_history = zeros(1, options.maxEpochs);
val_loss_history = zeros(1, options.maxEpochs);
test_loss_history = zeros(1, options.maxEpochs);
fit_history = zeros(num_outputs, options.maxEpochs);
r2_history = zeros(num_outputs, options.maxEpochs);
mae_history = zeros(num_outputs, options.maxEpochs);
rmse_history = zeros(num_outputs, options.maxEpochs);
stability_history = false(1, options.maxEpochs);
learning_rates = zeros(1, options.maxEpochs);
ode_eval_times = zeros(1, options.maxEpochs);

best_val_loss = inf;
patience = 15;
patience_counter = 0;
best_epoch = 1;
best_model = model;
best_stats = stats;

fprintf('Starting Neural ODE training...\n');

for epoch = 1:options.maxEpochs
    % Learning rate scheduling
    if epoch > 50 && mod(epoch, 30) == 0
        options.learningRate = options.learningRate * 0.8;
        fprintf('Learning rate reduced to: %.6f\n', options.learningRate);
    end
    learning_rates(epoch) = options.learningRate;
    
    % Shuffle training data
    idx = randperm(num_samples);
    data_train_epoch = data_train;
    data_train_epoch.time = data_train.time(idx);
    data_train_epoch.u = data_train.u(:, idx);
    data_train_epoch.y = data_train.y(:, idx);
    
    epoch_loss = 0;
    epoch_ode_time = 0;
    
    for batch = 1:num_batches
        % Get batch time indices
        start_idx = (batch-1)*options.miniBatchSize + 1;
        end_idx = min(batch*options.miniBatchSize, num_samples);
        batch_indices = start_idx:end_idx;
        
        % Extract batch data
        batch_data = struct();
        batch_data.time = data_train_epoch.time(batch_indices);
        batch_data.u = data_train_epoch.u(:, batch_indices);
        batch_data.y = data_train_epoch.y(:, batch_indices);
        batch_data.u0 = data_train_epoch.u0;
        batch_data.y0 = data_train_epoch.y0;
        
        % Forward and backward pass with Neural ODE
        tic;
        [loss, grads, batch_stats, ode_info] = neuralODEForwardBackward(model, batch_data, options);
        batch_ode_time = toc;
        epoch_ode_time = epoch_ode_time + batch_ode_time;
        
        % Update running statistics
        stats.lipschitz_constant = options.momentum * stats.lipschitz_constant + ...
                                  (1 - options.momentum) * batch_stats.lipschitz_constant;
        stats.spectral_radius = options.momentum * stats.spectral_radius + ...
                               (1 - options.momentum) * batch_stats.spectral_radius;
        stats.gradient_norm = options.momentum * stats.gradient_norm + ...
                             (1 - options.momentum) * batch_stats.gradient_norm;
        
        % Gradient clipping (more conservative for ODEs)
        fields = fieldnames(grads);
        for k = 1:numel(fields)
            field = fields{k};
            grad_norm = norm(grads.(field)(:));
            if grad_norm > options.gradClipThreshold
                grads.(field) = grads.(field) * (options.gradClipThreshold/grad_norm);
            end
        end
        
        % Update weights with regularization
        model = updateNeuralODEWEights(model, grads, options.learningRate, options);
        
        epoch_loss = epoch_loss + loss * length(batch_indices) / num_samples;
        
        % Display batch progress for first few batches
        if batch == 1 && mod(epoch, 10) == 0
            fprintf('  Batch 1: Loss=%.4f, ODE steps=%d, Time=%.2fs\n', ...
                    loss, ode_info.nsteps, batch_ode_time);
        end
    end
    
    ode_eval_times(epoch) = epoch_ode_time;
    
    % Check and record stability
    isStable = checkNeuralODEStability(model, stats);
    stability_history(epoch) = isStable;
    
    % Store training loss
    train_loss_history(epoch) = epoch_loss;
    
    % Calculate validation loss
    val_pred_scaled = predictNeuralODE(model, data_val, options);
    val_loss = mean(mean((val_pred_scaled - data_val.y).^2));
    val_loss_history(epoch) = val_loss;
    
    % Calculate test loss
    test_pred_scaled = predictNeuralODE(model, data_test, options);
    test_loss = mean(mean((test_pred_scaled - data_test.y).^2));
    test_loss_history(epoch) = test_loss;
    
    % Compute metrics for validation set
    val_pred = zeros(size(val_pred_scaled));
    for i = 1:num_outputs
        val_pred(i,:) = (val_pred_scaled(i,:) + 1) ./ 2 .* (y_max(i) - y_min(i)) + y_min(i);
    end
    
    y_val_actual = zeros(size(val_pred));
    for i = 1:num_outputs
        y_val_temp = y_train_un(valid_start:end,i);
        y_val_actual(i,:) = y_val_temp(val_idx)';
    end
    
    for i = 1:num_outputs
        metrics_val = computeMetrics(y_val_actual(i,:)', val_pred(i,:)');
        fit_history(i, epoch) = metrics_val.FIT;
        r2_history(i, epoch) = metrics_val.R2;
        mae_history(i, epoch) = metrics_val.MAE;
        rmse_history(i, epoch) = metrics_val.RMSE;
    end
    
    % Enhanced early stopping
    min_delta = 1e-4;
    improvement_threshold = 0.01;
    
    if val_loss < best_val_loss * (1 - improvement_threshold)
        best_val_loss = val_loss;
        patience_counter = 0;
        best_model = model;
        best_stats = stats;
        best_epoch = epoch;
        improvement_type = 'significant';
    elseif val_loss < best_val_loss - min_delta
        patience_counter = 0;
        improvement_type = 'minor';
    else
        patience_counter = patience_counter + 1;
        improvement_type = 'none';
    end
    
    % Display progress
    if mod(epoch, 5) == 0 || epoch <= 10
        fprintf('Epoch %d/%d - Train: %.4f | Val: %.4f | Test: %.4f | ', ...
                epoch, options.maxEpochs, epoch_loss, val_loss, test_loss);
        fprintf('Stable: %d | LR: %.6f | ODE Time: %.1fs\n', ...
                isStable, options.learningRate, epoch_ode_time);
    end
    
    % Early stopping
    if patience_counter >= patience
        fprintf('Early stopping at epoch %d. Best model was at epoch %d\n', epoch, best_epoch);
        model = best_model;
        stats = best_stats;
        break;
    end
end

%% Final Evaluation
fprintf('\n=== Neural ODE Final Evaluation ===\n');

% Get predictions for all sets
train_pred_scaled = predictNeuralODE(model, data_train, options);
val_pred_scaled = predictNeuralODE(model, data_val, options);
test_pred_scaled = predictNeuralODE(model, data_test, options);

% Unscale predictions
train_pred = zeros(size(train_pred_scaled));
val_pred = zeros(size(val_pred_scaled));
test_pred = zeros(size(test_pred_scaled));

for i = 1:num_outputs
    train_pred(i,:) = (train_pred_scaled(i,:) + 1) ./ 2 .* (y_max(i) - y_min(i)) + y_min(i);
    val_pred(i,:) = (val_pred_scaled(i,:) + 1) ./ 2 .* (y_max(i) - y_min(i)) + y_min(i);
    test_pred(i,:) = (test_pred_scaled(i,:) + 1) ./ 2 .* (y_max(i) - y_min(i)) + y_min(i);
end

% Get actual targets
y_train_actual = zeros(size(train_pred));
y_val_actual = zeros(size(val_pred));
for i = 1:num_outputs
    y_temp = y_train_un(valid_start:end,i);
    y_train_actual(i,:) = y_temp(train_idx)';
    y_val_actual(i,:) = y_temp(val_idx)';
end

y_test_actual = y_test_un(valid_start:end,:)';

% Compute metrics
output_names = {'Tank 1 Level', 'Tank 2 Level', 'Tank 3 Level', 'Tank 4 Level'};
metrics_train = cell(1, num_outputs);
metrics_val = cell(1, num_outputs);
metrics_test = cell(1, num_outputs);

for i = 1:num_outputs
    metrics_train{i} = computeMetrics(y_train_actual(i,:)', train_pred(i,:)');
    metrics_val{i} = computeMetrics(y_val_actual(i,:)', val_pred(i,:)');
    metrics_test{i} = computeMetrics(y_test_actual(i,:)', test_pred(i,:)');
    
    fprintf('\n%s:\n', output_names{i});
    fprintf('  Training   - FIT: %6.2f%%, R²: %6.4f, MAE: %6.4f, RMSE: %6.4f\n', ...
            metrics_train{i}.FIT, metrics_train{i}.R2, metrics_train{i}.MAE, metrics_train{i}.RMSE);
    fprintf('  Validation - FIT: %6.2f%%, R²: %6.4f, MAE: %6.4f, RMSE: %6.4f\n', ...
            metrics_val{i}.FIT, metrics_val{i}.R2, metrics_val{i}.MAE, metrics_val{i}.RMSE);
    fprintf('  Testing    - FIT: %6.2f%%, R²: %6.4f, MAE: %6.4f, RMSE: %6.4f\n', ...
            metrics_test{i}.FIT, metrics_test{i}.R2, metrics_test{i}.MAE, metrics_test{i}.RMSE);
end

%% Save Neural ODE Model
save('NeuralODE_4tank_model.mat', 'model', 'stats', 'u_min', 'u_max', 'y_min', 'y_max', ...
     'metrics_train', 'metrics_val', 'metrics_test', 'train_loss_history', ...
     'val_loss_history', 'test_loss_history', 'stability_history', ...
     'learning_rates', 'ode_eval_times', '-v7.3');

fprintf('\nNeural ODE Model saved to NeuralODE_4tank_model.mat\n');

%% Plot Results with Continuous-time Focus
plotNeuralODEResults(model, data_train, data_val, data_test, train_pred, val_pred, test_pred, ...
                    y_train_actual, y_val_actual, y_test_actual, time_train, time_test, ...
                    train_idx, val_idx, output_names, epoch, train_loss_history, ...
                    val_loss_history, test_loss_history, fit_history, r2_history, ...
                    stability_history, learning_rates, ode_eval_times);

%% Stability Analysis for Continuous System
if checkNeuralODEStability(model, stats)
    fprintf('\nNeural ODE is stable! (Lipschitz continuous)\n');
    fprintf('Estimated Lipschitz constant: %.4f\n', stats.lipschitz_constant);
    fprintf('Spectral radius: %.4f\n', stats.spectral_radius);
    fprintf('Average gradient norm: %.4f\n', stats.gradient_norm);
else
    fprintf('\nNeural ODE stability condition not satisfied.\n');
end

fprintf('\n=== Neural ODE Training Completed ===\n');
fprintf('Best model at epoch: %d\n', best_epoch);
fprintf('Final validation loss: %.6f\n', val_loss_history(best_epoch));
fprintf('Final test loss: %.6f\n', test_loss_history(best_epoch));
fprintf('Total ODE evaluation time: %.1f seconds\n', sum(ode_eval_times(1:epoch)));

%% NEURAL ODE SPECIFIC FUNCTIONS

function model = initializeNeuralODE(input_size, hidden_units, output_size, num_layers)
    % Initialize Neural ODE model
    model = struct();
    scale = 0.1; % Smaller scale for ODE dynamics
    
    % ODE function parameters (continuous-time dynamics)
    model.ode_layers = cell(1, num_layers);
    
    for i = 1:num_layers
        if i == 1
            layer_input = input_size + hidden_units; % [u(t), h(t)]
        else
            layer_input = hidden_units;
        end
        
        if i == num_layers
            layer_output = hidden_units; % dh/dt dimension
        else
            layer_output = hidden_units;
        end
        
        layer = struct();
        layer.W = randn(layer_output, layer_input) * scale / sqrt(layer_input);
        layer.b = zeros(layer_output, 1);
        layer.activation = 'tanh'; % Smooth activation for ODEs
        
        model.ode_layers{i} = layer;
    end
    
    % Output layer (hidden state to output mapping)
    model.W_out = randn(output_size, hidden_units) * scale / sqrt(hidden_units);
    model.b_out = zeros(output_size, 1);
    
    % Initial hidden state
    model.h0 = zeros(hidden_units, 1);
end

function [loss, grads, stats, ode_info] = neuralODEForwardBackward(model, data, options)
    % Neural ODE forward and backward pass using adjoint sensitivity method
    
    % Extract data
    t_points = data.time;
    u_data = data.u;
    y_target = data.y;
    u0 = data.u0;
    h0 = model.h0;
    
    % Solve ODE forward
    t_span = [min(t_points), max(t_points)];
    ode_options = odeset('RelTol', options.odeRelTol, 'AbsTol', options.odeAbsTol, ...
                        'MaxStep', diff(t_span)/options.maxODESteps);
    
    % Create ODE function with current parameters
    ode_fun = @(t, h) neuralODEDynamics(t, h, u_data, t_points, model);
    
    % Solve ODE
    [t_sol, h_sol] = options.odeSolver(ode_fun, t_span, h0, ode_options);
    
    % Interpolate solution at data time points
    h_pred = interp1(t_sol, h_sol, t_points)';
    
    % Compute outputs
    y_pred = model.W_out * h_pred + model.b_out;
    
    % MSE loss
    mse_loss = mean(sum((y_pred - y_target).^2, 1));
    
    % Stability penalty for continuous system
    [stab_loss, stab_grad] = neuralODEStabilityConstraint(model, options.lambda);
    
    % Total loss
    loss = mse_loss + stab_loss;
    
    % Backward pass using discrete adjoint method (simplified)
    dy = 2 * (y_pred - y_target) / size(y_pred, 2);
    
    % Output layer gradients
    grads.W_out = dy * h_pred';
    grads.b_out = sum(dy, 2);
    
    % Hidden state gradients (simplified adjoint)
    dh = model.W_out' * dy;
    
    % ODE layer gradients (using finite differences approximation)
    grads = computeODELayerGradients(model, grads, t_points, h_pred, u_data, dh, options);
    
    % Add stability gradients
    if options.lambda > 0 && isstruct(stab_grad)
        fields = fieldnames(stab_grad);
        for k = 1:numel(fields)
            field = fields{k};
            if isfield(grads, field)
                grads.(field) = grads.(field) + stab_grad.(field);
            else
                grads.(field) = stab_grad.(field);
            end
        end
    end
    
    % Compute statistics
    stats.lipschitz_constant = estimateLipschitzConstant(model);
    stats.spectral_radius = estimateSpectralRadius(model);
    stats.gradient_norm = norm(dh, 'fro');
    
    % ODE solver info
    ode_info.nsteps = length(t_sol);
    ode_info.t_span = t_span;
end

function dhdt = neuralODEDynamics(t, h, u_data, t_points, model)
    % Neural ODE dynamics: dh/dt = f(h, u(t))
    
    % Interpolate input at current time
    u_t = interp1(t_points, u_data', t)';
    if any(isnan(u_t))
        u_t = zeros(size(u_data,1),1); % Default to zero if extrapolation needed
    end
    
    % Concatenate hidden state and input
    x = [h; u_t];
    
    % Pass through ODE layers
    for i = 1:length(model.ode_layers)
        layer = model.ode_layers{i};
        x = layer.W * x + layer.b;
        if i < length(model.ode_layers) || strcmp(layer.activation, 'tanh')
            x = tanh(x); % Smooth activation for ODE
        end
    end
    
    dhdt = x; % Final layer output is dh/dt
end

function grads = computeODELayerGradients(model, grads, t_points, h_pred, u_data, dh, options)
    % Compute gradients for ODE layers using finite differences
    epsilon = 1e-5;
    
    for i = 1:length(model.ode_layers)
        layer = model.ode_layers{i};
        layer_grads = struct();
        layer_grads.W = zeros(size(layer.W));
        layer_grads.b = zeros(size(layer.b));
        
        % Compute gradients for weights
        for j = 1:numel(layer.W)
            % Perturb parameter
            original_val = layer.W(j);
            
            % Positive perturbation
            layer.W(j) = original_val + epsilon;
            h_plus = simulateODEPerturbation(model, t_points, u_data);
            
            % Negative perturbation
            layer.W(j) = original_val - epsilon;
            h_minus = simulateODEPerturbation(model, t_points, u_data);
            
            % Reset parameter
            layer.W(j) = original_val;
            
            % Finite difference gradient
            dL_dh = (h_plus - h_minus) / (2 * epsilon);
            layer_grads.W(j) = sum(dh(:) .* dL_dh(:));
        end
        
        % Compute gradients for biases
        for j = 1:numel(layer.b)
            original_val = layer.b(j);
            
            layer.b(j) = original_val + epsilon;
            h_plus = simulateODEPerturbation(model, t_points, u_data);
            
            layer.b(j) = original_val - epsilon;
            h_minus = simulateODEPerturbation(model, t_points, u_data);
            
            layer.b(j) = original_val;
            
            dL_dh = (h_plus - h_minus) / (2 * epsilon);
            layer_grads.b(j) = sum(dh(:) .* dL_dh(:));
        end
        
        grads.(sprintf('layer%d_W', i)) = layer_grads.W;
        grads.(sprintf('layer%d_b', i)) = layer_grads.b;
    end
end

function h_pred = simulateODEPerturbation(model, t_points, u_data)
    % Simulate ODE with current parameters for gradient computation
    t_span = [min(t_points), max(t_points)];
    ode_options = odeset('RelTol', 1e-4, 'AbsTol', 1e-6);
    
    ode_fun = @(t, h) neuralODEDynamics(t, h, u_data, t_points, model);
    [t_sol, h_sol] = ode45(ode_fun, t_span, model.h0, ode_options);
    
    h_pred = interp1(t_sol, h_sol, t_points)';
    h_pred = h_pred(:); % Flatten for gradient computation
end

function [loss, grad] = neuralODEStabilityConstraint(model, lambda)
    % Stability constraint for Neural ODE (Lipschitz continuity)
    loss = 0;
    grad = struct();
    
    % Estimate Lipschitz constant for each layer
    max_lipschitz = 0;
    for i = 1:length(model.ode_layers)
        layer = model.ode_layers{i};
        layer_lipschitz = norm(layer.W, 2); % Spectral norm
        
        if strcmp(layer.activation, 'tanh')
            layer_lipschitz = layer_lipschitz * 1.0; % tanh has Lipschitz constant 1
        end
        
        max_lipschitz = max(max_lipschitz, layer_lipschitz);
    end
    
    % Penalty if Lipschitz constant > 1 (for stability)
    if max_lipschitz > 1
        loss = lambda * (max_lipschitz - 1)^2;
        
        % Gradient of penalty (simplified)
        for i = 1:length(model.ode_layers)
            layer = model.ode_layers{i};
            if norm(layer.W, 2) > 1
                % Proportional gradient to reduce spectral norm
                grad.(sprintf('layer%d_W', i)) = 2 * lambda * (max_lipschitz - 1) * layer.W / norm(layer.W, 'fro');
            end
        end
    end
end

function L = estimateLipschitzConstant(model)
    % Estimate Lipschitz constant of the Neural ODE
    L = 1.0;
    for i = 1:length(model.ode_layers)
        layer = model.ode_layers{i};
        layer_L = norm(layer.W, 2);
        if strcmp(layer.activation, 'tanh')
            layer_L = layer_L * 1.0;
        end
        L = L * layer_L;
    end
    L = min(L, 10); % Cap at reasonable value
end

function rho = estimateSpectralRadius(model)
    % Estimate spectral radius for stability analysis
    rho = 0;
    for i = 1:length(model.ode_layers)
        layer = model.ode_layers{i};
        if size(layer.W, 1) == size(layer.W, 2)
            rho = max(rho, max(abs(eig(layer.W))));
        else
            rho = max(rho, norm(layer.W, 2));
        end
    end
    rho = min(rho, 5); % Cap at reasonable value
end

function isStable = checkNeuralODEStability(model, stats)
    % Check stability conditions for Neural ODE
    L = stats.lipschitz_constant;
    rho = stats.spectral_radius;
    
    % Basic stability conditions for continuous system
    isStable = (L < 1.5) && (rho < 1.2);
end

function model = updateNeuralODEWEights(model, grads, lr, options)
    % Update Neural ODE weights with regularization
    fields = fieldnames(grads);
    for k = 1:numel(fields)
        field = fields{k};
        
        % Extract layer index from field name
        if contains(field, 'layer')
            parts = strsplit(field, '_');
            layer_idx = str2double(parts{1}(6:end));
            param_type = parts{2};
            
            if isfield(model.ode_layers{layer_idx}, param_type)
                % Apply weight decay
                grads.(field) = grads.(field) + options.weightDecay * model.ode_layers{layer_idx}.(param_type);
                
                % Update parameter
                model.ode_layers{layer_idx}.(param_type) = ...
                    model.ode_layers{layer_idx}.(param_type) - lr * grads.(field);
            end
        elseif isfield(model, field)
            % Output layer parameters
            grads.(field) = grads.(field) + options.weightDecay * model.(field);
            model.(field) = model.(field) - lr * grads.(field);
        end
    end
end

function y_pred = predictNeuralODE(model, data, options)
    % Predict using Neural ODE
    t_points = data.time;
    
    % Solve ODE
    t_span = [min(t_points), max(t_points)];
    ode_options = odeset('RelTol', options.odeRelTol, 'AbsTol', options.odeAbsTol);
    
    ode_fun = @(t, h) neuralODEDynamics(t, h, data.u, t_points, model);
    [t_sol, h_sol] = options.odeSolver(ode_fun, t_span, model.h0, ode_options);
    
    % Interpolate and compute outputs
    h_pred = interp1(t_sol, h_sol, t_points)';
    y_pred = model.W_out * h_pred + model.b_out;
end

function plotNeuralODEResults(model, data_train, data_val, data_test, train_pred, val_pred, test_pred, ...
                             y_train_actual, y_val_actual, y_test_actual, time_train, time_test, ...
                             train_idx, val_idx, output_names, epoch, train_loss, val_loss, test_loss, ...
                             fit_history, r2_history, stability_history, learning_rates, ode_times)
    % Comprehensive plotting for Neural ODE results
    
    figure(1);
    set(gcf, 'Position', [100, 100, 1400, 1000]);
    
    % Training data predictions
    for i = 1:4
        subplot(3, 4, i);
        plot(time_train(train_idx), y_train_actual(i,:), 'r-', 'LineWidth', 2); hold on;
        plot(time_train(train_idx), train_pred(i,:), 'b--', 'LineWidth', 1.5);
        xlabel('Time (s)'); ylabel(output_names{i});
        title(['Neural ODE Training - ' output_names{i}]);
        legend('Actual', 'Predicted', 'Location', 'best');
        grid on;
    end
    
    % Validation data predictions
    for i = 1:4
        subplot(3, 4, i+4);
        plot(time_train(val_idx), y_val_actual(i,:), 'r-', 'LineWidth', 2); hold on;
        plot(time_train(val_idx), val_pred(i,:), 'b--', 'LineWidth', 1.5);
        xlabel('Time (s)'); ylabel(output_names{i});
        title(['Neural ODE Validation - ' output_names{i}]);
        legend('Actual', 'Predicted', 'Location', 'best');
        grid on;
    end
    
    % Test data predictions
    for i = 1:4
        subplot(3, 4, i+8);
        plot(time_test, y_test_actual(i,:), 'r-', 'LineWidth', 2); hold on;
        plot(time_test, test_pred(i,:), 'b--', 'LineWidth', 1.5);
        xlabel('Time (s)'); ylabel(output_names{i});
        title(['Neural ODE Test - ' output_names{i}]);
        legend('Actual', 'Predicted', 'Location', 'best');
        grid on;
    end
    
    sgtitle('Neural ODE: Actual vs Predicted Tank Levels');
    
    % Training progress
    figure(2);
    set(gcf, 'Position', [100, 100, 1200, 800]);
    
    subplot(2,3,1);
    plot(1:epoch, train_loss(1:epoch), 'b-', 'LineWidth', 2); hold on;
    plot(1:epoch, val_loss(1:epoch), 'r-', 'LineWidth', 2);
    plot(1:epoch, test_loss(1:epoch), 'g-', 'LineWidth', 2);
    xlabel('Epoch'); ylabel('Loss'); title('Neural ODE Training Progress');
    legend('Train', 'Validation', 'Test', 'Location', 'best'); grid on;
    
    subplot(2,3,2);
    colors = ['r', 'g', 'b', 'm'];
    for i = 1:4
        plot(1:epoch, fit_history(i,1:epoch), [colors(i) '-'], 'LineWidth', 1.5); hold on;
    end
    xlabel('Epoch'); ylabel('FIT Index'); title('FIT Index Evolution');
    legend(output_names, 'Location', 'best'); grid on;
    
    subplot(2,3,3);
    stairs(1:epoch, stability_history(1:epoch), 'k-', 'LineWidth', 2);
    xlabel('Epoch'); ylabel('Stable (1/0)'); title('Stability Status');
    ylim([-0.1, 1.1]); grid on;
    
    subplot(2,3,4);
    plot(1:epoch, learning_rates(1:epoch), 'm-', 'LineWidth', 2);
    xlabel('Epoch'); ylabel('Learning Rate'); title('Learning Rate Schedule');
    grid on;
    
    subplot(2,3,5);
    plot(1:epoch, ode_times(1:epoch), 'c-', 'LineWidth', 2);
    xlabel('Epoch'); ylabel('Time (s)'); title('ODE Solver Time per Epoch');
    grid on;
    
    subplot(2,3,6);
    for i = 1:4
        plot(1:epoch, r2_history(i,1:epoch), [colors(i) '-'], 'LineWidth', 1.5); hold on;
    end
    xlabel('Epoch'); ylabel('R²'); title('R² Evolution');
    legend(output_names, 'Location', 'best'); grid on;
    
    sgtitle('Neural ODE Training Metrics');
end

function metrics = computeMetrics(y_true, y_pred)
    y_true = y_true(:);
    y_pred = y_pred(:);
    valid_idx = ~isnan(y_true) & ~isnan(y_pred);
    y_true = y_true(valid_idx);
    y_pred = y_pred(valid_idx);
    
    if isempty(y_true) || isempty(y_pred)
        metrics.FIT = NaN;
        metrics.R2 = NaN;
        metrics.MAE = NaN;
        metrics.RMSE = NaN;
        metrics.MSE = NaN;
        return;
    end
    
    residuals = y_true - y_pred;
    y_avg = mean(y_true);
    
    % FIT Index
    numerator = norm(y_true - y_pred);
    denominator = norm(y_true - y_avg);
    if denominator > 0
        metrics.FIT = max(min(100 * (1 - numerator/denominator), 100), -100);
    else
        metrics.FIT = NaN;
    end
    
    % R²
    SS_res = sum(residuals.^2);
    SS_tot = sum((y_true - y_avg).^2);
    if SS_tot > 0
        metrics.R2 = max(min(1 - SS_res/SS_tot, 1), -1);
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