% Complete MIMO GRU implementation with:
% - Delta-ISS stability guarantees
% - Multiple inputs and outputs (3x3 system)
% - Comprehensive training metrics and visualization
% - Stability constraints and verification
% - Weight analysis and export features
% - Z-score normalization

close all; clear all; clc;

%% Load and Prepare Data
% Load training and testing data 
load train_data.mat
load test_data.mat

% Get initial steady-state values
[~, init_ss] = get_init_op(); 

% Extract training data (3 inputs, 3 outputs)
y_train_un = [train.training.signals(1).values, ... % output 1
              train.training.signals(3).values, ... % output 2
              train.training.signals(5).values];    % output 3
              
u_train_un = [train.training.signals(2).values, ... % Input 1
              train.training.signals(4).values, ... % Input 2
              train.training.signals(6).values];    % Input 3

% Scaling parameters
num_inputs = size(u_train_un, 2);
num_outputs = size(y_train_un, 2);

% Calculate mean and std for z-score normalization
u_mean = mean(u_train_un);
u_std = std(u_train_un);
y_mean = mean(y_train_un);
y_std = std(y_train_un);

% Scale data using z-score normalization
u = (u_train_un - u_mean) ./ u_std;
y = (y_train_un - y_mean) ./ y_std;

% Initial conditions (scaled)
uo = (init_ss(1:num_inputs) - u_mean) ./ u_std;
yo = (init_ss(num_inputs+1:end) - y_mean) ./ y_std;

%% Create time-lagged features for MIMO system
Ndata = size(u, 1);
lag = 2; % Using 2 time steps as in the original example

% Initialize regressor matrices
X = [];
T = [];

% Create lagged features for each output
for out_idx = 1:num_outputs
    for l = 1:lag
        % Create lagged outputs
        if l == 1
            y_lagged = [yo(out_idx), y(1:Ndata-1,out_idx)'];
        else
            y_lagged = [yo(out_idx)*ones(1,l-1), y(1:Ndata-l+1,out_idx)'];
        end
        X = [X; y_lagged];
        
        % Create lagged inputs (same for all outputs)
        for in_idx = 1:num_inputs
            if l == 1
                u_lagged = [uo(in_idx), u(1:Ndata-1,in_idx)'];
            else
                u_lagged = [uo(in_idx)*ones(1,l-1), u(1:Ndata-l+1,in_idx)'];
            end
            X = [X; u_lagged];
        end
    end
end

% Target is current outputs
T = y(1:Ndata,:)';

%% Prepare test data
y_test_un = [test.testing.signals(1).values, ... % output 1
             test.testing.signals(3).values, ... % output 2
             test.testing.signals(5).values];    % output 3
              
u_test_un = [test.testing.signals(2).values, ... % Input 1
             test.testing.signals(4).values, ... % Input 2
             test.testing.signals(6).values];    % Input 3

test_data_size = size(u_test_un, 1);
u_test = (u_test_un - u_mean) ./ u_std;
y_test = (y_test_un - y_mean) ./ y_std;

% Create test regressors
X_test = [];
for out_idx = 1:num_outputs
    for l = 1:lag
        % Create lagged outputs
        if l == 1
            y_lagged = [yo(out_idx), y_test(1:test_data_size-1,out_idx)'];
        else
            y_lagged = [yo(out_idx)*ones(1,l-1), y_test(1:test_data_size-l+1,out_idx)'];
        end
        X_test = [X_test; y_lagged];
        
        % Create lagged inputs
        for in_idx = 1:num_inputs
            if l == 1
                u_lagged = [uo(in_idx), u_test(1:test_data_size-1,in_idx)'];
            else
                u_lagged = [uo(in_idx)*ones(1,l-1), u_test(1:test_data_size-l+1,in_idx)'];
            end
            X_test = [X_test; u_lagged];
        end
    end
end

Y_test = y_test(1:end,:)';

time_train = train.training.time(1:size(y_train_un,1));
time_test = test.testing.time(1:size(y_test_un,1));

%% Training Parameters
options = struct();
options.maxEpochs = 1000;
options.miniBatchSize = 64;
options.learningRate = 0.001;
options.lambda = 0.01; % Stability penalty weight
options.gradClipThreshold = 1.0; % Gradient clipping threshold
num_hidden_units = 20; % Number of GRU units

%% Initialize Delta-ISS-GRU Network
net = initializeDeltaISSGRU(size(X,1), num_hidden_units, num_outputs);

%% Training Loop
num_samples = size(X, 2);
num_batches = ceil(num_samples / options.miniBatchSize);

train_loss_history = zeros(1, options.maxEpochs);
test_loss_history = zeros(1, options.maxEpochs);
fit_history = zeros(num_outputs, options.maxEpochs);
r2_history = zeros(num_outputs, options.maxEpochs);
mae_history = zeros(num_outputs, options.maxEpochs);
rmse_history = zeros(num_outputs, options.maxEpochs);
stability_history = false(1, options.maxEpochs);

for epoch = 1:options.maxEpochs
    % Shuffle data
    idx = randperm(num_samples);
    X = X(:, idx);
    T = T(:, idx);
    
    epoch_loss = 0;
    
    for batch = 1:num_batches
        % Get batch
        start_idx = (batch-1)*options.miniBatchSize + 1;
        end_idx = min(batch*options.miniBatchSize, num_samples);
        
        X_batch = X(:, start_idx:end_idx);
        T_batch = T(:, start_idx:end_idx);
        
        % Forward and backward pass
        [loss, grads, states] = gruForwardBackward(net, X_batch, T_batch, max(u_std), options.lambda);
        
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
        net = updateGRUWeightsWithStability(net, grads, options.learningRate, max(u_std));
        
        epoch_loss = epoch_loss + loss * (end_idx - start_idx + 1) / num_samples;
    end
    
    % Check and record stability
    isStable = checkGRUStability(net, max(u_std));
    stability_history(epoch) = isStable;
    
    % Store training loss
    train_loss_history(epoch) = epoch_loss;
    
    % Calculate test metrics
    test_pred_scaled = predictStableGRU(net, X_test);
    
    % Unscale predictions
    test_pred = zeros(size(test_pred_scaled));
    for i = 1:num_outputs
        test_pred(i,:) = test_pred_scaled(i,:) * y_std(i) + y_mean(i);
    end
    
    % Compute metrics for each output
    for i = 1:num_outputs
        metrics_test = computeMetrics(y_test_un(:,i), test_pred(i,:)');
        fit_history(i, epoch) = metrics_test.FIT;
        r2_history(i, epoch) = metrics_test.R2;
        mae_history(i, epoch) = metrics_test.MAE;
        rmse_history(i, epoch) = metrics_test.RMSE;
    end
    
    % Store test loss
    test_loss_history(epoch) = mean(mean((test_pred_scaled - Y_test).^2));
    
    % Display progress
    if mod(epoch, 1) == 0 || epoch == 1
        fprintf('Epoch %d/%d - Loss: %.4f | Test MSE: %.4f | ', ...
                epoch, options.maxEpochs, epoch_loss, test_loss_history(epoch));
        fprintf('FIT: [%.2f, %.2f, %.2f] | ', fit_history(1, epoch), fit_history(2, epoch), fit_history(3, epoch));
        fprintf('R²: [%.4f, %.4f, %.4f] | Stable: %d\n', ...
                r2_history(1, epoch), r2_history(2, epoch), r2_history(3, epoch), isStable);
    end
    
    % Early stopping if stable and loss plateaus
    if epoch > 10 && isStable && abs(train_loss_history(epoch)-train_loss_history(epoch-10)) < 1e-5
        fprintf('Early stopping at epoch %d\n', epoch);
        break;
    end
end

%% Final Evaluation
train_pred_scaled = predictStableGRU(net, X);
test_pred_scaled = predictStableGRU(net, X_test);

% Unscale predictions
train_pred = zeros(size(train_pred_scaled));
test_pred = zeros(size(test_pred_scaled));
for i = 1:num_outputs
    train_pred(i,:) = train_pred_scaled(i,:) * y_std(i) + y_mean(i);
    test_pred(i,:) = test_pred_scaled(i,:) * y_std(i) + y_mean(i);
end

% Compute metrics
metrics_train = cell(1, num_outputs);
metrics_test = cell(1, num_outputs);
for i = 1:num_outputs
    metrics_train{i} = computeMetrics(y_train_un(:,i), train_pred(i,:)');
    metrics_test{i} = computeMetrics(y_test_un(:,i), test_pred(i,:)');
end

%% Weight Analysis and Export
% Extract weights for analysis
Wz = net.Wz; % Update gate weights
Wr = net.Wr; % Reset gate weights
Wh = net.Wh; % Candidate activation weights
Uz = net.Uz; % Recurrent update weights
Ur = net.Ur; % Recurrent reset weights
Uh = net.Uh; % Recurrent candidate weights
bz = net.bz; % Update biases
br = net.br; % Reset biases
bh = net.bh; % Candidate biases
Wy = net.Wy; % Output weights
by = net.by; % Output bias

% Save all variables
save('delta_iss_gru_model3tank.mat', 'net', 'Wz', 'Wr', 'Wh', 'Uz', 'Ur', 'Uh', ...
     'bz', 'br', 'bh', 'Wy', 'by', 'u_mean', 'u_std', 'y_mean', 'y_std', ...
     'metrics_train', 'metrics_test', 'train_loss_history', 'test_loss_history', ...
     'stability_history', '-v7.3');

%% Plot Results
% Prediction vs Actual - Training Data
figure(1);
for i = 1:num_outputs
    subplot(num_outputs, 1, i);
    plot(time_train, y_train_un(:,i), 'r-', 'LineWidth', 1.5); hold on;
    plot(time_train, train_pred(i,1:length(time_train)), 'b--', 'LineWidth', 1.5);
    xlabel('Time (s)'); 
    ylabel(['Output ' num2str(i)]); 
    title(['Training Data - Output ' num2str(i)]);
    legend('Actual', 'Predicted', 'Location', 'best'); 
    grid on;
end

% Prediction vs Actual - Test Data
figure(2);
for i = 1:num_outputs
    subplot(num_outputs, 1, i);
    plot(time_test, y_test_un(:,i), 'r-', 'LineWidth', 1.5); hold on;
    plot(time_test, test_pred(i,1:length(time_test)), 'b--', 'LineWidth', 1.5);
    xlabel('Time (s)'); 
    ylabel(['Output ' num2str(i)]); 
    title(['Test Data - Output ' num2str(i)]);
    legend('Actual', 'Predicted', 'Location', 'best'); 
    grid on;
end

% Training Progress
figure(3);
subplot(4,1,1);
plot(1:epoch, train_loss_history(1:epoch), 'b-', 'LineWidth', 1.5); hold on;
plot(1:epoch, test_loss_history(1:epoch), 'r-', 'LineWidth', 1.5);
xlabel('Epoch'); ylabel('Loss (MSE)'); title('Training Progress');
legend('Train Loss', 'Test Loss', 'Location', 'best'); grid on;

subplot(4,1,2);
plot(1:epoch, fit_history(1,1:epoch), 'r-', 'LineWidth', 1.5); hold on;
plot(1:epoch, fit_history(2,1:epoch), 'g-', 'LineWidth', 1.5);
plot(1:epoch, fit_history(3,1:epoch), 'b-', 'LineWidth', 1.5);
xlabel('Epoch'); ylabel('FIT Index'); title('FIT Index Over Time'); 
legend('Output 1', 'Output 2', 'Output 3', 'Location', 'best');
grid on;

subplot(4,1,3);
plot(1:epoch, r2_history(1,1:epoch), 'r-', 'LineWidth', 1.5); hold on;
plot(1:epoch, r2_history(2,1:epoch), 'g-', 'LineWidth', 1.5);
plot(1:epoch, r2_history(3,1:epoch), 'b-', 'LineWidth', 1.5);
xlabel('Epoch'); ylabel('R²'); title('R² Over Time');
legend('Output 1', 'Output 2', 'Output 3', 'Location', 'best');
grid on;

subplot(4,1,4);
stairs(1:epoch, stability_history(1:epoch), 'k-', 'LineWidth', 1.5);
xlabel('Epoch'); ylabel('Stable (1/0)'); 
title('Stability Over Time'); grid on;
ylim([-0.1 1.1]);

% Weight Visualization
figure(4);
subplot(2,2,1);
imagesc([Wz; Wr; Wh]); colorbar; title('Input Weights (All Gates)');
xlabel('Input Dimension'); ylabel('Hidden Units');

subplot(2,2,2);
imagesc([Uz; Ur; Uh]); colorbar; title('Recurrent Weights (All Gates)');
xlabel('Hidden Units'); ylabel('Hidden Units');

subplot(2,2,3);
bar([norm(Wz,'fro'), norm(Wr,'fro'), norm(Wh,'fro')]);
title('Frobenius Norm of Input Weight Matrices');
xticklabels({'Update Gate', 'Reset Gate', 'Candidate Gate'});

subplot(2,2,4);
bar([norm(Uz,'fro'), norm(Ur,'fro'), norm(Uh,'fro')]);
title('Frobenius Norm of Recurrent Weight Matrices');
xticklabels({'Update Gate', 'Reset Gate', 'Candidate Gate'});

%% Stability Verification
if checkGRUStability(net, max(u_std))
    disp('GRU Network is δISS stable!');
    % Additional stability analysis
    sigma_z = sigmoid(norm([Wz * max(u_std), Uz, bz], 'inf'));
    sigma_r = sigmoid(norm([Wr * max(u_std), Ur, br], 'inf'));
    sigma_h = tanh(norm([Wh * max(u_std), Uh, bh], 'inf'));
    
    fprintf('Stability parameters:\n');
    fprintf('  σ_z (update gate): %.4f\n', sigma_z);
    fprintf('  σ_r (reset gate): %.4f\n', sigma_r);
    fprintf('  σ_h (candidate): %.4f\n', sigma_h);
    
    % Calculate contraction rate
    contraction_rate = sigma_z + (1 - sigma_z) * sigma_h;
    fprintf('  Contraction rate: %.4f\n', contraction_rate);
else
    disp('GRU Network is not δISS stable.');
end

%% Helper Functions
function net = initializeDeltaISSGRU(input_size, hidden_units, output_size)
    % Initialize GRU network with stability-aware initialization
    net = struct();
    scale = sqrt(2/(input_size + hidden_units));
    
    % Update gate weights
    net.Wz = randn(hidden_units, input_size) * scale;
    net.Uz = randn(hidden_units, hidden_units) * scale * 0.5; % Smaller recurrent weights
    net.bz = zeros(hidden_units, 1);
    
    % Reset gate weights
    net.Wr = randn(hidden_units, input_size) * scale;
    net.Ur = randn(hidden_units, hidden_units) * scale * 0.5;
    net.br = zeros(hidden_units, 1);
    
    % Candidate activation weights
    net.Wh = randn(hidden_units, input_size) * scale;
    net.Uh = randn(hidden_units, hidden_units) * scale * 0.5;
    net.bh = zeros(hidden_units, 1);
    
    % Output weights
    net.Wy = randn(output_size, hidden_units) * scale;
    net.by = zeros(output_size, 1);
end

function [loss, grads, states] = gruForwardBackward(net, X, Y, input_scale, lambda)
    % Forward pass
    T = size(X, 2);
    n = size(net.Wz, 1);
    
    % Initialize states
    h = zeros(n, T);
    z = zeros(n, T);
    r = zeros(n, T);
    h_tilde = zeros(n, T);
    
    % Forward pass through time
    for t = 1:T
        if t == 1
            h_prev = zeros(n, 1);
        else
            h_prev = h(:, t-1);
        end
        
        % GRU gates
        z(:, t) = sigmoid(net.Wz * X(:, t) + net.Uz * h_prev + net.bz);
        r(:, t) = sigmoid(net.Wr * X(:, t) + net.Ur * h_prev + net.br);
        h_tilde(:, t) = tanh(net.Wh * X(:, t) + net.Uh * (r(:, t) .* h_prev) + net.bh);
        
        % Hidden state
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
    [iss_loss, iss_grad] = gruIssConstraint(net, input_scale);
    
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
    
    grads.Wz = zeros(size(net.Wz));
    grads.Wr = zeros(size(net.Wr));
    grads.Wh = zeros(size(net.Wh));
    
    grads.Uz = zeros(size(net.Uz));
    grads.Ur = zeros(size(net.Ur));
    grads.Uh = zeros(size(net.Uh));
    
    grads.bz = zeros(size(net.bz));
    grads.br = zeros(size(net.br));
    grads.bh = zeros(size(net.bh));
    
    % Backward pass through time
    for t = T:-1:1
        % Hidden state gradient
        dh = net.Wy' * dy(:, t) + dh_next;
        
        % Update gate
        dz = dh .* (h_tilde(:, t) - h_prev);
        d_z = dz .* z(:, t) .* (1 - z(:, t));
        
        % Candidate activation
        dh_tilde = dh .* z(:, t);
        d_h_tilde = dh_tilde .* (1 - h_tilde(:, t).^2);
        
        % Reset gate
        if t > 1
            dr = d_h_tilde' * net.Uh * diag(h(:, t-1));
        else
            dr = d_h_tilde' * net.Uh * diag(zeros(n, 1));
        end
        d_r = dr' .* r(:, t) .* (1 - r(:, t));
        
        % Input weights
        grads.Wz = grads.Wz + d_z * X(:, t)';
        grads.Wr = grads.Wr + d_r * X(:, t)';
        grads.Wh = grads.Wh + d_h_tilde * X(:, t)';
        
        % Recurrent weights
        if t > 1
            grads.Uz = grads.Uz + d_z * h(:, t-1)';
            grads.Ur = grads.Ur + d_r * h(:, t-1)';
            grads.Uh = grads.Uh + d_h_tilde * (r(:, t) .* h(:, t-1))';
        end
        
        % Biases
        grads.bz = grads.bz + d_z;
        grads.br = grads.br + d_r;
        grads.bh = grads.bh + d_h_tilde;
        
        % Previous gradients
        if t > 1
            dh_next = (1 - z(:, t)) .* dh + ...
                     net.Uz' * d_z + ...
                     net.Ur' * d_r + ...
                     (r(:, t) .* (net.Uh' * d_h_tilde));
        end
    end
    
    % Add δISS constraint gradients
    if lambda > 0
        fields = fieldnames(iss_grad);
        for k = 1:numel(fields)
            field = fields{k};
            if ~isempty(iss_grad.(field))
                grads.(field) = grads.(field) + lambda * iss_grad.(field);
            end
        end
    end
    
    states.h = h;
    states.z = z;
    states.r = r;
    states.h_tilde = h_tilde;
end

function net = updateGRUWeightsWithStability(net, grads, lr, input_scale)
    % Update weights with gradient descent
    fields = fieldnames(grads);
    for k = 1:numel(fields)
        field = fields{k};
        if ~isempty(grads.(field))
            net.(field) = net.(field) - lr * grads.(field);
        end
    end
    
    % Project weights to satisfy δISS constraints if needed
    if ~checkGRUStability(net, input_scale)
        % Conservative scaling for stability
        scale_factor = 0.9;
        
        % Scale input weights
        net.Wz = net.Wz * scale_factor;
        net.Wr = net.Wr * scale_factor;
        net.Wh = net.Wh * scale_factor;
        
        % Scale recurrent weights more aggressively
        net.Uz = net.Uz * scale_factor * 0.8;
        net.Ur = net.Ur * scale_factor * 0.8;
        net.Uh = net.Uh * scale_factor * 0.8;
    end
end

function isStable = checkGRUStability(net, input_scale)
    % Check δISS condition for GRU
    try
        % Calculate gate activations with input scaling
        sigma_z = sigmoid(norm([net.Wz * input_scale, net.Uz, net.bz], 'inf'));
        sigma_r = sigmoid(norm([net.Wr * input_scale, net.Ur, net.br], 'inf'));
        sigma_h = tanh(norm([net.Wh * input_scale, net.Uh, net.bh], 'inf'));
        
        % Check contraction condition
        contraction_rate = sigma_z + (1 - sigma_z) * sigma_h;
        isStable = contraction_rate < 1;
    catch
        isStable = false;
    end
end

function y_pred = predictStableGRU(net, X)
    % Make predictions with the stable GRU
    T = size(X, 2);
    n = size(net.Wz, 1);
    
    h = zeros(n, 1);
    y_pred = zeros(size(net.Wy,1), T);
    
    for t = 1:T
        % GRU gates
        z = sigmoid(net.Wz * X(:, t) + net.Uz * h + net.bz);
        r = sigmoid(net.Wr * X(:, t) + net.Ur * h + net.br);
        h_tilde = tanh(net.Wh * X(:, t) + net.Uh * (r .* h) + net.bh);
        
        % Hidden state
        h = (1 - z) .* h + z .* h_tilde;
        
        % Output
        y_pred(:,t) = net.Wy * h + net.by;
    end
end

function [loss, grad] = gruIssConstraint(net, input_scale)
    % δISS constraint calculation for GRU
    try
        % Calculate gate activations
        sigma_z = sigmoid(norm([net.Wz * input_scale, net.Uz, net.bz], 'inf'));
        sigma_r = sigmoid(norm([net.Wr * input_scale, net.Ur, net.br], 'inf'));
        sigma_h = tanh(norm([net.Wh * input_scale, net.Uh, net.bh], 'inf'));
        
        % Calculate contraction rate
        contraction_rate = sigma_z + (1 - sigma_z) * sigma_h;
        
        % Penalize violations
        loss = max(contraction_rate - 0.99, 0); % Target slightly below 1
        
        % Initialize empty gradients
        grad = struct();
        if loss > 0
            % Use numerical gradients if constraint is violated
            grad = computeGRUNumericalGradients(net, input_scale);
        end
    catch
        loss = 1e6; % Large penalty if calculation fails
        grad = struct();
    end
end

function grad = computeGRUNumericalGradients(net, input_scale)
    % Numerical gradient calculation for GRU stability constraints
    grad = struct();
    epsilon = 1e-6;
    params = {'Wz', 'Wr', 'Wh', 'Uz', 'Ur', 'Uh', 'bz', 'br', 'bh'};
    
    for k = 1:length(params)
        param = params{k};
        original_value = net.(param);
        grad.(param) = zeros(size(original_value));
        
        % Process in smaller chunks if matrix is large
        chunk_size = min(100, numel(original_value));
        num_chunks = ceil(numel(original_value)/chunk_size);
        
        for chunk = 1:num_chunks
            idx_start = (chunk-1)*chunk_size + 1;
            idx_end = min(chunk*chunk_size, numel(original_value));
            idx = idx_start:idx_end;
            
            % Compute gradients for this chunk
            for i = idx
                % Save original value
                temp = original_value(i);
                
                % Positive perturbation
                net.(param)(i) = temp + epsilon;
                loss_plus = gruIssConstraintSimple(net, input_scale);
                
                % Negative perturbation
                net.(param)(i) = temp - epsilon;
                loss_minus = gruIssConstraintSimple(net, input_scale);
                
                % Central difference
                grad.(param)(i) = (loss_plus - loss_minus) / (2 * epsilon);
                
                % Reset parameter
                net.(param)(i) = temp;
            end
        end
    end
end

function loss = gruIssConstraintSimple(net, input_scale)
    % Simplified δISS constraint calculation for numerical gradients
    sigma_z = sigmoid(norm([net.Wz * input_scale, net.Uz, net.bz], 'inf'));
    sigma_r = sigmoid(norm([net.Wr * input_scale, net.Ur, net.br], 'inf'));
    sigma_h = tanh(norm([net.Wh * input_scale, net.Uh, net.bh], 'inf'));
    
    contraction_rate = sigma_z + (1 - sigma_z) * sigma_h;
    loss = max(contraction_rate - 0.99, 0);
end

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

function y = sigmoid(x)
    y = 1 ./ (1 + exp(-x));
end