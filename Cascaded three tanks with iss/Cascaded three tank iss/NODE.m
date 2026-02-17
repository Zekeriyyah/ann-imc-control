% MIMO_NeuralODE_Model - System identification using Neural ODEs
% Features:
% 1. Continuous-time dynamics modeling
% 2. Improved interpretability compared to LSTMs
% 3. Linear interpolation normalization
% 4. Separate lag values for inputs and outputs
% 5. Stability constraints

%% Data Preparation (Same as before)
clear all
clc
close all
load train_data
load test_data

% Extract training data
yy1 = train.training.signals(1).values;
yy2 = train.training.signals(3).values;
yy3 = train.training.signals(5).values;

uu1 = train.training.signals(2).values;
uu2 = train.training.signals(4).values;
uu3 = train.training.signals(6).values;

% Extract testing data
yy1test = test.testing.signals(1).values;
yy2test = test.testing.signals(3).values;
yy3test = test.testing.signals(5).values;

uu1test = test.testing.signals(2).values;
uu2test = test.testing.signals(4).values;
uu3test = test.testing.signals(6).values;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Calculate min/max for normalization
u1_min = min(uu1); u2_min = min(uu2); u3_min = min(uu3);
u1_max = max(uu1); u2_max = max(uu2); u3_max = max(uu3);

y1_min = min(yy1); y2_min = min(yy2); y3_min = min(yy3);
y1_max = max(yy1); y2_max = max(yy2); y3_max = max(yy3);
%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Normalization parameters
low = -1; 
high = 1;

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

% Data lengths
Ntrain = length(u1);
Ntest = length(u1test);

% Operating points
yo = [14.29; 13.51; 16.06];
uo = [100; 0.4; 0.2]; 

% Normalize operating points
u1o = linear_interpolation(uo(1), u1_min, u1_max, low, high);
u2o = linear_interpolation(uo(2), u2_min, u2_max, low, high);
u3o = linear_interpolation(uo(3), u3_min, u3_max, low, high);

y1o = linear_interpolation(yo(1), y1_min, y1_max, low, high);
y2o = linear_interpolation(yo(2), y2_min, y2_max, low, high);
y3o = linear_interpolation(yo(3), y3_min, y3_max, low, high);

% Create time-lagged features (same as before)
u1_2 = [u1o, u1o, u1(1:Ntrain-2)'];  
u1_1 = [u1o, u1(1:Ntrain-1)'];

y1_2 = [y1o, y1o, y1(1:Ntrain-2)'];
y1_1 = [y1o, y1(1:Ntrain-1)'];

u2_2 = [u2o, u2o, u2(1:Ntrain-2)'];  
u2_1 = [u2o, u2(1:Ntrain-1)'];

y2_2 = [y2o, y2o, y2(1:Ntrain-2)'];
y2_1 = [y2o, y2(1:Ntrain-1)'];

u3_2 = [u3o, u3o, u3(1:Ntrain-2)'];  
u3_1 = [u3o, u3(1:Ntrain-1)'];

y3_2 = [y3o, y3o, y3(1:Ntrain-2)'];
y3_1 = [y3o, y3(1:Ntrain-1)'];

% Create feature matrix X and target matrix T
X = [y1_1; y2_1; y3_1; y1_2; y2_2; y3_2; u1_1; u2_1; u3_1; u1_2; u2_2; u3_2];
T = [y1(1:Ntrain)'; y2(1:Ntrain)'; y3(1:Ntrain)'];

%% Prepare test data (same as before)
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

Xtest = [y1_1test; y2_1test; y3_1test; y1_2test; y2_2test; y3_2test; ...
         u1_1test; u2_1test; u3_1test; u1_2test; u2_2test; u3_2test];
Ttest = [y1test(1:Ntest)'; y2test(1:Ntest)'; y3test(1:Ntest)'];

time_train = train.training.time(1:Ntrain);
time_test = test.testing.time(1:Ntest);

%% Neural ODE Configuration
input_dim = size(X, 1);
hidden_dim = 20;  % Size of the hidden state
output_dim = size(T, 1);

% Create Neural ODE model
model = createNeuralODE(input_dim, hidden_dim, output_dim);

% Training Parameters
options = struct();
options.maxEpochs = 1;
options.batchSize = 64;
options.learningRate = 0.01;
options.lambda = 0.1; % Stability penalty weight

% ODE solver options
odeOptions = odeset('RelTol', 1e-5, 'AbsTol', 1e-7);

%% Training Loop
num_samples = size(X, 2);
num_batches = ceil(num_samples / options.batchSize);

% Initialize training tracking variables
train_loss_history = zeros(1, options.maxEpochs);
test_loss_history = zeros(1, options.maxEpochs);
fit_history = zeros(output_dim, options.maxEpochs);
r2_history = zeros(output_dim, options.maxEpochs);
mae_history = zeros(output_dim, options.maxEpochs);
rmse_history = zeros(output_dim, options.maxEpochs);
stability_history = false(1, options.maxEpochs);

for epoch = 1:options.maxEpochs
    % Shuffle data
    idx = randperm(num_samples);
    X = X(:, idx);
    T = T(:, idx);
    
    epoch_loss = 0;
    
    for batch = 1:num_batches
        % Get batch
        start_idx = (batch-1)*options.batchSize + 1;
        end_idx = min(batch*options.batchSize, num_samples);
        
        X_batch = X(:, start_idx:end_idx);
        T_batch = T(:, start_idx:end_idx);
        
        % Forward pass through Neural ODE
        [loss, grads] = neuralODELoss(model, X_batch, T_batch, odeOptions, options.lambda);
        
        % Update weights
        model = updateWeights(model, grads, options.learningRate);
        
        epoch_loss = epoch_loss + loss * (end_idx - start_idx + 1) / num_samples;
    end
    
    % Check stability
    isStable = checkNeuralODEStability(model);
    stability_history(epoch) = isStable;
    
    % Store training loss
    train_loss_history(epoch) = epoch_loss;
    
    % Calculate test metrics
    test_pred_scaled = predictNeuralODE(model, Xtest, odeOptions);
    
    % Unscale predictions (reverse linear interpolation)
    test_pred = zeros(size(test_pred_scaled));
    for i = 1:output_dim
        y_min = [y1_min, y2_min, y3_min];
        y_max = [y1_max, y2_max, y3_max];
        test_pred(i,:) = linear_interpolation(test_pred_scaled(i,:), low, high, y_min(i), y_max(i));
    end
    
    % Compute metrics for each output
    y_test_un = [yy1test, yy2test, yy3test]';
    for i = 1:output_dim
        metrics_test = computeMetrics(y_test_un(i,:)', test_pred(i,:)');
        fit_history(i, epoch) = metrics_test.FIT;
        r2_history(i, epoch) = metrics_test.R2;
        mae_history(i, epoch) = metrics_test.MAE;
        rmse_history(i, epoch) = metrics_test.RMSE;
    end
    
    % Store test loss
    test_loss_history(epoch) = mean(mean((test_pred_scaled - Ttest).^2));
    
    % Display progress
    if mod(epoch, 1) == 0 || epoch == 1
        fprintf('Epoch %d/%d - Loss: %.4f | Test MSE: %.4f | ', ...
                epoch, options.maxEpochs, epoch_loss, test_loss_history(epoch));
        fprintf('FIT: [');
        fprintf('%.2f ', fit_history(:, epoch));
        fprintf('] | R²: [');
        fprintf('%.4f ', r2_history(:, epoch));
        fprintf('] | Stable: %d\n', isStable);
    end
    
    % Early stopping if stable and loss plateaus
    if epoch > 10 && isStable && abs(train_loss_history(epoch)-train_loss_history(epoch-10)) < 1e-5
        fprintf('Early stopping at epoch %d\n', epoch);
        break;
    end
end

%% Final Evaluation and Plotting
train_pred_scaled = predictNeuralODE(model, X, odeOptions);
test_pred_scaled = predictNeuralODE(model, Xtest, odeOptions);

% Unscale predictions (reverse linear interpolation)
train_pred = zeros(size(train_pred_scaled));
test_pred = zeros(size(test_pred_scaled));
for i = 1:output_dim
    y_min = [y1_min, y2_min, y3_min];
    y_max = [y1_max, y2_max, y3_max];
    train_pred(i,:) = linear_interpolation(train_pred_scaled(i,:), low, high, y_min(i), y_max(i));
    test_pred(i,:) = linear_interpolation(test_pred_scaled(i,:), low, high, y_min(i), y_max(i));
end

% Compute final metrics
metrics_train = cell(1, output_dim);
y_train_un = [yy1, yy2, yy3]';
for i = 1:output_dim
    metrics_train{i} = computeMetrics(y_train_un(i,1:Ntrain)', train_pred(i,:)');
end

metrics_test = cell(1, output_dim);
for i = 1:output_dim
    metrics_test{i} = computeMetrics(y_test_un(i,:)', test_pred(i,:)');
end

%% Plot Results (same as before)
% Training results
figure('Name', 'Training Results', 'Position', [100, 100, 900, 600]);
for i = 1:output_dim
    subplot(output_dim, 1, i);
    plot(time_train, y_train_un(i,1:Ntrain), 'r-', 'LineWidth', 1.5); hold on;
    plot(time_train, train_pred(i,:), 'b--', 'LineWidth', 1.5);
    xlabel('Time (s)'); 
    ylabel(['Output ' num2str(i)]); 
    title(['Training Data - Output ' num2str(i)]);
    legend('Actual', 'Predicted', 'Location', 'best'); 
    grid on;
end

% Testing results
figure('Name', 'Testing Results', 'Position', [200, 200, 900, 600]);
for i = 1:output_dim
    subplot(output_dim, 1, i);
    plot(time_test, y_test_un(i,:), 'r-', 'LineWidth', 1.5); hold on;
    plot(time_test, test_pred(i,:), 'b--', 'LineWidth', 1.5);
    xlabel('Time (s)'); 
    ylabel(['Output ' num2str(i)]); 
    title(['Test Data - Output ' num2str(i)]);
    legend('Actual', 'Predicted', 'Location', 'best'); 
    grid on;
end

% Training progress
figure('Name', 'Training Progress', 'Position');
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

%% Save Model and Results
model_info = struct();
model_info.model = model;
model_info.u_min = [u1_min, u2_min, u3_min];
model_info.u_max = [u1_max, u2_max, u3_max];
model_info.y_min = [y1_min, y2_min, y3_min];
model_info.y_max = [y1_max, y2_max, y3_max];
model_info.low = low;
model_info.high = high;
model_info.num_inputs = 3;
model_info.num_outputs = 3;
model_info.metrics_train = metrics_train;
model_info.metrics_test = metrics_test;
model_info.train_loss_history = train_loss_history(1:epoch);
model_info.test_loss_history = test_loss_history(1:epoch);
model_info.stability_history = stability_history(1:epoch);

save('mimo_neuralode_model.mat', '-struct', 'model_info');
disp('Model training complete and saved to mimo_neuralode_model.mat');

%% Neural ODE Implementation
function model = createNeuralODE(input_dim, hidden_dim, output_dim)
    % Create a Neural ODE model
    model = struct();
    
    % Input layer to hidden state
    model.W1 = randn(hidden_dim, input_dim) * sqrt(2/input_dim);
    model.b1 = zeros(hidden_dim, 1);
    
    % ODE dynamics network (hidden state to derivative)
    model.W2 = randn(hidden_dim, hidden_dim) * sqrt(2/hidden_dim);
    model.b2 = zeros(hidden_dim, 1);
    
    % Hidden state to output
    model.W3 = randn(output_dim, hidden_dim) * sqrt(2/hidden_dim);
    model.b3 = zeros(output_dim, 1);
    
    % Time integration parameters
    model.t_span = [0, 1]; % Fixed integration time
end

function [loss, grads] = neuralODELoss(model, X, Y, odeOptions, lambda)
    % Forward pass through Neural ODE
    batch_size = size(X, 2);
    hidden_dim = size(model.b2, 1);
    
    % Initial state transformation
    h0 = model.W1 * X + model.b1;
    
    % Solve ODE for each sample separately (more memory efficient)
    h_final = zeros(size(h0));
    for i = 1:batch_size
        [~, H] = ode45(@(t,h) odeDynamics(t, h, model), ...
                  model.t_span, h0(:,i), odeOptions);
        h_final(:,i) = H(end,:)';
    end
    
    % Output transformation
    Y_pred = model.W3 * h_final + model.b3;
    
    % MSE loss
    mse_loss = mean(sum((Y_pred - Y).^2, 1));
    
    % Stability constraint loss
    [iss_loss, iss_grad] = neuralODEStabilityConstraint(model);
    
    % Total loss
    loss = mse_loss + lambda * iss_loss;
    
    % Backward pass (Adjoint method)
    if nargout > 1
        % Initialize gradients
        grads = struct();
        grads.W1 = zeros(size(model.W1));
        grads.b1 = zeros(size(model.b1));
        grads.W2 = zeros(size(model.W2));
        grads.b2 = zeros(size(model.b2));
        grads.W3 = zeros(size(model.W3));
        grads.b3 = zeros(size(model.b3));
        
        % Output layer gradients
        dY = 2 * (Y_pred - Y) / batch_size;
        grads.W3 = dY * h_final';
        grads.b3 = sum(dY, 2);
        
        % Backpropagate through ODE solver (sample by sample)
        dh0 = zeros(size(h0));
        for i = 1:batch_size
            % Solve adjoint ODE backward in time
            [~, A] = ode45(@(t,a) adjointDynamics(t, a, model, h_final(:,i)), ...
                      flip(model.t_span), model.W3' * dY(:,i), odeOptions);
            dh0(:,i) = A(end,:)';
        end
        
        grads.W1 = dh0 * X';
        grads.b1 = sum(dh0, 2);
        
        % Add stability constraint gradients if needed
        if lambda > 0
            fields = fieldnames(iss_grad);
            for k = 1:numel(fields)
                field = fields{k};
                if ~isempty(iss_grad.(field))
                    grads.(field) = grads.(field) + lambda * iss_grad.(field);
                end
            end
        end
    end
end


function da = adjointDynamics(~, a, model, h)
    % Adjoint dynamics function
    % Jacobian of the ODE dynamics
    J = model.W2 * diag(1 - tanh(h).^2);
    da = -J' * a;
end

function dh = combinedOdeDynamics(~, h, model, hidden_dim, batch_size)
    % Combined ODE dynamics for all batch sampleslossg
    h_matrix = reshape(h, [hidden_dim, batch_size]);
    dh_matrix = model.W2 * tanh(h_matrix) + model.b2;
    dh = dh_matrix(:);
end

function da = combinedAdjointDynamics(~, a, model, h_combined, hidden_dim, batch_size)
    % Combined adjoint dynamics
    a_matrix = reshape(a, [hidden_dim, batch_size]);
    h_matrix = reshape(h_combined, [hidden_dim, batch_size]);
    
    % Jacobian of the ODE dynamics
    J = model.W2 * diag(1 - tanh(h_matrix).^2);
    da_matrix = -J' * a_matrix;
    da = da_matrix(:);
end




function model = updateWeights(model, grads, lr)
    % Update weights with gradient descent
    fields = fieldnames(grads);
    for k = 1:numel(fields)
        field = fields{k};
        if isfield(model, field)
            model.(field) = model.(field) - lr * grads.(field);
        end
    end
end

function isStable = checkNeuralODEStability(model)
    % Check stability by examining eigenvalues of the dynamics Jacobian
    try
        % Create zero state vector
        zero_state = zeros(size(model.b2));
        
        % Compute derivative of tanh at zero (which is 1)
        tanh_derivative = 1 - tanh(zero_state).^2;
        
        % Create diagonal matrix
        D = diag(tanh_derivative);
        
        % Linearized dynamics matrix
        A = model.W2 * D;
        
        % Compute eigenvalues
        e = eig(A);
        
        % Check if all eigenvalues have negative real parts
        isStable = all(real(e) < 0);
    catch
        isStable = false;
    end
end

function [loss, grad] = neuralODEStabilityConstraint(model)
    % Stability constraint using eigenvalues
    try
        % Linearized dynamics around zero
        A = model.W2 * diag(1 - tanh(zeros(size(model.b2)).^2));
        
        % Compute eigenvalues
        e = eig(A);
        
        % Penalize positive real parts
        loss = sum(max(real(e), 0).^2);
        
        % Numerical gradient computation
        epsilon = 1e-6;
        original_W2 = model.W2;
        grad.W2 = zeros(size(original_W2));
        
        for i = 1:numel(original_W2)
            % Positive perturbation
            model.W2(i) = original_W2(i) + epsilon;
            A_plus = model.W2 * diag(1 - tanh(zeros(size(model.b2)).^2));
            e_plus = eig(A_plus);
            loss_plus = sum(max(real(e_plus), 0).^2);
            
            % Negative perturbation
            model.W2(i) = original_W2(i) - epsilon;
            A_minus = model.W2 * diag(1 - tanh(zeros(size(model.b2)).^2));
            e_minus = eig(A_minus);
            loss_minus = sum(max(real(e_minus), 0).^2);
            
            % Central difference
            grad.W2(i) = (loss_plus - loss_minus) / (2 * epsilon);
            
            % Reset
            model.W2(i) = original_W2(i);
        end
        
        % Other gradients are zero
        grad.W1 = [];
        grad.b1 = [];
        grad.b2 = [];
        grad.W3 = [];
        grad.b3 = [];
    catch
        loss = 1e6;
        grad = struct();
    end
end

function Y_pred = predictNeuralODE(model, X, odeOptions)
    % Prediction function for Neural ODE
    batch_size = size(X, 2);
    hidden_dim = size(model.b2, 1);
    output_dim = size(model.W3, 1);
    
    % Initial state transformation
    h0 = model.W1 * X + model.b1;
    
    % Initialize output
    Y_pred = zeros(output_dim, batch_size);
    
    % Solve ODE for each sample separately
    for i = 1:batch_size
        % Ensure h0 is column vector
        current_h0 = h0(:,i);
        
        % Solve ODE
        [~, H] = ode45(@(t,h) odeDynamics(t, h, model), ...
                  model.t_span, current_h0, odeOptions);
        
        % Get final state
        h_final = H(end,:)';
        
        % Ensure proper dimensions
        if size(h_final,1) ~= hidden_dim
            h_final = reshape(h_final, hidden_dim, 1);
        end
        
        % Output transformation
        Y_pred(:,i) = model.W3 * h_final + model.b3;
    end
end

function dh = odeDynamics(~, h, model)
    % ODE dynamics function with dimension checking
    hidden_dim = size(model.b2, 1);
    
    % Ensure h is column vector of correct size
    if size(h,1) ~= hidden_dim
        h = reshape(h, hidden_dim, 1);
    end
    
    % Compute dynamics
    dh = model.W2 * tanh(h) + model.b2;
    
    % Ensure output is column vector
    if size(dh,1) ~= hidden_dim
        dh = reshape(dh, hidden_dim, 1);
    end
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

function y = linear_interpolation(x, xmin, xmax, ymin, ymax)
    % Linear interpolation/normalization function
    y = ymin + (x - xmin) * (ymax - ymin) / (xmax - xmin);
end