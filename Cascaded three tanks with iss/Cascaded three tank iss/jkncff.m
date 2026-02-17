% LSTM Inverse Model with ISS Stability
% Maintains original data structure and scaling approach
% Implements inverse modeling with stability guarantees

close all; clear all; clc;

%% Load Data (same structure as original)
load train_data.mat
load test_data.mat

% Extract data in original format
yy1 = train.training.signals(1).values;
yy2 = train.training.signals(3).values;
yy3 = train.training.signals(5).values;

uu1 = train.training.signals(2).values;
uu2 = train.training.signals(4).values;
uu3 = train.training.signals(6).values;

yy1test = test.testing.signals(1).values;
yy2test = test.testing.signals(3).values;
yy3test = test.testing.signals(5).values;

uu1test = test.testing.signals(2).values;
uu2test = test.testing.signals(4).values;
uu3test = test.testing.signals(6).values;

%% Scaling (original approach)
low = -1; high = 1;

u1_min = min(uu1); u2_min = min(uu2); u3_min = min(uu3);
u1_max = max(uu1); u2_max = max(uu2); u3_max = max(uu3);

y1_min = min(yy1); y2_min = min(yy2); y3_min = min(yy3);
y1_max = max(yy1); y2_max = max(yy2); y3_max = max(yy3);

% Scale training data
u1 = linear_interpolation(uu1, u1_min, u1_max, low, high);
u2 = linear_interpolation(uu2, u2_min, u2_max, low, high);
u3 = linear_interpolation(uu3, u3_min, u3_max, low, high);

y1 = linear_interpolation(yy1, y1_min, y1_max, low, high);
y2 = linear_interpolation(yy2, y2_min, y2_max, low, high);
y3 = linear_interpolation(yy3, y3_min, y3_max, low, high);

% Scale test data
u1test = linear_interpolation(uu1test, min(uu1test), max(uu1test), low, high);
u2test = linear_interpolation(uu2test, min(uu2test), max(uu2test), low, high);
u3test = linear_interpolation(uu3test, min(uu3test), max(uu3test), low, high);

y1test = linear_interpolation(yy1test, min(yy1test), max(yy1test), low, high);
y2test = linear_interpolation(yy2test, min(yy2test), max(yy2test), low, high);
y3test = linear_interpolation(yy3test, min(yy3test), max(yy3test), low, high);

%% Steady-state initialization (original approach)
yo = [14.29; 13.51; 16.06];
uo = [100; 0.4; 0.2]; 

% Scale steady-state values
u1o = linear_interpolation(uo(1), u1_min, u1_max, low, high);
u2o = linear_interpolation(uo(2), u2_min, u2_max, low, high);
u3o = linear_interpolation(uo(3), u3_min, u3_max, low, high);

y1o = linear_interpolation(yo(1), y1_min, y1_max, low, high);
y2o = linear_interpolation(yo(2), y2_min, y2_max, low, high);
y3o = linear_interpolation(yo(3), y3_min, y3_max, low, high);

%% Create lagged dataset for inverse model
Ntrain = length(u1);
Ntest = length(u1test);

% For output 1
u1_2 = [u1o, u1o, u1(1:Ntrain-2-1)'];  
u1_1 = [u1o, u1(1:Ntrain-1-1)'];
y1_2 = [y1o, y1o, y1(1:Ntrain-2-1)'];
y1_1 = [y1o, y1(1:Ntrain-1-1)'];

% For output 2
u2_2 = [u2o, u2o, u2(1:Ntrain-2-1)'];  
u2_1 = [u2o, u2(1:Ntrain-1-1)'];
y2_2 = [y2o, y2o, y2(1:Ntrain-2-1)'];
y2_1 = [y2o, y2(1:Ntrain-1-1)'];

% For output 3
u3_2 = [u3o, u3o, u3(1:Ntrain-2-1)'];  
u3_1 = [u3o, u3(1:Ntrain-1-1)'];
y3_2 = [y3o, y3o, y3(1:Ntrain-2-1)'];
y3_1 = [y3o, y3(1:Ntrain-1-1)'];

% Current outputs
y1k = y1(1:Ntrain-1)';
y2k = y2(1:Ntrain-1)';
y3k = y3(1:Ntrain-1)';

% Next step outputs (inputs for inverse model)
y1plus = y1(2:Ntrain)';
y2plus = y2(2:Ntrain)';
y3plus = y3(2:Ntrain)';

%% Prepare input/output for inverse model with ISS constraints
X_inv = [y1plus; y2plus; y3plus; y1k; y2k; y3k; y1_1; y2_1; y3_1; y1_2; y2_2; y3_2];
T_inv = [u1(1:Ntrain-1)'; u2(1:Ntrain-1)'; u3(1:Ntrain-1)'];

%% Training Parameters with ISS constraints
options = struct();
options.maxEpochs = 500;
options.miniBatchSize = 64;
options.learningRate = 0.005;
options.lambda = 0.02; % Stability penalty weight
options.gradClipThreshold = 1.0;
num_hidden_units = 15;

%% Initialize Network with ISS-aware initialization
net = initializeMIMOLSTM(size(X_inv,1), num_hidden_units, size(T_inv,1));

%% Training Loop with ISS constraints
num_samples = size(X_inv, 2);
num_batches = ceil(num_samples / options.miniBatchSize);

train_loss_history = zeros(1, options.maxEpochs);
test_loss_history = zeros(1, options.maxEpochs);
stability_history = false(1, options.maxEpochs);

for epoch = 1:options.maxEpochs
    % Shuffle data
    idx = randperm(num_samples);
    X_inv = X_inv(:, idx);
    T_inv = T_inv(:, idx);
    
    epoch_loss = 0;
    
    for batch = 1:num_batches
        % Get batch
        start_idx = (batch-1)*options.miniBatchSize + 1;
        end_idx = min(batch*options.miniBatchSize, num_samples);
        
        X_batch = X_inv(:, start_idx:end_idx);
        T_batch = T_inv(:, start_idx:end_idx);
        
        % Forward and backward pass with ISS penalty
       input_scale = max(abs([u1_min, u1_max]))/2;
lambda = options.lambda;
[loss, grads, states] = lstmForwardBackward(net, X_batch, T_batch, input_scale, lambda);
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
        net = updateWeightsWithStability(net, grads, options.learningRate, max(abs([u1_min, u1_max])/2));
        
        epoch_loss = epoch_loss + loss * (end_idx - start_idx + 1) / num_samples;
    end
    
    % Check and record stability
    isStable = checkStability(net, max(abs([u1_min, u1_max])/2));
    stability_history(epoch) = isStable;
    
    % Store training loss
    train_loss_history(epoch) = epoch_loss;
    
    % Display progress
    if mod(epoch, 10) == 0 || epoch == 1
        fprintf('Epoch %d/%d - Loss: %.4f | Stable: %d\n', ...
                epoch, options.maxEpochs, epoch_loss, isStable);
    end
    
    % Early stopping if stable and loss plateaus
    if epoch > 20 && isStable && abs(train_loss_history(epoch)-train_loss_history(epoch-20)) < 1e-5
        fprintf('Early stopping at epoch %d\n', epoch);
        break;
    end
end

%% Prepare Test Data (original structure)
u1_2test = [u1o, u1o, u1test(1:Ntest-2-1)'];  
u1_1test = [u1o, u1test(1:Ntest-1-1)'];
y1_2test = [y1o, y1o, y1test(1:Ntest-2-1)'];
y1_1test = [y1o, y1test(1:Ntest-1-1)'];

u2_2test = [u2o, u2o, u2test(1:Ntest-2-1)'];  
u2_1test = [u2o, u2test(1:Ntest-1-1)'];
y2_2test = [y2o, y2o, y2test(1:Ntest-2-1)'];
y2_1test = [y2o, y2test(1:Ntest-1-1)'];

u3_2test = [u3o, u3o, u3test(1:Ntest-2-1)'];  
u3_1test = [u3o, u3test(1:Ntest-1-1)'];
y3_2test = [y3o, y3o, y3test(1:Ntest-2-1)'];
y3_1test = [y3o, y3test(1:Ntest-1-1)'];

y1k_test = y1test(1:Ntest-1)';
y2k_test = y2test(1:Ntest-1)';
y3k_test = y3test(1:Ntest-1)';

y1plus_test = y1test(2:Ntest)';
y2plus_test = y2test(2:Ntest)';
y3plus_test = y3test(2:Ntest)';

Xtest_inv = [y1plus_test; y2plus_test; y3plus_test; y1k_test; y2k_test; y3k_test; ...
             y1_1test; y2_1test; y3_1test; y1_2test; y2_2test; y3_2test];
Ttest_inv = [u1test(1:Ntest-1)'; u2test(1:Ntest-1)'; u3test(1:Ntest-1)'];

%% Test Inverse Model
pred_u_scaled = predictStableLSTM(net, Xtest_inv);

% Unscale predictions
pred_u1 = linear_interpolation(pred_u_scaled(1,:), low, high, u1_min, u1_max);
pred_u2 = linear_interpolation(pred_u_scaled(2,:), low, high, u2_min, u2_max);
pred_u3 = linear_interpolation(pred_u_scaled(3,:), low, high, u3_min, u3_max);

% Unscale actual values
actual_u1 = linear_interpolation(Ttest_inv(1,:), low, high, u1_min, u1_max);
actual_u2 = linear_interpolation(Ttest_inv(2,:), low, high, u2_min, u2_max);
actual_u3 = linear_interpolation(Ttest_inv(3,:), low, high, u3_min, u3_max);

%% Plot Results (original style)
t = test.testing.time(1:length(pred_u1));

figure;
subplot(3,1,1);
plot(t, pred_u1, 'k-', t, actual_u1, ':r', 'LineWidth', 1.5);
ylabel('u1'); legend('Predicted', 'Actual'); grid on;

subplot(3,1,2);
plot(t, pred_u2, 'k-', t, actual_u2, ':r', 'LineWidth', 1.5);
ylabel('u2'); legend('Predicted', 'Actual'); grid on;

subplot(3,1,3);
plot(t, pred_u3, 'k-', t, actual_u3, ':r', 'LineWidth', 1.5);
ylabel('u3'); xlabel('Time'); 
legend('Predicted', 'Actual'); grid on;

%% Training Progress Plot
figure;
subplot(2,1,1);
plot(1:epoch, train_loss_history(1:epoch), 'b-', 'LineWidth', 1.5);
xlabel('Epoch'); ylabel('Loss (MSE)'); title('Training Progress');
grid on;

subplot(2,1,2);
stairs(1:epoch, stability_history(1:epoch), 'k-', 'LineWidth', 1.5);
xlabel('Epoch'); ylabel('Stable (1/0)'); 
title('Stability Over Time'); grid on;
ylim([-0.1 1.1]);

%% Save Model for Simulink
save('inverse_model_iss.mat', 'net', 'u1_min', 'u1_max', 'u2_min', 'u2_max', ...
     'u3_min', 'u3_max', 'y1_min', 'y1_max', 'y2_min', 'y2_max', 'y3_min', 'y3_max', ...
     'low', 'high', 'uo', 'yo', 'train_loss_history', 'stability_history');

%% Stability Verification
if checkStability(net, max(abs([u1_min, u1_max])/2))
    disp('Inverse model is δISS stable!');
    % Additional stability analysis
    sigma_f = sigmoid(norm(net.Wf * max(abs([u1_min, u1_max])/2, net.Uf, net.bf, 'inf')));
    sigma_i = sigmoid(norm(net.Wi * max(abs([u1_min, u1_max])/2, net.Ui, net.bi, 'inf')));
    sigma_o = sigmoid(norm(net.Wo * max(abs([u1_min, u1_max])/2, net.Uo, net.bo, 'inf')));
    sigma_c = tanh(norm(net.Wc * max(abs([u1_min, u1_max])/2, net.Uc, net.bc, 'inf')));
    
    fprintf('Stability parameters:\n');
    fprintf('  σ_f: %.4f\n', sigma_f);
    fprintf('  σ_i: %.4f\n', sigma_i);
    fprintf('  σ_o: %.4f\n', sigma_o);
    fprintf('  σ_c: %.4f\n', sigma_c);
else
    disp('Inverse model is not δISS stable.');
end

%% Helper Functions (including original linear_interpolation)
function y = linear_interpolation(x, xmin, xmax, ymin, ymax)
    y = ymin + ((x - xmin) * (ymax - ymin)) / (xmax - xmin);
end

function net = initializeMIMOLSTM(input_size, hidden_units, output_size)
    % Initialize with ISS-friendly weights
    net = struct();
    scale = sqrt(1/(input_size + hidden_units)); % More conservative initialization
    
    % Input weights
    net.Wf = randn(hidden_units, input_size) * scale;
    net.Wi = randn(hidden_units, input_size) * scale;
    net.Wc = randn(hidden_units, input_size) * scale;
    net.Wo = randn(hidden_units, input_size) * scale;
    
    % Recurrent weights (initialized to be smaller)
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
    
    % Forward pass through time
    for t = 1:T
        if t == 1
            h_prev = zeros(n, 1);
            c_prev = zeros(n, 1);
        else
            h_prev = h(:, t-1);
            c_prev = c(:, t-1);
        end
        
        % LSTM gates
        f(:, t) = sigmoid(net.Wf * X(:, t) + net.Uf * h_prev + net.bf);
        i(:, t) = sigmoid(net.Wi * X(:, t) + net.Ui * h_prev + net.bi);
        o(:, t) = sigmoid(net.Wo * X(:, t) + net.Uo * h_prev + net.bo);
        c_tilde(:, t) = tanh(net.Wc * X(:, t) + net.Uc * h_prev + net.bc);
        
        % Cell state
        c(:, t) = f(:, t) .* c_prev + i(:, t) .* c_tilde(:, t);
        
        % Hidden state
        h(:, t) = o(:, t) .* tanh(c(:, t));
    end
    
    % Output
    y_pred = net.Wy * h + net.by;
    
    % MSE loss
    mse_loss = mean(sum((y_pred - Y).^2, 1));
    
    % δISS constraint loss
    [iss_loss, iss_grad] = issConstraint(net, input_scale);
    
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
    dc_next = zeros(n, 1);
    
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
        
        % Output gate
        do = dh .* tanh(c(:, t));
        d_o = do .* o(:, t) .* (1 - o(:, t));
        
        % Cell state gradient
        dc = dh .* o(:, t) .* (1 - tanh(c(:, t)).^2) + dc_next;
        
        % Forget gate
        if t > 1
            df = dc .* c(:, t-1);
        else
            df = dc .* zeros(size(c(:, 1)));
        end
        d_f = df .* f(:, t) .* (1 - f(:, t));
        
        % Input gate
        di = dc .* c_tilde(:, t);
        d_i = di .* i(:, t) .* (1 - i(:, t));
        
        % Cell input
        dc_tilde = dc .* i(:, t);
        d_c_tilde = dc_tilde .* (1 - c_tilde(:, t).^2);
        
        % Input weights
        grads.Wf = grads.Wf + d_f * X(:, t)';
        grads.Wi = grads.Wi + d_i * X(:, t)';
        grads.Wo = grads.Wo + d_o * X(:, t)';
        grads.Wc = grads.Wc + d_c_tilde * X(:, t)';
        
        % Recurrent weights
        if t > 1
            grads.Uf = grads.Uf + d_f * h(:, t-1)';
            grads.Ui = grads.Ui + d_i * h(:, t-1)';
            grads.Uo = grads.Uo + d_o * h(:, t-1)';
            grads.Uc = grads.Uc + d_c_tilde * h(:, t-1)';
        end
        
        % Biases
        grads.bf = grads.bf + d_f;
        grads.bi = grads.bi + d_i;
        grads.bo = grads.bo + d_o;
        grads.bc = grads.bc + d_c_tilde;
        
        % Previous gradients
        dh_next = net.Uf' * d_f + net.Ui' * d_i + net.Uo' * d_o + net.Uc' * d_c_tilde;
        if t > 1
            dc_next = f(:, t) .* dc;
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
    states.c = c;
end

function net = updateWeightsWithStability(net, grads, lr, input_scale)
    % Update weights with gradient descent and stability projection
    fields = fieldnames(grads);
    for k = 1:numel(fields)
        field = fields{k};
        if ~isempty(grads.(field))
            net.(field) = net.(field) - lr * grads.(field);
        end
    end
    
    % Project weights to satisfy δISS constraints if needed
    if ~checkStability(net, input_scale)
        % More aggressive scaling for stability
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
    % Check δISS condition with numerical safety
    try
        sigma_f = sigmoid(norm([net.Wf * input_scale, net.Uf, net.bf], 'inf'));
        sigma_i = sigmoid(norm([net.Wi * input_scale, net.Ui, net.bi], 'inf'));
        sigma_o = sigmoid(norm([net.Wo * input_scale, net.Uo, net.bo], 'inf'));
        sigma_c = tanh(norm([net.Wc * input_scale, net.Uc, net.bc], 'inf'));
        
        if (1 - sigma_f) < eps
            sigma_x = 1;
        else
            sigma_x = tanh(sigma_i * sigma_c / (1 - sigma_f));
        end
        
        term1 = 0.25 * norm(net.Uf, 'inf') * sigma_i * sigma_c;
        term2 = sigma_i * norm(net.Uc, 'inf');
        term3 = 0.25 * norm(net.Ui, 'inf') * sigma_c;
        
        if (1 - sigma_f) < eps
            alpha = term2 + term3;
        else
            alpha = term1/(1 - sigma_f) + term2 + term3;
        end
        
        score1 = -1 + sigma_f + alpha * sigma_o + 0.25 * sigma_x * norm(net.Uo, 'inf');
        score2 = 0.25 * sigma_f * sigma_x * norm(net.Uo, 'inf');
        
        isStable = (score1 < score2) && (score2 < 1);
    catch
        isStable = false;
    end
end

function y_pred = predictStableLSTM(net, X)
    % Make predictions with the stable LSTM
    T = size(X, 2);
    n = size(net.Wf, 1);
    
    h = zeros(n, 1);
    c = zeros(n, 1);
    y_pred = zeros(size(net.Wy,1), T);
    
    for t = 1:T
        % LSTM gates
        f = sigmoid(net.Wf * X(:, t) + net.Uf * h + net.bf);
        i = sigmoid(net.Wi * X(:, t) + net.Ui * h + net.bi);
        o = sigmoid(net.Wo * X(:, t) + net.Uo * h + net.bo);
        c_tilde = tanh(net.Wc * X(:, t) + net.Uc * h + net.bc);
        
        % Cell state
        c = f .* c + i .* c_tilde;
        
        % Hidden state
        h = o .* tanh(c);
        
        % Output
        y_pred(:,t) = net.Wy * h + net.by;
    end
end

function [loss, grad] = issConstraint(net, input_scale)
    % Simplified δISS constraint calculation
    try
        sigma_f = sigmoid(norm([net.Wf * input_scale, net.Uf, net.bf], 'inf'));
        sigma_i = sigmoid(norm([net.Wi * input_scale, net.Ui, net.bi], 'inf'));
        sigma_o = sigmoid(norm([net.Wo * input_scale, net.Uo, net.bo], 'inf'));
        sigma_c = tanh(norm([net.Wc * input_scale, net.Uc, net.bc], 'inf'));
        
        if (1 - sigma_f) < eps
            sigma_x = 1;
        else
            sigma_x = tanh(sigma_i * sigma_c / (1 - sigma_f));
        end
        
        term1 = 0.25 * norm(net.Uf, 'inf') * sigma_i * sigma_c;
        term2 = sigma_i * norm(net.Uc, 'inf');
        term3 = 0.25 * norm(net.Ui, 'inf') * sigma_c;
        
        if (1 - sigma_f) < eps
            alpha = term2 + term3;
        else
            alpha = term1/(1 - sigma_f) + term2 + term3;
        end
        
        score1 = -1 + sigma_f + alpha * sigma_o + 0.25 * sigma_x * norm(net.Uo, 'inf');
        score2 = 0.25 * sigma_f * sigma_x * norm(net.Uo, 'inf');
        
        % Penalize violations
        loss = max(score1 - score2, 0) + max(score2 - 1, 0);
        
        % Initialize empty gradients
        grad = struct();
    catch
        loss = 1e6; % Large penalty if calculation fails
        grad = struct();
    end
end

function y = sigmoid(x)
    y = 1 ./ (1 + exp(-x));
end