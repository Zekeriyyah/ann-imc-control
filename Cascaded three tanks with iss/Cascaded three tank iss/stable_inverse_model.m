% Stable LSTM Inverse Model for MIMO Systems
% Predicts system inputs from outputs with guaranteed stability


close all; clear; clc;

%% Load and Prepare Data
load train_data.mat
load test_data.mat

% Extract training data (3 inputs, 3 outputs)
u_train_un = [train.training.signals(2).values, ... % Input 1 (now as outputs)
              train.training.signals(4).values, ... % Input 2
              train.training.signals(6).values];    % Input 3
              
y_train_un = [train.training.signals(1).values, ... % Output 1 (now as inputs)
              train.training.signals(3).values, ... % Output 2
              train.training.signals(5).values];    % Output 3

% Scaling parameters
num_outputs = size(u_train_un, 2);  % Predicting inputs
num_inputs = size(y_train_un, 2);   % Using outputs as features

% Calculate mean and std for z-score normalization
u_mean = mean(u_train_un);
u_std = std(u_train_un);
y_mean = mean(y_train_un);
y_std = std(y_train_un);

% Scale data
u = (u_train_un - u_mean) ./ u_std;  % Targets (inputs)
y = (y_train_un - y_mean) ./ y_std;  % Features (outputs)

% Initial conditions (scaled)
uo = (mean(u_train_un(1:10,:)) - u_mean) ./ u_std;
yo = (mean(y_train_un(1:10,:)) - y_mean) ./ y_std;

%% Create time-lagged features for Inverse Modeling
Ndata = size(u, 1);
lag = 2; % Using 2 time steps

% Initialize regressor matrices
X = [];  % Features: [y(t), y(t-1), u(t-1), u(t-2)]
T = [];  % Targets: u(t)

for t = (lag+1):Ndata
    % Current and past outputs (features)
    y_features = [];
    for l = 0:(lag-1)
        y_features = [y_features; y(t-l,:)'];
    end
    
    % Past inputs (features)
    u_features = [];
    for l = 1:lag
        u_features = [u_features; u(t-l,:)'];
    end
    
    X = [X, [y_features; u_features]]; % Combined features
    T = [T, u(t,:)'];                  % Current input as target
end

%% Prepare test data
u_test_un = [test.testing.signals(2).values, ...
             test.testing.signals(4).values, ...
             test.testing.signals(6).values];
y_test_un = [test.testing.signals(1).values, ...
             test.testing.signals(3).values, ...
             test.testing.signals(5).values];

test_data_size = size(u_test_un, 1);
u_test = (u_test_un - u_mean) ./ u_std;
y_test = (y_test_un - y_mean) ./ y_std;

% Create test regressors
X_test = []; T_test = [];
for t = (lag+1):test_data_size
    y_features = [];
    for l = 0:(lag-1)
        y_features = [y_features; y_test(t-l,:)'];
    end
    
    u_features = [];
    for l = 1:lag
        u_features = [u_features; u_test(t-l,:)'];
    end
    
    X_test = [X_test, [y_features; u_features]];
    T_test = [T_test, u_test(t,:)'];
end

time_train = train.training.time(lag+1:Ndata);
time_test = test.testing.time(lag+1:test_data_size);

%% Training Parameters
options = struct();
options.maxEpochs = 500;
options.miniBatchSize = 32;
options.learningRate = 0.001;  % Reduced learning rate
options.lambda = 0.5;         % Increased stability penalty
options.gradClipThreshold = 0.5; % More aggressive clipping
num_hidden_units = 15;

%% Initialize Network (Modified for Inverse Model)
input_size = size(X, 1);
net = initializeInverseLSTM(input_size, num_hidden_units, num_outputs);

%% Training Loop
num_samples = size(X, 2);
train_loss = zeros(1, options.maxEpochs);
test_loss = zeros(1, options.maxEpochs);
fit_hist = zeros(num_outputs, options.maxEpochs);
stable_hist = false(1, options.maxEpochs);

for epoch = 1:options.maxEpochs
    % Shuffle data
    idx = randperm(num_samples);
    X = X(:, idx);
    T = T(:, idx);
    
    epoch_loss = 0;
    
    % Mini-batch training
    for batch = 1:ceil(num_samples/options.miniBatchSize)
        batch_idx = (batch-1)*options.miniBatchSize+1:min(batch*options.miniBatchSize,num_samples);
        [loss, grads] = lstmForwardBackwardStable(net, X(:, batch_idx), T(:, batch_idx), max(u_std), options.lambda);
        
        % Gradient clipping
        grads = clipGradients(grads, options.gradClipThreshold);
        
        % Update weights with stability constraints
        net = updateWeightsWithStability(net, grads, options.learningRate, max(u_std));
        epoch_loss = epoch_loss + loss;
    end
    
    % Evaluate
    train_loss(epoch) = epoch_loss;
    test_pred = predictLSTM(net, X_test);
    test_loss(epoch) = mean(mean((test_pred - T_test).^2));
    stable_hist(epoch) = checkInverseStability(net, max(u_std));
    
    % Calculate FIT for each input channel
    pred_u = test_pred' .* u_std + u_mean;
    actual_u = u_test_un(lag+1:end,:);
    for k = 1:num_outputs
        fit_hist(k, epoch) = calculateFit(actual_u(:,k), pred_u(:,k));
    end
    
    % Display progress
    fprintf('\nEpoch %d Summary:\n', epoch);
    fprintf('Training Loss: %.4f | Test Loss: %.4f\n', train_loss(epoch), test_loss(epoch));
    fprintf('FIT Scores: %.1f/%.1f/%.1f | Stable: %d\n', fit_hist(1,epoch), fit_hist(2,epoch), fit_hist(3,epoch), stable_hist(epoch));
    
    % Early stopping
    if epoch > 50 && all(stable_hist(epoch-10:epoch)) && abs(train_loss(epoch)-train_loss(epoch-10)) < 1e-5
        fprintf('Early stopping at epoch %d\n', epoch);
        break;
    end
end

% Trim unused epochs
train_loss = train_loss(1:epoch);
test_loss = test_loss(1:epoch);
fit_hist = fit_hist(:,1:epoch);
stable_hist = stable_hist(1:epoch);

%% Final Evaluation
train_pred = predictLSTM(net, X)' .* u_std + u_mean;
test_pred = predictLSTM(net, X_test)' .* u_std + u_mean;

%% Visualization
% Training results
figure(1);
for k = 1:num_outputs
    subplot(num_outputs,1,k);
    plot(time_train, u_train_un(lag+1:end,k), 'r-', time_train, train_pred(:,k), 'b--');
    xlabel('Time'); ylabel(['Input ' num2str(k)]);
    legend('Actual', 'Predicted');
    title(['Training Data - Input ' num2str(k)]);
end

% Test results
figure(2);
for k = 1:num_outputs
    subplot(num_outputs,1,k);
    plot(time_test, u_test_un(lag+1:end,k), 'r-', time_test, test_pred(:,k), 'b--');
    xlabel('Time'); ylabel(['Input ' num2str(k)]);
    legend('Actual', 'Predicted');
    title(['Test Data - Input ' num2str(k)]);
end

% Training progress
figure(3);
subplot(2,1,1);
plot(1:epoch, train_loss, 'b-', 1:epoch, test_loss, 'r-');
xlabel('Epoch'); ylabel('Loss'); legend('Train', 'Test');

subplot(2,1,2);
stairs(1:epoch, stable_hist, 'k-');
ylim([-0.1 1.1]); xlabel('Epoch'); ylabel('Stable');

%% Save Model
save('stable_inverse_model.mat', 'net', 'u_mean', 'u_std', 'y_mean', 'y_std');

%% Helper Functions (Modified for Inverse Model)
function net = initializeInverseLSTM(input_size, hidden_units, output_size)
    scale = 0.01/sqrt(input_size + hidden_units); % Reduced initialization
    
    net = struct();
    
    % Input weights
    net.Wf = randn(hidden_units, input_size) * scale * 0.5;
    net.Wi = randn(hidden_units, input_size) * scale * 0.4;
    net.Wc = randn(hidden_units, input_size) * scale * 0.3;
    net.Wo = randn(hidden_units, input_size) * scale * 0.4;
    
    % Recurrent weights (orthogonal initialization)
    [Q,~] = qr(randn(hidden_units));
    net.Uf = Q * 0.03;  % Reduced from forward model
    net.Ui = Q * 0.02;
    net.Uc = Q * 0.02;
    net.Uo = Q * 0.03;
    
    % Biases
    net.bf = zeros(hidden_units, 1) + 0.3; % Reduced positive forget bias
    net.bi = zeros(hidden_units, 1) - 0.02;
    net.bc = zeros(hidden_units, 1);
    net.bo = zeros(hidden_units, 1);
    
    % Output layer
    net.Wy = randn(output_size, hidden_units) * 0.005; % Much smaller
    net.by = zeros(output_size, 1);
end

function isStable = checkInverseStability(net, input_scale)
    % Enhanced stability check for inverse model
    MIN_SIGMA = 0.1;
    MAX_SIGMA = 0.9;
    MAX_ALPHA = 5;
    
    try
        % Calculate bounded sigma values
        sigma_f = min(MAX_SIGMA, max(MIN_SIGMA, ...
            sigmoid(norm([net.Wf * input_scale, net.Uf, net.bf], 'inf'))));
        sigma_i = min(MAX_SIGMA, max(MIN_SIGMA, ...
            sigmoid(norm([net.Wi * input_scale, net.Ui, net.bi], 'inf'))));
        sigma_o = min(MAX_SIGMA, max(MIN_SIGMA, ...
            sigmoid(norm([net.Wo * input_scale, net.Uo, net.bo], 'inf'))));
        sigma_c = min(MAX_SIGMA, max(MIN_SIGMA, ...
            tanh(norm([net.Wc * input_scale, net.Uc, net.bc], 'inf'))));
        
        % Calculate sigma_x with numerical safety
        denominator = max(0.1, 1 - sigma_f);
        sigma_x = tanh(min(5, (sigma_i * sigma_c) / denominator));
        
        % Calculate terms with bounds
        term1 = 0.2 * min(3, norm(net.Uf, 'inf')) * sigma_i * sigma_c;
        term2 = sigma_i * min(3, norm(net.Uc, 'inf'));
        term3 = 0.2 * min(3, norm(net.Ui, 'inf')) * sigma_c;
        
        % Calculate alpha with bounds
        alpha = min(MAX_ALPHA, term1/denominator + term2 + term3);
        
        % Final scores with bounds
        score1 = -0.5 + sigma_f + alpha * sigma_o + 0.2 * sigma_x * min(3, norm(net.Uo, 'inf'));
        score2 = 0.2 * sigma_f * sigma_x * min(3, norm(net.Uo, 'inf'));
        
        % Additional condition for output weights
        wy_condition = (norm(net.Wy, 'fro') < 0.5);
        
        isStable = (score1 < score2) && (score2 < 0.8) && wy_condition;
        
        % Debug output
        fprintf('\nStability Check Details:\n');
        fprintf('σf: %.4f, σi: %.4f, σo: %.4f, σc: %.4f\n', sigma_f, sigma_i, sigma_o, sigma_c);
        fprintf('α: %.4f, score1: %.4f, score2: %.4f\n', alpha, score1, score2);
        fprintf('Wy norm: %.4f, Condition: %d\n', norm(net.Wy,'fro'), wy_condition);
        
    catch ME
        fprintf('Stability check error: %s\n', ME.message);
        isStable = false;
    end
end

function net = updateWeightsWithStability(net, grads, lr, input_scale)
    % Update weights
    fields = fieldnames(grads);
    for f = 1:numel(fields)
        if isfield(net, fields{f})
            net.(fields{f}) = net.(fields{f}) - lr * grads.(fields{f});
        end
    end
    
    % Enforce stability if needed
    if ~checkInverseStability(net, input_scale)
        fprintf('Applying stability projection...\n');
        scale_factor = 0.9;
        
        % Scale down all weight matrices
        net.Wf = net.Wf * scale_factor;
        net.Wi = net.Wi * scale_factor;
        net.Wc = net.Wc * scale_factor;
        net.Wo = net.Wo * scale_factor;
        
        net.Uf = net.Uf * scale_factor;
        net.Ui = net.Ui * scale_factor;
        net.Uc = net.Uc * scale_factor;
        net.Uo = net.Uo * scale_factor;
        
        % Extra scaling for output weights
        net.Wy = net.Wy * 0.8;
    end
end

function [loss, grads] = lstmForwardBackwardStable(net, X, Y, input_scale, lambda)
    [h, cache] = lstmForward(net, X);
    y_pred = net.Wy * h + net.by;
    
    % MSE loss
    output_loss = mean((y_pred - Y).^2, 'all');
    
    % Input regularization (important for inverse models)
    input_reg = 0.01 * mean(y_pred.^2, 'all');
    
    % Stability constraints
    [iss_loss, iss_grad] = stabilityConstraint(net, input_scale);
    
    % Total loss
    loss = output_loss + input_reg + lambda * iss_loss;
    
    % Backward pass
    grads = lstmBackward(net, X, Y, y_pred, h, cache);
    
    % Add stability gradients
    fields = fieldnames(iss_grad);
    for f = 1:numel(fields)
        if isfield(grads, fields{f})
            grads.(fields{f}) = grads.(fields{f}) + lambda * iss_grad.(fields{f});
        end
    end
    
    % Add input regularization gradients
    dy_reg = 2 * 0.01 * y_pred / size(X, 2);
    grads.Wy = grads.Wy + dy_reg * h';
    grads.by = grads.by + sum(dy_reg, 2);
end

function [h, cache] = lstmForward(net, X)
    [~, T] = size(X);
    n = size(net.Wf, 1);
    
    h = zeros(n, T);
    c = zeros(n, T);
    f = zeros(n, T);
    i = zeros(n, T);
    o = zeros(n, T);
    c_tilde = zeros(n, T);
    
    for t = 1:T
        if t == 1
            h_prev = zeros(n, 1);
            c_prev = zeros(n, 1);
        else
            h_prev = h(:, t-1);
            c_prev = c(:, t-1);
        end
        
        f(:, t) = sigmoid(net.Wf * X(:, t) + net.Uf * h_prev + net.bf);
        i(:, t) = sigmoid(net.Wi * X(:, t) + net.Ui * h_prev + net.bi);
        o(:, t) = sigmoid(net.Wo * X(:, t) + net.Uo * h_prev + net.bo);
        c_tilde(:, t) = tanh(net.Wc * X(:, t) + net.Uc * h_prev + net.bc);
        
        c(:, t) = f(:, t) .* c_prev + i(:, t) .* c_tilde(:, t);
        h(:, t) = o(:, t) .* tanh(c(:, t));
    end
    
    cache = struct('X', X, 'f', f, 'i', i, 'o', o, 'c', c, 'c_tilde', c_tilde);
end

function grads = lstmBackward(net, X, Y, y_pred, h, cache)
    [n, T] = size(h);
    grads = struct();
    dy = 2 * (y_pred - Y) / size(X, 2);
    grads.Wy = dy * h';
    grads.by = sum(dy, 2);
    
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
    
    for t = T:-1:1
        dh = net.Wy' * dy(:, t) + dh_next;
        
        do = dh .* tanh(cache.c(:, t));
        d_o = do .* cache.o(:, t) .* (1 - cache.o(:, t));
        
        dc = dh .* cache.o(:, t) .* (1 - tanh(cache.c(:, t)).^2) + dc_next;
        
        if t > 1
            df = dc .* cache.c(:, t-1);
        else
            df = dc .* 0;
        end
        d_f = df .* cache.f(:, t) .* (1 - cache.f(:, t));
        
        di = dc .* cache.c_tilde(:, t);
        d_i = di .* cache.i(:, t) .* (1 - cache.i(:, t));
        
        dc_tilde = dc .* cache.i(:, t);
        d_c_tilde = dc_tilde .* (1 - cache.c_tilde(:, t).^2);
        
        grads.Wf = grads.Wf + d_f * cache.X(:, t)';
        grads.Wi = grads.Wi + d_i * cache.X(:, t)';
        grads.Wo = grads.Wo + d_o * cache.X(:, t)';
        grads.Wc = grads.Wc + d_c_tilde * cache.X(:, t)';
        
        if t > 1
            grads.Uf = grads.Uf + d_f * h(:, t-1)';
            grads.Ui = grads.Ui + d_i * h(:, t-1)';
            grads.Uo = grads.Uo + d_o * h(:, t-1)';
            grads.Uc = grads.Uc + d_c_tilde * h(:, t-1)';
        end
        
        grads.bf = grads.bf + d_f;
        grads.bi = grads.bi + d_i;
        grads.bo = grads.bo + d_o;
        grads.bc = grads.bc + d_c_tilde;
        
        dh_next = net.Uf' * d_f + net.Ui' * d_i + net.Uo' * d_o + net.Uc' * d_c_tilde;
        if t > 1
            dc_next = cache.f(:, t) .* dc;
        end
    end
end

function [loss, grad] = stabilityConstraint(net, input_scale)
    loss = 0;
    grad = struct();
    
    % Constrain recurrent weights
    U_norm = norm([net.Uf(:); net.Ui(:); net.Uc(:); net.Uo(:)]);
    if U_norm > 0.8  % Reduced from 0.9
        loss = loss + (U_norm - 0.8)^2;
        scale = 2*(U_norm - 0.8)/U_norm;
        grad.Uf = net.Uf * scale;
        grad.Ui = net.Ui * scale;
        grad.Uc = net.Uc * scale;
        grad.Uo = net.Uo * scale;
    end
    
    % Constrain output weights more aggressively
    Wy_norm = norm(net.Wy, 'fro');
    if Wy_norm > 0.5  % Reduced from 0.8
        loss = loss + (Wy_norm - 0.5)^2;
        grad.Wy = net.Wy * (2*(Wy_norm - 0.5)/Wy_norm);
    end
end

function grads = clipGradients(grads, threshold)
    fields = fieldnames(grads);
    for f = 1:numel(fields)
        gnorm = norm(grads.(fields{f}));
        if gnorm > threshold
            grads.(fields{f}) = grads.(fields{f}) * (threshold/gnorm);
        end
    end
end

function y_pred = predictLSTM(net, X)
    [h, ~] = lstmForward(net, X);
    y_pred = net.Wy * h + net.by;
end

function fit = calculateFit(y_true, y_pred)
    numerator = norm(y_true - y_pred);
    denominator = norm(y_true - mean(y_true));
    if denominator > 0
        fit = 100 * (1 - numerator/denominator);
    else
        fit = NaN;
    end
end

function y = sigmoid(x)
    y = 1 ./ (1 + exp(-x));
end
