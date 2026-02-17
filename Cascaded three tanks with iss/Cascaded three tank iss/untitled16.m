%% LSTM System Identification with δISS Stability Guarantees
% Complete implementation for MIMO tank system identification
clc; close all; clear all;
rng(42); % For reproducibility

%% ================ DATA LOADING ================
fprintf('Loading experimental tank system data...\n');

try
    load('train_data.mat');
    load('test_data.mat');
    fprintf('Data loaded successfully\n');
catch ME
    error('Failed to load data: %s\nEnsure train_data.mat and test_data.mat exist', ME.message);
end

%% ================ DATA PREPROCESSING ================
fprintf('Preprocessing data...\n');

% Extract signals
signals = {@(x)x.training.signals(1).values, @(x)x.training.signals(3).values, @(x)x.training.signals(5).values;
           @(x)x.training.signals(2).values, @(x)x.training.signals(4).values, @(x)x.training.signals(6).values};

[yy1, yy2, yy3, uu1, uu2, uu3] = cellfun(@(f)f(train), signals);

% Normalization
low = -1; high = 1;
normalize = @(x, xmin, xmax) low + (high-low)*(x-xmin)./(xmax-xmin);

u1_min = min(uu1); u1_max = max(uu1);
u2_min = min(uu2); u2_max = max(uu2);
u3_min = min(uu3); u3_max = max(uu3);
y1_min = min(yy1); y1_max = max(yy1);
y2_min = min(yy2); y2_max = max(yy2);
y3_min = min(yy3); y3_max = max(yy3);

u1 = normalize(uu1, u1_min, u1_max);
u2 = normalize(uu2, u2_min, u2_max);
u3 = normalize(uu3, u3_min, u3_max);
y1 = normalize(yy1, y1_min, y1_max);
y2 = normalize(yy2, y2_min, y2_max);
y3 = normalize(yy3, y3_min, y3_max);

% Operating points
yo = [14.29; 13.51; 16.06];
uo = [100; 0.4; 0.2];
y1o = normalize(yo(1), y1_min, y1_max);
y2o = normalize(yo(2), y2_min, y2_max);
y3o = normalize(yo(3), y3_min, y3_max);
u1o = normalize(uo(1), u1_min, u1_max);
u2o = normalize(uo(2), u2_min, u2_max);
u3o = normalize(uo(3), u3_min, u3_max);

%% ================ FEATURE ENGINEERING ================
fprintf('Creating features...\n');

% Ensure consistent lengths
min_length = min([length(y1), length(y2), length(y3), length(u1), length(u2), length(u3)]);
y1 = y1(1:min_length); y2 = y2(1:min_length); y3 = y3(1:min_length);
u1 = u1(1:min_length); u2 = u2(1:min_length); u3 = u3(1:min_length);

% Create lagged features
create_lags = @(v, vo) [vo*ones(min_length,1), [vo; v(1:end-1)], [vo; vo; v(1:end-2)]];

y1_lags = create_lags(y1, y1o);
y2_lags = create_lags(y2, y2o);
y3_lags = create_lags(y3, y3o);
u1_lags = create_lags(u1, u1o);
u2_lags = create_lags(u2, u2o);
u3_lags = create_lags(u3, u3o);

% Build feature matrix (samples 3:end to account for lags)
X = [y1_lags(3:end,1), y2_lags(3:end,1), y3_lags(3:end,1),... % y(k+1)
     y1_lags(3:end,2), y2_lags(3:end,2), y3_lags(3:end,2),... % y(k)
     y1_lags(3:end,3), y2_lags(3:end,3), y3_lags(3:end,3),... % y(k-1)
     u1_lags(3:end,2), u2_lags(3:end,2), u3_lags(3:end,2),... % u(k-1)
     u1_lags(3:end,3), u2_lags(3:end,3), u3_lags(3:end,3)]';  % u(k-2)

T = [u1_lags(3:end,1), u2_lags(3:end,1), u3_lags(3:end,1)]'; % Targets

%% ================ LSTM TRAINING ================
fprintf('Training LSTM network...\n');

% Network parameters
num_hidden_units = 20;
options = struct();
options.maxEpochs = 2000;
options.miniBatchSize = 32;
options.learningRate = 0.01;
options.lambda = 0.1;
options.verbose = true;
options.earlyStoppingPatience = 100;
options.umax = 1;

% Train network
[tank_net_stable, stability_info] = trainStableLSTM(X, T, num_hidden_units, options);

%% ================ TESTING ================
fprintf('Testing on validation data...\n');

% Extract test signals
[yy1test, yy2test, yy3test, uu1test, uu2test, uu3test] = cellfun(@(f)f(test), signals);

% Normalize test data
u1test = normalize(uu1test, u1_min, u1_max);
u2test = normalize(uu2test, u2_min, u2_max);
u3test = normalize(uu3test, u3_min, u3_max);
y1test = normalize(yy1test, y1_min, y1_max);
y2test = normalize(yy2test, y2_min, y2_max);
y3test = normalize(yy3test, y3_min, y3_max);

% Create test features
y1test_lags = create_lags(y1test, y1o);
y2test_lags = create_lags(y2test, y2o);
y3test_lags = create_lags(y3test, y3o);
u1test_lags = create_lags(u1test, u1o);
u2test_lags = create_lags(u2test, u2o);
u3test_lags = create_lags(u3test, u3o);

% Build test matrix
Xtest = [y1test_lags(3:end,1), y2test_lags(3:end,1), y3test_lags(3:end,1),...
         y1test_lags(3:end,2), y2test_lags(3:end,2), y3test_lags(3:end,2),...
         y1test_lags(3:end,3), y2test_lags(3:end,3), y3test_lags(3:end,3),...
         u1test_lags(3:end,2), u2test_lags(3:end,2), u3test_lags(3:end,2),...
         u1test_lags(3:end,3), u2test_lags(3:end,3), u3test_lags(3:end,3)]';

% Make predictions
test_pred_scaled = predictStableLSTM(tank_net_stable, Xtest);

% Denormalize predictions
unscale = @(x, xmin, xmax) xmin + (x - low).*(xmax - xmin)./(high - low);
u1_pred = unscale(test_pred_scaled(1,:)', u1_min, u1_max);
u2_pred = unscale(test_pred_scaled(2,:)', u2_min, u2_max);
u3_pred = unscale(test_pred_scaled(3,:)', u3_min, u3_max);

%% ================ VISUALIZATION ================
fprintf('Generating plots...\n');

t = test.testing.time(3:end);

figure('Position', [100, 100, 1200, 900]);
%% ================ VISUALIZATION ================
fprintf('Generating plots...\n');

t = test.testing.time(3:end);

figure('Position', [100, 100, 1200, 900]);

% Plot Input 1
subplot(3,1,1);
plot(t, u1_pred, 'b-', 'LineWidth', 1.5);
hold on;
plot(t, uu1test(3:end), 'r--', 'LineWidth', 1);
title('Input 1 Prediction vs Actual');
xlabel('Time');
ylabel('Value');
legend('Predicted', 'Actual');
grid on;

% Plot Input 2
subplot(3,1,2);
plot(t, u2_pred, 'b-', 'LineWidth', 1.5);
hold on;
plot(t, uu2test(3:end), 'r--', 'LineWidth', 1);
title('Input 2 Prediction vs Actual');
xlabel('Time');
ylabel('Value');
grid on;

% Plot Input 3
subplot(3,1,3);
plot(t, u3_pred, 'b-', 'LineWidth', 1.5);
hold on;
plot(t, uu3test(3:end), 'r--', 'LineWidth', 1);
title('Input 3 Prediction vs Actual');
xlabel('Time');
ylabel('Value');
grid on;

%% ================ FUNCTION DEFINITIONS ================

function [net, info] = trainStableLSTM(X, Y, num_hidden_units, options)
    net = initializeLSTM(num_hidden_units, size(X,1), size(Y,1));
    num_samples = size(X, 2);
    num_batches = ceil(num_samples/options.miniBatchSize);
    info.trainingLoss = zeros(options.maxEpochs, 1);
    
    for epoch = 1:options.maxEpochs
        idx = randperm(num_samples);
        epoch_loss = 0;
        
        for batch = 1:num_batches
            start_idx = (batch-1)*options.miniBatchSize + 1;
            end_idx = min(batch*options.miniBatchSize, num_samples);
            X_batch = X(:, idx(start_idx:end_idx));
            Y_batch = Y(:, idx(start_idx:end_idx));
            
            [loss, grads] = lstmForwardBackward(net, X_batch, Y_batch, options.umax, options.lambda);
            net = updateWeights(net, grads, options.learningRate);
            epoch_loss = epoch_loss + loss*(end_idx-start_idx+1)/num_samples;
        end
        
        info.trainingLoss(epoch) = epoch_loss;
        [info.isStable, info.stabilityMargin] = checkStability(net, options.umax);
        
        if options.verbose && (mod(epoch,100)==0 || epoch==1 || epoch==options.maxEpochs)
            fprintf('Epoch %4d: Loss = %.4f | Stable = %d\n', epoch, epoch_loss, info.isStable);
        end
        
        if epoch > 500 && info.isStable
            break;
        end
    end
end

function net = initializeLSTM(num_hidden, input_size, output_size)
    scale = 0.01;
    net = struct();
    net.Wf = randn(num_hidden, input_size)*scale;
    net.Wi = randn(num_hidden, input_size)*scale;
    net.Wc = randn(num_hidden, input_size)*scale;
    net.Wo = randn(num_hidden, input_size)*scale;
    net.Uf = randn(num_hidden, num_hidden)*scale;
    net.Ui = randn(num_hidden, num_hidden)*scale;
    net.Uc = randn(num_hidden, num_hidden)*scale;
    net.Uo = randn(num_hidden, num_hidden)*scale;
    net.bf = zeros(num_hidden, 1);
    net.bi = zeros(num_hidden, 1);
    net.bc = zeros(num_hidden, 1);
    net.bo = zeros(num_hidden, 1);
    net.Wy = randn(output_size, num_hidden)*scale;
    net.by = zeros(output_size, 1);
end

function [Y_pred, states] = lstmForward(net, X)
    T = size(X, 2);
    n = size(net.Wf, 1);
    h = zeros(n, T);
    c = zeros(n, T);
    f = zeros(n, T);
    i = zeros(n, T);
    o = zeros(n, T);
    c_tilde = zeros(n, T);
    h_prev = zeros(n, 1);
    c_prev = zeros(n, 1);
    
    for t = 1:T
        f(:,t) = sigmoid(net.Wf*X(:,t) + net.Uf*h_prev + net.bf);
        i(:,t) = sigmoid(net.Wi*X(:,t) + net.Ui*h_prev + net.bi);
        o(:,t) = sigmoid(net.Wo*X(:,t) + net.Uo*h_prev + net.bo);
        c_tilde(:,t) = tanh(net.Wc*X(:,t) + net.Uc*h_prev + net.bc);
        c(:,t) = f(:,t).*c_prev + i(:,t).*c_tilde(:,t);
        h(:,t) = o(:,t).*tanh(c(:,t));
        h_prev = h(:,t);
        c_prev = c(:,t);
    end
    
    Y_pred = net.Wy*h + net.by;
    states.h = h;
    states.c = c;
    states.f = f;
    states.i = i;
    states.o = o;
    states.c_tilde = c_tilde;
end

function grads = lstmBackward(net, X, Y, states)
    T = size(X, 2);
    n = size(net.Wf, 1);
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
    
    delta_h_next = zeros(n, 1);
    delta_c_next = zeros(n, 1);
    
    for t = T:-1:1
        output_error = (net.Wy*states.h(:,t) + net.by - Y(:,t));
        dy = 2*output_error/T;
        
        delta_h = net.Wy'*dy + delta_h_next;
        delta_o = delta_h.*tanh(states.c(:,t)).*dsigmoid(states.o(:,t));
        delta_c = delta_h.*states.o(:,t).*(1-tanh(states.c(:,t)).^2) + delta_c_next;
        delta_c_tilde = delta_c.*states.i(:,t).*(1-states.c_tilde(:,t).^2);
        delta_i = delta_c.*states.c_tilde(:,t).*dsigmoid(states.i(:,t));
        delta_f = delta_c.*states.c(:,t).*dsigmoid(states.f(:,t));
        
        grads.Wf = grads.Wf + delta_f*X(:,t)';
        grads.Wi = grads.Wi + delta_i*X(:,t)';
        grads.Wc = grads.Wc + delta_c_tilde*X(:,t)';
        grads.Wo = grads.Wo + delta_o*X(:,t)';
        
        if t > 1
            grads.Uf = grads.Uf + delta_f*states.h(:,t-1)';
            grads.Ui = grads.Ui + delta_i*states.h(:,t-1)';
            grads.Uc = grads.Uc + delta_c_tilde*states.h(:,t-1)';
            grads.Uo = grads.Uo + delta_o*states.h(:,t-1)';
        end
        
        grads.bf = grads.bf + delta_f;
        grads.bi = grads.bi + delta_i;
        grads.bc = grads.bc + delta_c_tilde;
        grads.bo = grads.bo + delta_o;
        
        grads.Wy = grads.Wy + dy*states.h(:,t)';
        grads.by = grads.by + dy;
        
        if t > 1
            delta_h_next = net.Uf'*delta_f + net.Ui'*delta_i + ...
                         net.Uc'*delta_c_tilde + net.Uo'*delta_o;
            delta_c_next = states.f(:,t).*delta_c;
        end
    end
end

function [loss, grads] = lstmForwardBackward(net, X, Y, umax, lambda)
    [~, states] = lstmForward(net, X);
    Y_pred = net.Wy*states.h + net.by;
    mse_loss = mean(sum((Y_pred - Y).^2, 1));
    [iss_loss, iss_grad] = issConstraint(net, umax);
    loss = mse_loss + lambda*iss_loss;
    grads = lstmBackward(net, X, Y, states);
    
    fields = fieldnames(iss_grad);
    for k = 1:numel(fields)
        if isfield(grads, fields{k})
            grads.(fields{k}) = grads.(fields{k}) + lambda*iss_grad.(fields{k});
        end
    end
end

function [loss, grad] = issConstraint(net, umax)
    [sigma_f, sigma_i, sigma_o, sigma_c] = computeSigmaBounds(net, umax);
    sigma_x = tanh(sigma_i*sigma_c/(1-sigma_f));
    
    J_f = norm(net.Uf, 2);
    J_i = norm(net.Ui, 2);
    J_c = norm(net.Uc, 2);
    alpha = J_f*(sigma_i*sigma_c)/(1-sigma_f) + sigma_i*J_c + J_i*sigma_c;
    
    score1 = -1 + sigma_f + alpha*sigma_o + 0.25*sigma_x*norm(net.Uo, 2);
    score2 = 0.25*sigma_f*sigma_x*norm(net.Uo, 2);
    
    loss = max(score1-score2, 0) + max(score2-1, 0);
    
    if loss > 0
        epsilon = 1e-5;
        grad = computeNumericalGradient(@(n)constraintLoss(n, umax), net, epsilon);
    else
        grad = struct();
        fields = {'Wf','Wi','Wc','Wo','Uf','Ui','Uc','Uo','bf','bi','bc','bo'};
        for k = 1:length(fields)
            grad.(fields{k}) = zeros(size(net.(fields{k})));
        end
    end
end

function [sigma_f, sigma_i, sigma_o, sigma_c] = computeSigmaBounds(net, umax)
    input_bound = max(umax, 1);
    sigma_f = sigmoid(norm([net.Wf, net.Uf], inf)*input_bound + norm(net.bf, inf));
    sigma_i = sigmoid(norm([net.Wi, net.Ui], inf)*input_bound + norm(net.bi, inf));
    sigma_o = sigmoid(norm([net.Wo, net.Uo], inf)*input_bound + norm(net.bo, inf));
    sigma_c = tanh(norm([net.Wc, net.Uc], inf)*input_bound + norm(net.bc, inf));
end

function loss = constraintLoss(net, umax)
    [sigma_f, sigma_i, sigma_o, sigma_c] = computeSigmaBounds(net, umax);
    sigma_x = tanh(sigma_i*sigma_c/(1-sigma_f));
    
    J_f = norm(net.Uf, 2);
    J_i = norm(net.Ui, 2);
    J_c = norm(net.Uc, 2);
    alpha = J_f*(sigma_i*sigma_c)/(1-sigma_f) + sigma_i*J_c + J_i*sigma_c;
    
    score1 = -1 + sigma_f + alpha*sigma_o + 0.25*sigma_x*norm(net.Uo, 2);
    score2 = 0.25*sigma_f*sigma_x*norm(net.Uo, 2);
    
    loss = max(score1-score2, 0) + max(score2-1, 0);
end

function grad = computeNumericalGradient(fun, net, epsilon)
    grad = struct();
    fields = fieldnames(net);
    
    for k = 1:numel(fields)
        if ~any(strcmp(fields{k}, {'Wy', 'by'}))
            original_value = net.(fields{k});
            grad.(fields{k}) = zeros(size(original_value));
            
            for idx = 1:numel(original_value)
                net.(fields{k})(idx) = original_value(idx) + epsilon;
                loss_plus = fun(net);
                
                net.(fields{k})(idx) = original_value(idx) - epsilon;
                loss_minus = fun(net);
                
                grad.(fields{k})(idx) = (loss_plus - loss_minus)/(2*epsilon);
                net.(fields{k})(idx) = original_value(idx);
            end
        else
            grad.(fields{k}) = zeros(size(net.(fields{k})));
        end
    end
end

function net = updateWeights(net, grads, learningRate)
    fields = fieldnames(grads);
    for k = 1:numel(fields)
        if isfield(net, fields{k})
            net.(fields{k}) = net.(fields{k}) - learningRate*grads.(fields{k});
        end
    end
    
    [sigma_f, ~, ~, ~] = computeSigmaBounds(net, 1);
    if sigma_f >= 1
        scale_factor = 0.95;
        fields = {'Wf','Wi','Wc','Wo','Uf','Ui','Uc','Uo'};
        for k = 1:numel(fields)
            net.(fields{k}) = net.(fields{k})*scale_factor;
        end
    end
end

function [isStable, margin] = checkStability(net, umax)
    [sigma_f, sigma_i, sigma_o, sigma_c] = computeSigmaBounds(net, umax);
    sigma_x = tanh(sigma_i*sigma_c/(1-sigma_f));
    
    J_f = norm(net.Uf, 2);
    J_i = norm(net.Ui, 2);
    J_c = norm(net.Uc, 2);
    alpha = J_f*(sigma_i*sigma_c)/(1-sigma_f) + sigma_i*J_c + J_i*sigma_c;
    
    score1 = -1 + sigma_f + alpha*sigma_o + 0.25*sigma_x*norm(net.Uo, 2);
    score2 = 0.25*sigma_f*sigma_x*norm(net.Uo, 2);
    
    isStable = (score1 < score2) && (score2 < 1);
    margin = min(score2-score1, 1-score2);
end

function Y_pred = predictStableLSTM(net, X)
    [Y_pred, ~] = lstmForward(net, X);
end

function y = sigmoid(x)
    y = 1./(1 + exp(-x));
end

function dy = dsigmoid(x)
    y = sigmoid(x);
    dy = y.*(1-y);
end