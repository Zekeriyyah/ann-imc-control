% Stable LSTM Inverse Model with Advanced Stability Checking
function stable_inverse_model_advanced()
close all; clear; clc;

%% Load and Prepare Data
load train_data.mat
load test_data.mat

% Data extraction and preprocessing
u_train_un = [train.training.signals(2).values, train.training.signals(4).values, train.training.signals(6).values];
y_train_un = [train.training.signals(1).values, train.training.signals(3).values, train.training.signals(5).values];

% Normalization
u_mean = mean(u_train_un); u_std = std(u_train_un);
y_mean = mean(y_train_un); y_std = std(y_train_un);
u = (u_train_un - u_mean) ./ u_std;
y = (y_train_un - y_mean) ./ y_std;

%% Create time-lagged features
lag = 2;
[X, T] = createTimeLaggedFeatures(u, y, lag);

%% Prepare test data
[u_test, y_test, X_test, T_test, time_train, time_test] = prepareTestData(test, u_mean, u_std, y_mean, y_std, lag);

%% Training Parameters
options = struct();
options.maxEpochs = 500;
options.miniBatchSize = 32;
options.learningRate = 0.005;
options.lambda = 0.1;
options.gradClipThreshold = 1.0;
num_hidden_units = 15;

%% Initialize Network
input_size = size(X, 1);
net = initializeStableNetwork(input_size, num_hidden_units, size(T, 1));

%% Training Loop
[train_loss, test_loss, fit_hist, stable_hist, net] = trainModel(net, X, T, X_test, T_test, u_test, y_test, u_std, u_mean, lag, options);

%% Visualization and Saving
visualizeResults(train_loss, test_loss, stable_hist, fit_hist, time_train, time_test, u_train_un, u_test_un, net, X, X_test, u_std, u_mean, lag);
save('stable_inverse_model_advanced.mat', 'net', 'u_mean', 'u_std', 'y_mean', 'y_std');

end

%% Core Functions
function [X, T] = createTimeLaggedFeatures(u, y, lag)
    Ndata = size(u, 1);
    X = []; T = [];
    for t = (lag+1):(Ndata-1)
        y_features = []; u_features = [];
        for l = 0:lag
            y_features = [y_features; y(t-l,:)'];
            u_features = [u_features; u(t-l,:)'];
        end
        X = [X, [y_features; u_features]];
        T = [T, u(t+1,:)'];
    end
end

function [u_test, y_test, X_test, T_test, time_train, time_test] = prepareTestData(test, u_mean, u_std, y_mean, y_std, lag)
    u_test_un = [test.testing.signals(2).values, test.testing.signals(4).values, test.testing.signals(6).values];
    y_test_un = [test.testing.signals(1).values, test.testing.signals(3).values, test.testing.signals(5).values];
    
    u_test = (u_test_un - u_mean) ./ u_std;
    y_test = (y_test_un - y_mean) ./ y_std;
    
    X_test = []; T_test = [];
    for t = (lag+1):(size(u_test,1)-1)
        y_features = []; u_features = [];
        for l = 0:lag
            y_features = [y_features; y_test(t-l,:)'];
            u_features = [u_features; u_test(t-l,:)'];
        end
        X_test = [X_test, [y_features; u_features]];
        T_test = [T_test, u_test(t+1,:)'];
    end
    
    time_train = test.testing.time(lag+2:size(u_test,1));
    time_test = test.testing.time(lag+2:size(u_test,1));
end

function [train_loss, test_loss, fit_hist, stable_hist, net] = trainModel(net, X, T, X_test, T_test, u_test, y_test, u_std, u_mean, lag, options)
    num_samples = size(X, 2);
    train_loss = zeros(1, options.maxEpochs);
    test_loss = zeros(1, options.maxEpochs);
    fit_hist = zeros(size(T,1), options.maxEpochs);
    stable_hist = false(1, options.maxEpochs);
    
    for epoch = 1:options.maxEpochs
        % Shuffle and train
        idx = randperm(num_samples);
        [net, epoch_loss] = trainEpoch(net, X(:,idx), T(:,idx), u_std, options);
        
        % Evaluate
        [train_loss, test_loss, fit_hist, stable_hist] = evaluateModel(...
            net, epoch, train_loss, test_loss, fit_hist, stable_hist, ...
            X, T, X_test, T_test, u_test, y_test, u_std, u_mean, lag, epoch_loss);
        
        % Early stopping
        if checkEarlyStop(epoch, stable_hist, train_loss)
            break;
        end
    end
    
    % Trim unused epochs
    train_loss = train_loss(1:epoch);
    test_loss = test_loss(1:epoch);
    fit_hist = fit_hist(:,1:epoch);
    stable_hist = stable_hist(1:epoch);
end

function [net, epoch_loss] = trainEpoch(net, X, T, input_scale, options)
    epoch_loss = 0;
    num_samples = size(X, 2);
    
    for batch = 1:ceil(num_samples/options.miniBatchSize)
        batch_idx = (batch-1)*options.miniBatchSize+1:min(batch*options.miniBatchSize,num_samples);
        [loss, grads] = lstmForwardBackwardStable(net, X(:, batch_idx), T(:, batch_idx), input_scale, options.lambda);
        grads = clipGradients(grads, options.gradClipThreshold);
        net = updateWeights(net, grads, options.learningRate);
        epoch_loss = epoch_loss + loss;
    end
end

function [train_loss, test_loss, fit_hist, stable_hist] = evaluateModel(...
    net, epoch, train_loss, test_loss, fit_hist, stable_hist, ...
    X, T, X_test, T_test, u_test, y_test, u_std, u_mean, lag, epoch_loss)
    
    train_loss(epoch) = epoch_loss;
    test_pred = predictLSTM(net, X_test);
    test_loss(epoch) = mean(mean((test_pred - T_test).^2));
    
    % Advanced stability check with detailed reporting
    stable_hist(epoch) = checkStability(net, max(u_std));
    
    % Calculate FIT scores
    pred_u = test_pred' .* u_std + u_mean;
    actual_u = u_test(lag+2:end,:);
    for k = 1:size(T,1)
        fit_hist(k, epoch) = calculateFit(actual_u(:,k), pred_u(:,k));
    end
    
    % Display epoch information
    fprintf('\nEpoch %d Summary:\n', epoch);
    fprintf('Training Loss: %.4f | Test Loss: %.4f\n', train_loss(epoch), test_loss(epoch));
    fprintf('FIT Scores: %.1f/%.1f/%.1f\n', fit_hist(1,epoch), fit_hist(2,epoch), fit_hist(3,epoch));
end

function stop = checkEarlyStop(epoch, stable_hist, train_loss)
    stop = false;
    if epoch > 50 && all(stable_hist(epoch-10:epoch)) && abs(train_loss(epoch)-train_loss(epoch-10)) < 1e-5
        fprintf('\nEarly stopping at epoch %d\n', epoch);
        stop = true;
    end
end

%% Enhanced Stability Check (Your Version)
function isStable = checkStability(net, input_scale)
    % Numerical stability thresholds
    MIN_SIGMA = 0.01;
    MAX_SIGMA = 0.99;
    MAX_ALPHA = 100;  % Added upper bound
    
    try
        % Calculate sigmoid/tanh with clamping
        sigma_f = min(MAX_SIGMA, max(MIN_SIGMA, ...
            sigmoid(norm([net.Wf * input_scale, net.Uf, net.bf], 'inf'))));
        sigma_i = min(MAX_SIGMA, max(MIN_SIGMA, ...
            sigmoid(norm([net.Wi * input_scale, net.Ui, net.bi], 'inf'))));
        sigma_o = min(MAX_SIGMA, max(MIN_SIGMA, ...
            sigmoid(norm([net.Wo * input_scale, net.Uo, net.bo], 'inf'))));
        sigma_c = min(MAX_SIGMA, max(MIN_SIGMA, ...
            tanh(norm([net.Wc * input_scale, net.Uc, net.bc], 'inf'))));
        
        % Calculate sigma_x with numerical safety
        denominator = max(eps, 1 - sigma_f);
        sigma_x = tanh(min(100, (sigma_i * sigma_c) / denominator));
        
        % Calculate terms with bounds
        term1 = 0.25 * min(10, norm(net.Uf, 'inf')) * sigma_i * sigma_c;
        term2 = sigma_i * min(10, norm(net.Uc, 'inf'));
        term3 = 0.25 * min(10, norm(net.Ui, 'inf')) * sigma_c;
        
        % Calculate alpha with bounds
        alpha = min(MAX_ALPHA, term1/denominator + term2 + term3);
        
        % Final scores with bounds
        score1 = -1 + sigma_f + alpha * sigma_o + ...
                 0.25 * sigma_x * min(10, norm(net.Uo, 'inf'));
        score2 = 0.25 * sigma_f * sigma_x * min(10, norm(net.Uo, 'inf'));
        
        isStable = (score1 < score2) && (score2 < 1);
        
        % Debug output
        fprintf('\nStability Check (Modified):\n');
        fprintf('σf: %.4f, σi: %.4f, σo: %.4f, σc: %.4f\n', ...
                sigma_f, sigma_i, sigma_o, sigma_c);
        fprintf('α: %.4f (bounded), score1: %.4f, score2: %.4f\n', ...
                alpha, score1, score2);
        fprintf('Decision: %d\n', isStable);
        
    catch
        fprintf('Stability check failed\n');
        isStable = false;
    end
end

%% Helper Functions (Same as before)
function net = initializeStableNetwork(input_size, hidden_units, output_size)
    % Reduced initialization scale
    scale = 0.01/sqrt(input_size + hidden_units);  % Reduced from 0.1
    
    net = struct();
    
    % Input weights with smaller initialization
    net.Wf = randn(hidden_units, input_size) * scale * 0.5;
    net.Wi = randn(hidden_units, input_size) * scale * 0.4;
    net.Wc = randn(hidden_units, input_size) * scale * 0.3;
    net.Wo = randn(hidden_units, input_size) * scale * 0.4;
    
    % Recurrent weights with spectral normalization
    [Uf,~,Vf] = svd(randn(hidden_units));
    net.Uf = Uf*Vf' * 0.05;  % Reduced from 0.1
    
    [Ui,~,Vi] = svd(randn(hidden_units));
    net.Ui = Ui*Vi' * 0.04;  % Reduced from 0.08
    
    [Uc,~,Vc] = svd(randn(hidden_units));
    net.Uc = Uc*Vc' * 0.03;  % Reduced from 0.05
    
    [Uo,~,Vo] = svd(randn(hidden_units));
    net.Uo = Uo*Vo' * 0.04;  % Reduced from 0.08
    
    % Biases with reduced values
    net.bf = zeros(hidden_units, 1) + 0.5;  % Reduced from 1.0
    net.bi = zeros(hidden_units, 1) - 0.05; % Reduced from -0.1
    net.bc = zeros(hidden_units, 1);
    net.bo = zeros(hidden_units, 1);
    
    % Output layer with smaller weights
    net.Wy = randn(output_size, hidden_units) * 0.01; % Reduced from 0.05
    net.by = zeros(output_size, 1);
end

function [loss, grads] = lstmForwardBackwardStable(net, X, Y, input_scale, lambda)
    [h, cache] = lstmForward(net, X);
    y_pred = net.Wy * h + net.by;
    output_loss = mean((y_pred - Y).^2, 'all');
    
    [iss_loss, iss_grad] = stabilityConstraint(net, input_scale);
    loss = output_loss + lambda * iss_loss;
    
    grads = lstmBackward(net, X, Y, y_pred, h, cache);
    
    fields = fieldnames(iss_grad);
    for f = 1:numel(fields)
        if isfield(grads, fields{f})
            grads.(fields{f}) = grads.(fields{f}) + lambda * iss_grad.(fields{f});
        end
    end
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
    
    U_norm = norm([net.Uf(:); net.Ui(:); net.Uc(:); net.Uo(:)]);
    if U_norm > 0.9
        loss = loss + (U_norm - 0.9)^2;
        scale = 2*(U_norm - 0.9)/U_norm;
        grad.Uf = net.Uf * scale;
        grad.Ui = net.Ui * scale;
        grad.Uc = net.Uc * scale;
        grad.Uo = net.Uo * scale;
    end
    
    Wy_norm = norm(net.Wy, 'fro');
    if Wy_norm > 0.8
        loss = loss + (Wy_norm - 0.8)^2;
        grad.Wy = net.Wy * (2*(Wy_norm - 0.8)/Wy_norm);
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

function net = updateWeights(net, grads, lr)
    fields = fieldnames(grads);
    for f = 1:numel(fields)
        if isfield(net, fields{f})
            net.(fields{f}) = net.(fields{f}) - lr * grads.(fields{f});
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

function visualizeResults(train_loss, test_loss, stable_hist, fit_hist, time_train, time_test, u_train_un, u_test_un, net, X, X_test, u_std, u_mean, lag)
    % Training results
    figure(1);
    train_pred = predictLSTM(net, X)' .* u_std + u_mean;
    for k = 1:size(train_pred, 2)
        subplot(size(train_pred,2),1,k);
        plot(time_train, u_train_un(lag+2:end,k), 'r-', time_train, train_pred(:,k), 'b--');
        xlabel('Time'); ylabel(['Input ' num2str(k)]);
        legend('Actual', 'Predicted');
        title(['Training Data - Input ' num2str(k)]);
    end
    
    % Test results
    figure(2);
    test_pred = predictLSTM(net, X_test)' .* u_std + u_mean;
    for k = 1:size(test_pred, 2)
        subplot(size(test_pred,2),1,k);
        plot(time_test, u_test_un(lag+2:end,k), 'r-', time_test, test_pred(:,k), 'b--');
        xlabel('Time'); ylabel(['Input ' num2str(k)]);
        legend('Actual', 'Predicted');
        title(['Test Data - Input ' num2str(k)]);
    end
    
    % Training progress
    figure(3);
    subplot(3,1,1);
    plot(train_loss, 'b-', test_loss, 'r-');
    xlabel('Epoch'); ylabel('Loss'); legend('Train', 'Test');
    title('Training Progress');
    
    subplot(3,1,2);
    stairs(stable_hist, 'k-');
    ylim([-0.1 1.1]); xlabel('Epoch'); ylabel('Stable');
    title('Stability Status');
    
    subplot(3,1,3);
    plot(fit_hist');
    xlabel('Epoch'); ylabel('FIT Score');
    legend(arrayfun(@(x) sprintf('Output %d', x), 1:size(fit_hist,1), 'Location', 'best'));
    title('FIT Scores');
end