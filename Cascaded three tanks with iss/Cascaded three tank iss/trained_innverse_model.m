% LSTM Inverse Model with ISS Stability and Complete Visualizations
% Full corrected version with proper variable initialization

function trained_inverse_model()
    close all; clear all; clc;
    
    %% Load Data
    load train_data.mat
    load test_data.mat

    % Extract data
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

    %% Scaling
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

    %% Steady-state initialization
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

    %% Prepare input/output for inverse model
    X_inv = [y1plus; y2plus; y3plus; y1k; y2k; y3k; y1_1; y2_1; y3_1; y1_2; y2_2; y3_2];
    T_inv = [u1(1:Ntrain-1)'; u2(1:Ntrain-1)'; u3(1:Ntrain-1)'];

    %% Prepare Test Data (moved before training loop)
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

    %% Training Parameters with ISS constraints
    options = struct();
    options.maxEpochs = 5000;
    options.miniBatchSize = 32;
    options.learningRate = 0.01;
    options.lambda = 0.01; % Stability penalty weight
    options.gradClipThreshold = 1.0;
    num_hidden_units = 30;

    %% Initialize Network
    net = initializeMIMOLSTM(size(X_inv,1), num_hidden_units, size(T_inv,1));

    %% Training Loop
    num_samples = size(X_inv, 2);
    num_batches = ceil(num_samples / options.miniBatchSize);

    train_loss_history = zeros(1, options.maxEpochs);
    test_loss_history = zeros(1, options.maxEpochs);
    fit_history = zeros(3, options.maxEpochs);
    r2_history = zeros(3, options.maxEpochs);
    mae_history = zeros(3, options.maxEpochs);
    rmse_history = zeros(3, options.maxEpochs);
    stability_history = false(1, options.maxEpochs);

    input_scale = max(abs([u1_min, u1_max]))/2;
    lambda = options.lambda;

    time_train = train.training.time(1:length(y1));
    time_test = test.testing.time(1:length(y1test));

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
            
            % Forward and backward pass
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
            net = updateWeightsWithStability(net, grads, options.learningRate, input_scale);
            
            epoch_loss = epoch_loss + loss * (end_idx - start_idx + 1) / num_samples;
        end
        
        % Check and record stability
        isStable = checkStability(net, input_scale);
        stability_history(epoch) = isStable;
        
        % Store training loss
        train_loss_history(epoch) = epoch_loss;
        
        % Calculate test metrics
        test_pred_scaled = predictStableLSTM(net, Xtest_inv);
        
        % Unscale predictions
        test_pred = zeros(size(test_pred_scaled));
        for i = 1:3
            test_pred(i,:) = linear_interpolation(test_pred_scaled(i,:), low, high, ...
                             eval(['u' num2str(i) '_min']), eval(['u' num2str(i) '_max']));
        end
        
        % Compute metrics for each output
        for i = 1:3
            actual_u = eval(['uu' num2str(i) 'test(1:Ntest-1)']);
            metrics_test = computeMetrics(actual_u, test_pred(i,:)');
            fit_history(i, epoch) = metrics_test.FIT;
            r2_history(i, epoch) = metrics_test.R2;
            mae_history(i, epoch) = metrics_test.MAE;
            rmse_history(i, epoch) = metrics_test.RMSE;
        end
        
        % Store test loss
        test_loss_history(epoch) = mean(mean((test_pred_scaled - Ttest_inv).^2));
        
        % Display progress
        if mod(epoch, 10) == 0 || epoch == 1
            fprintf('Epoch %d/%d - Loss: %.4f | Test MSE: %.4f | ', ...
                    epoch, options.maxEpochs, epoch_loss, test_loss_history(epoch));
            fprintf('FIT: [%.2f, %.2f, %.2f] | ', fit_history(1, epoch), fit_history(2, epoch), fit_history(3, epoch));
            fprintf('R²: [%.4f, %.4f, %.4f] | Stable: %d\n', ...
                    r2_history(1, epoch), r2_history(2, epoch), r2_history(3, epoch), isStable);
        end
        
        % Early stopping if stable and loss plateaus
        if epoch > 5000 && isStable && abs(train_loss_history(epoch)-train_loss_history(epoch-20)) < 1e-5
            fprintf('Early stopping at epoch %d\n', epoch);
            break;
        end
    end

    %% Test Inverse Model (redundant but kept for completeness)
    pred_u_scaled = predictStableLSTM(net, Xtest_inv);

    % Unscale predictions
    pred_u1 = linear_interpolation(pred_u_scaled(1,:), low, high, u1_min, u1_max);
    pred_u2 = linear_interpolation(pred_u_scaled(2,:), low, high, u2_min, u2_max);
    pred_u3 = linear_interpolation(pred_u_scaled(3,:), low, high, u3_min, u3_max);

    % Unscale actual values
    actual_u1 = linear_interpolation(Ttest_inv(1,:), low, high, u1_min, u1_max);
    actual_u2 = linear_interpolation(Ttest_inv(2,:), low, high, u2_min, u2_max);
    actual_u3 = linear_interpolation(Ttest_inv(3,:), low, high, u3_min, u3_max);

    %% Plot Results
    t = test.testing.time(1:length(pred_u1));

    % Prediction vs Actual - Test Data
    figure(1);
    subplot(3,1,1);
    plot(t, pred_u1, 'k-', t, actual_u1, ':r', 'LineWidth', 1.5);
    ylabel('u1'); legend('Predicted', 'Actual'); grid on;
    title('Test Data - Input 1');

    subplot(3,1,2);
    plot(t, pred_u2, 'k-', t, actual_u2, ':r', 'LineWidth', 1.5);
    ylabel('u2'); legend('Predicted', 'Actual'); grid on;
    title('Test Data - Input 2');

    subplot(3,1,3);
    plot(t, pred_u3, 'k-', t, actual_u3, ':r', 'LineWidth', 1.5);
    ylabel('u3'); xlabel('Time'); 
    legend('Predicted', 'Actual'); grid on;
    title('Test Data - Input 3');

    %% Training Progress Plots
    figure(2);
    subplot(4,1,1);
    plot(1:epoch, train_loss_history(1:epoch), 'b-', 'LineWidth', 1.5); 
    hold on;
    plot(1:epoch, test_loss_history(1:epoch), 'r-', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('Loss (MSE)'); 
    title('Training Progress');
    legend('Train Loss', 'Test Loss', 'Location', 'best'); 
    grid on;

    subplot(4,1,2);
    plot(1:epoch, fit_history(1,1:epoch), 'r-', 'LineWidth', 1.5); 
    hold on;
    plot(1:epoch, fit_history(2,1:epoch), 'g-', 'LineWidth', 1.5);
    plot(1:epoch, fit_history(3,1:epoch), 'b-', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('FIT Index'); 
    title('FIT Index Over Time'); 
    legend('Input 1', 'Input 2', 'Input 3', 'Location', 'best');
    grid on;

    subplot(4,1,3);
    plot(1:epoch, r2_history(1,1:epoch), 'r-', 'LineWidth', 1.5); 
    hold on;
    plot(1:epoch, r2_history(2,1:epoch), 'g-', 'LineWidth', 1.5);
    plot(1:epoch, r2_history(3,1:epoch), 'b-', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('R²'); 
    title('R² Over Time');
    legend('Input 1', 'Input 2', 'Input 3', 'Location', 'best');
    grid on;

    subplot(4,1,4);
    stairs(1:epoch, stability_history(1:epoch), 'k-', 'LineWidth', 1.5);
    xlabel('Epoch'); ylabel('Stable (1/0)'); 
    title('Stability Over Time'); 
    grid on;
    ylim([-0.1 1.1]);

    %% Weight Visualization
    Wu1 = [net.Wi; net.Wf; net.Wc; net.Wo];  % Combined input weights
    WR1 = [net.Ui; net.Uf; net.Uc; net.Uo];  % Combined recurrent weights

    figure(3);
    subplot(2,2,1);
    imagesc(Wu1); colorbar; 
    title('Input Weights (All Gates)');
    xlabel('Input Dimension'); ylabel('Hidden Units');

    subplot(2,2,2);
    imagesc(WR1); colorbar; 
    title('Recurrent Weights (All Gates)');
    xlabel('Hidden Units'); ylabel('Hidden Units');

    subplot(2,2,3);
    bar([norm(net.Wi,'fro'), norm(net.Wf,'fro'), norm(net.Wc,'fro'), norm(net.Wo,'fro')]);
    title('Frobenius Norm of Input Weight Matrices');
    xticklabels({'Input Gate', 'Forget Gate', 'Cell State', 'Output Gate'});

    subplot(2,2,4);
    bar([norm(net.Ui,'fro'), norm(net.Uf,'fro'), norm(net.Uc,'fro'), norm(net.Uo,'fro')]);
    title('Frobenius Norm of Recurrent Weight Matrices');
    xticklabels({'Input Gate', 'Forget Gate', 'Cell State', 'Output Gate'});

    %% Save Model for Simulink
    save('inverse_model_iss.mat', 'net', 'u1_min', 'u1_max', 'u2_min', 'u2_max', ...
         'u3_min', 'u3_max', 'y1_min', 'y1_max', 'y2_min', 'y2_max', 'y3_min', 'y3_max', ...
         'low', 'high', 'uo', 'yo', 'train_loss_history', 'stability_history');

    %% Stability Verification
    if checkStability(net, input_scale)
        disp('Inverse model is δISS stable!');
        % Additional stability analysis
        Wf_term = net.Wf * input_scale;
        sigma_f = sigmoid(norm([Wf_term, net.Uf, net.bf], 'inf'));
        
        Wi_term = net.Wi * input_scale;
        sigma_i = sigmoid(norm([Wi_term, net.Ui, net.bi], 'inf'));
        
        Wo_term = net.Wo * input_scale;
        sigma_o = sigmoid(norm([Wo_term, net.Uo, net.bo], 'inf'));
        
        Wc_term = net.Wc * input_scale;
        sigma_c = tanh(norm([Wc_term, net.Uc, net.bc], 'inf'));
        
        fprintf('Stability parameters:\n');
        fprintf('  σ_f: %.4f\n', sigma_f);
        fprintf('  σ_i: %.4f\n', sigma_i);
        fprintf('  σ_o: %.4f\n', sigma_o);
        fprintf('  σ_c: %.4f\n', sigma_c);
    else
        disp('Inverse model is not δISS stable.');
    end
end

%% Helper Functions
function y = linear_interpolation(x, xmin, xmax, ymin, ymax)
    y = ymin + ((x - xmin) * (ymax - ymin)) / (xmax - xmin);
end

function net = initializeMIMOLSTM(input_size, hidden_units, output_size)
    net = struct();
    scale = sqrt(1/(input_size + hidden_units));
    
    % Input weights
    net.Wf = randn(hidden_units, input_size) * scale;
    net.Wi = randn(hidden_units, input_size) * scale;
    net.Wc = randn(hidden_units, input_size) * scale;
    net.Wo = randn(hidden_units, input_size) * scale;
    
    % Recurrent weights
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
    
    y_pred = net.Wy * h + net.by;
    
    if any(isnan(y_pred(:))) || any(isnan(h(:))) || any(isnan(c(:)))
        error('NaN detected in network states');
    end
    
    mse_loss = mean(sum((y_pred - Y).^2, 1));
    [iss_loss, iss_grad] = issConstraint(net, input_scale);
    loss = mse_loss + lambda * iss_loss;
    
    % Backward pass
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
        
        do = dh .* tanh(c(:, t));
        d_o = do .* o(:, t) .* (1 - o(:, t));
        
        dc = dh .* o(:, t) .* (1 - tanh(c(:, t)).^2) + dc_next;
        
        if t > 1
            df = dc .* c(:, t-1);
        else
            df = dc .* zeros(size(c(:, 1)));
        end
        d_f = df .* f(:, t) .* (1 - f(:, t));
        
        di = dc .* c_tilde(:, t);
        d_i = di .* i(:, t) .* (1 - i(:, t));
        
        dc_tilde = dc .* i(:, t);
        d_c_tilde = dc_tilde .* (1 - c_tilde(:, t).^2);
        
        grads.Wf = grads.Wf + d_f * X(:, t)';
        grads.Wi = grads.Wi + d_i * X(:, t)';
        grads.Wo = grads.Wo + d_o * X(:, t)';
        grads.Wc = grads.Wc + d_c_tilde * X(:, t)';
        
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
            dc_next = f(:, t) .* dc;
        end
    end
    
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
    fields = fieldnames(grads);
    for k = 1:numel(fields)
        field = fields{k};
        if ~isempty(grads.(field))
            net.(field) = net.(field) - lr * grads.(field);
        end
    end
    
    if ~checkStability(net, input_scale)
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
    try
        Wf_term = net.Wf * input_scale;
        sigma_f = sigmoid(norm([Wf_term, net.Uf, net.bf], 'inf'));
        
        Wi_term = net.Wi * input_scale;
        sigma_i = sigmoid(norm([Wi_term, net.Ui, net.bi], 'inf'));
        
        Wo_term = net.Wo * input_scale;
        sigma_o = sigmoid(norm([Wo_term, net.Uo, net.bo], 'inf'));
        
        Wc_term = net.Wc * input_scale;
        sigma_c = tanh(norm([Wc_term, net.Uc, net.bc], 'inf'));
        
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
    T = size(X, 2);
    n = size(net.Wf, 1);
    
    h = zeros(n, 1);
    c = zeros(n, 1);
    y_pred = zeros(size(net.Wy,1), T);
    
    for t = 1:T
        f = sigmoid(net.Wf * X(:, t) + net.Uf * h + net.bf);
        i = sigmoid(net.Wi * X(:, t) + net.Ui * h + net.bi);
        o = sigmoid(net.Wo * X(:, t) + net.Uo * h + net.bo);
        c_tilde = tanh(net.Wc * X(:, t) + net.Uc * h + net.bc);
        
        c = f .* c + i .* c_tilde;
        h = o .* tanh(c);
        
        y_pred(:,t) = net.Wy * h + net.by;
    end
end

function [loss, grad] = issConstraint(net, input_scale)
    try
        Wf_term = net.Wf * input_scale;
        sigma_f = sigmoid(norm([Wf_term, net.Uf, net.bf], 'inf'));
        
        Wi_term = net.Wi * input_scale;
        sigma_i = sigmoid(norm([Wi_term, net.Ui, net.bi], 'inf'));
        
        Wo_term = net.Wo * input_scale;
        sigma_o = sigmoid(norm([Wo_term, net.Uo, net.bo], 'inf'));
        
        Wc_term = net.Wc * input_scale;
        sigma_c = tanh(norm([Wc_term, net.Uc, net.bc], 'inf'));
        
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
        
        loss = max(score1 - score2, 0) + max(score2 - 1, 0);
        grad = struct();
    catch
        loss = 1e6;
        grad = struct();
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

function y = sigmoid(x)
    y = 1 ./ (1 + exp(-x));
end