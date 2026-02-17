% Main script for training inverse LSTM model for IMC control
function main()
    % Load and preprocess data
    [X, T, Xtest, Ttest, norm_params] = load_and_preprocess_data();
    
    % Network parameters
    net_inputs = size(X, 1);
    net_outputs = size(T, 1);
    num_hidden_units = 20;
    
    % Initialize network
    inv_net = initializeMIMOLSTM(net_inputs, num_hidden_units, net_outputs);
    
    % Training options
    options = struct();
    options.maxEpochs = 500;
    options.miniBatchSize = 64;
    options.learningRate = 0.001;
    options.lambda = 0.01;
    options.gradClipThreshold = 1.0;
    
    % Train the network
    [inv_net, train_loss, test_loss] = train_lstm_network(inv_net, X, T, Xtest, Ttest, options);
    
    % Test and visualize results
    test_and_visualize(inv_net, Xtest, Ttest, norm_params);
    
    % Save model
    save('inverse_model_lstm.mat', 'inv_net', 'norm_params');
end

%% Data Loading and Preprocessing
function [X, T, Xtest, Ttest, norm_params] = load_and_preprocess_data()
    load train_data.mat
    load test_data.mat
    
    % Extract raw data
    train_outputs = [train.training.signals(1).values, ...
                    train.training.signals(3).values, ...
                    train.training.signals(5).values];
                
    train_inputs = [train.training.signals(2).values, ...
                   train.training.signals(4).values, ...
                   train.training.signals(6).values];
    
    test_outputs = [test.testing.signals(1).values, ...
                   test.testing.signals(3).values, ...
                   test.testing.signals(5).values];
                
    test_inputs = [test.testing.signals(2).values, ...
                  test.testing.signals(4).values, ...
                  test.testing.signals(6).values];
    
    % Normalization parameters
    norm_params = struct();
    norm_params.u_min = min(train_inputs);
    norm_params.u_max = max(train_inputs);
    norm_params.y_min = min(train_outputs);
    norm_params.y_max = max(train_outputs);
    norm_params.low = -1;
    norm_params.high = 1;
    
    % Normalize data
    [u_train, y_train] = normalize_data(train_inputs, train_outputs, norm_params);
    [u_test, y_test] = normalize_data(test_inputs, test_outputs, norm_params);
    
    % Prepare training data for inverse model
    [X, T] = create_inverse_model_data(y_train, u_train, norm_params);
    [Xtest, Ttest] = create_inverse_model_data(y_test, u_test, norm_params);
end

function [u_norm, y_norm] = normalize_data(u, y, params)
    u_norm = zeros(size(u));
    y_norm = zeros(size(y));
    
    for i = 1:size(u,2)
        u_norm(:,i) = linear_interpolation(u(:,i), params.u_min(i), params.u_max(i), params.low, params.high);
    end
    
    for i = 1:size(y,2)
        y_norm(:,i) = linear_interpolation(y(:,i), params.y_min(i), params.y_max(i), params.low, params.high);
    end
end

function [X, T] = create_inverse_model_data(y, u, params)
    N = length(u) - 2;  % Using 2 time steps of history
    
    % Normalize steady-state values
    yo = [14.29; 13.51; 16.06];
    uo = [100; 0.4; 0.2];
    
    y1o = linear_interpolation(yo(1), params.y_min(1), params.y_max(1), params.low, params.high);
    y2o = linear_interpolation(yo(2), params.y_min(2), params.y_max(2), params.low, params.high);
    y3o = linear_interpolation(yo(3), params.y_min(3), params.y_max(3), params.low, params.high);
    
    u1o = linear_interpolation(uo(1), params.u_min(1), params.u_max(1), params.low, params.high);
    u2o = linear_interpolation(uo(2), params.u_min(2), params.u_max(2), params.low, params.high);
    u3o = linear_interpolation(uo(3), params.u_min(3), params.u_max(3), params.low, params.high);
    
    % Create time-lagged features
    y1_kp1 = y(2:N+1,1)';   % y1(k+1)
    y2_kp1 = y(2:N+1,2)';   % y2(k+1)
    y3_kp1 = y(2:N+1,3)';   % y3(k+1)
    
    y1_k = y(1:N,1)';       % y1(k)
    y2_k = y(1:N,2)';       % y2(k)
    y3_k = y(1:N,3)';       % y3(k)
    
    y1_km1 = [y1o, y(1:N-1,1)'];  % y1(k-1)
    y2_km1 = [y2o, y(1:N-1,2)'];  % y2(k-1)
    y3_km1 = [y3o, y(1:N-1,3)'];  % y3(k-1)
    
    u1_km1 = [u1o, u(1:N-1,1)'];  % u1(k-1)
    u2_km1 = [u2o, u(1:N-1,2)'];  % u2(k-1)
    u3_km1 = [u3o, u(1:N-1,3)'];  % u3(k-1)
    
    % Input features (X) and targets (T)
    X = [y1_kp1; y2_kp1; y3_kp1;    % Future outputs (k+1)
         y1_k; y2_k; y3_k;          % Current outputs (k)
         y1_km1; y2_km1; y3_km1;   % Past outputs (k-1)
         u1_km1; u2_km1; u3_km1];  % Past inputs (k-1)
     
    T = [u(1:N,1)'; u(1:N,2)'; u(1:N,3)'];  % Current inputs to predict
end

%% LSTM Network Functions
function net = initializeMIMOLSTM(input_size, hidden_units, output_size)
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

function [net, train_loss, test_loss] = train_lstm_network(net, X, T, Xtest, Ttest, options)
    num_samples = size(X, 2);
    num_batches = ceil(num_samples / options.miniBatchSize);
    
    train_loss = zeros(1, options.maxEpochs);
    test_loss = zeros(1, options.maxEpochs);
    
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
            [loss, grads] = lstm_forward_backward(net, X_batch, T_batch, options.lambda);
            
            % Gradient clipping
            fields = fieldnames(grads);
            for k = 1:numel(fields)
                field = fields{k};
                grad_norm = norm(grads.(field)(:));
                if grad_norm > options.gradClipThreshold
                    grads.(field) = grads.(field) * (options.gradClipThreshold/grad_norm);
                end
            end
            
            % Update weights
            net = update_weights(net, grads, options.learningRate);
            
            epoch_loss = epoch_loss + loss * (end_idx - start_idx + 1) / num_samples;
        end
        
        % Store losses
        train_loss(epoch) = epoch_loss;
        test_pred = lstm_predict(net, Xtest);
        test_loss(epoch) = mean(mean((test_pred - Ttest).^2));
        
        % Display progress
        if mod(epoch, 10) == 0
            fprintf('Epoch %d: Train Loss = %.4f, Test Loss = %.4f\n', ...
                    epoch, train_loss(epoch), test_loss(epoch));
        end
        
        % Early stopping
        if epoch > 20 && abs(train_loss(epoch)-train_loss(epoch-10)) < 1e-5
            break;
        end
    end
end

function [loss, grads] = lstm_forward_backward(net, X, Y, lambda)
    % Forward pass implementation
    % ... (same as previous lstmForwardBackward implementation)
    % Backward pass implementation
    % ... (same as previous lstmForwardBackward implementation)
end

function net = update_weights(net, grads, lr)
    fields = fieldnames(grads);
    for k = 1:numel(fields)
        field = fields{k};
        if ~isempty(grads.(field))
            net.(field) = net.(field) - lr * grads.(field);
        end
    end
end

function y_pred = lstm_predict(net, X)
    % Prediction implementation
    % ... (same as previous predictStableLSTM implementation)
end

%% Utility Functions
function y = linear_interpolation(x, xmin, xmax, ymin, ymax)
    y = ymin + (ymax-ymin) * (x-xmin) / (xmax-xmin);
end

function test_and_visualize(net, Xtest, Ttest, params)
    % Make predictions
    pred_scaled = lstm_predict(net, Xtest);
    
    % Unnormalize predictions
    pred = zeros(size(pred_scaled));
    for i = 1:size(pred,1)
        pred(i,:) = linear_interpolation(pred_scaled(i,:), params.low, params.high, ...
                    params.u_min(i), params.u_max(i));
    end
    
    % Unnormalize actual values
    actual = zeros(size(Ttest));
    for i = 1:size(actual,1)
        actual(i,:) = linear_interpolation(Ttest(i,:), params.low, params.high, ...
                    params.u_min(i), params.u_max(i));
    end
    
    % Plot results
    figure;
    for i = 1:3
        subplot(3,1,i);
        plot(actual(i,:), 'b-', 'LineWidth', 1.5); hold on;
        plot(pred(i,:), 'r--', 'LineWidth', 1.5);
        title(sprintf('Input %d Prediction vs Actual', i));
        legend('Actual', 'Predicted');
        xlabel('Time');
        ylabel('Value');
        grid on;
    end
end

% Run the main function
main();