%% Stable MIMO LSTM Training
% Using the stability-constrained training approach from the first example
% Adapted for the MIMO case with 3 inputs and 3 outputs

% Training Parameters with stability constraints
options = struct();
options.maxEpochs = 1000;
options.miniBatchSize = 64;
options.learningRate = 0.01;
options.lambda = 0.1; % Stability penalty weight
options.gradClipThreshold = 1.0;

% Get maximum input scale for stability constraints
input_scales = [u1_max, u2_max, u3_max];
max_input_scale = max(input_scales);

% Initialize MIMO LSTM network
net = initializeMIMOLSTM(net_inputs, num_hidden_units, net_outputs);

% Training Loop with stability constraints
num_samples = size(X, 2);
num_batches = ceil(num_samples / options.miniBatchSize);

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
        
        % Forward and backward pass with stability constraints
        [loss, grads, states] = lstmForwardBackward(net, X_batch, T_batch, max_input_scale, options.lambda);
        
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
        net = updateWeightsWithStability(net, grads, options.learningRate, max_input_scale);
        
        epoch_loss = epoch_loss + loss * (end_idx - start_idx + 1) / num_samples;
    end
    
    % Check stability
    isStable = checkStability(net, max_input_scale);
    
    % Test predictions
    test_pred_scaled = predictStableLSTM(net, Xtest);
    test_loss = mean(mean((test_pred_scaled - Ttest).^2));
    
    % Display progress
    fprintf('Epoch %d/%d - Loss: %.4f | Test MSE: %.4f | Stable: %d\n', ...
            epoch, options.maxEpochs, epoch_loss, test_loss, isStable);
    
    % Early stopping if stable and loss plateaus
    if epoch > 50 && isStable && abs(epoch_loss - train_loss_history(epoch-50)) < 1e-5
        fprintf('Early stopping at epoch %d\n', epoch);
        break;
    end
end

%% Final Predictions and Evaluation
% Training predictions
train_pred_scaled = predictStableLSTM(net, X);
train_pred = zeros(size(train_pred_scaled));
for i = 1:net_outputs
    y_min = [y1_min, y2_min, y3_min];
    y_max = [y1_max, y2_max, y3_max];
    train_pred(i,:) = linear_interpolation(train_pred_scaled(i,:), low, high, y_min(i), y_max(i));
end

% Test predictions
test_pred_scaled = predictStableLSTM(net, Xtest);
test_pred = zeros(size(test_pred_scaled));
for i = 1:net_outputs
    test_pred(i,:) = linear_interpolation(test_pred_scaled(i,:), low, high, y_min(i), y_max(i));
end

%% Plot Results (same as original)
figure('Name', 'Training Results');
for i = 1:net_outputs
    subplot(net_outputs, 1, i);
    plot(time_train, y_train_un(i,1:Ntrain), 'r-', 'LineWidth', 1.5); hold on;
    plot(time_train, train_pred(i,:), 'b--', 'LineWidth', 1.5);
    xlabel('Time (s)'); ylabel(['Output ' num2str(i)]); 
    title(['Training Data - Output ' num2str(i)]);
    legend('Actual', 'Predicted'); grid on;
end

figure('Name', 'Testing Results');
for i = 1:net_outputs
    subplot(net_outputs, 1, i);
    plot(time_test, y_test_un(i,:), 'r-', 'LineWidth', 1.5); hold on;
    plot(time_test, test_pred(i,:), 'b--', 'LineWidth', 1.5);
    xlabel('Time (s)'); ylabel(['Output ' num2str(i)]); 
    title(['Test Data - Output ' num2str(i)]);
    legend('Actual', 'Predicted'); grid on;
end

%% Save the stable MIMO LSTM model
model_info = struct();
model_info.net = net;
model_info.u_min = [u1_min, u2_min, u3_min];
model_info.u_max = [u1_max, u2_max, u3_max];
model_info.y_min = [y1_min, y2_min, y3_min];
model_info.y_max = [y1_max, y2_max, y3_max];
model_info.low = low;
model_info.high = high;
model_info.input_scales = input_scales;

save('stable_mimo_lstm_model.mat', '-struct', 'model_info');
disp('Stable MIMO LSTM model saved');