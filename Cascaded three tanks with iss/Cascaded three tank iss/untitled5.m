% Complete MIMO Transformer implementation with:
% - Multiple inputs and outputs (3x3 system)
% - Self-attention mechanism for long-term dependencies
% - Positional encoding for temporal information
% - Comprehensive training metrics and visualization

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

% Prepare test data
y_test_un = [test.testing.signals(1).values, ... % output 1
             test.testing.signals(3).values, ... % output 2
             test.testing.signals(5).values];    % output 3
              
u_test_un = [test.testing.signals(2).values, ... % Input 1
             test.testing.signals(4).values, ... % Input 2
             test.testing.signals(6).values];    % Input 3

test_data_size = size(u_test_un, 1);
u_test = (u_test_un - u_mean) ./ u_std;
y_test = (y_test_un - y_mean) ./ y_std;

time_train = train.training.time(1:size(y_train_un,1));
time_test = test.testing.time(1:size(y_test_un,1));

%% Transformer Parameters
seq_length = 24;        % Sequence length for transformer
d_model = 64;           % Model dimension
num_heads = 4;          % Number of attention heads
ff_dim = 128;           % Feed-forward dimension
num_layers = 3;         % Number of transformer layers
dropout_rate = 0.1;     % Dropout rate
learning_rate = 0.001;  % Learning rate
batch_size = 64;        % Batch size
num_epochs = 100;       % Number of training epochs

%% Create Sequence Data
% Training sequences
[X_train, Y_train] = createSequences(u, y, seq_length);

% Test sequences
[X_test, Y_test] = createSequences(u_test, y_test, seq_length);

%% Initialize Transformer Model
transformer = initializeTransformer(seq_length, num_inputs, num_outputs, ...
                                  d_model, num_heads, ff_dim, num_layers, dropout_rate);

%% Training Loop
num_samples = size(X_train, 1);
num_batches = ceil(num_samples / batch_size);

train_loss_history = zeros(1, num_epochs);
test_loss_history = zeros(1, num_epochs);
fit_history = zeros(num_outputs, num_epochs);
r2_history = zeros(num_outputs, num_epochs);
mae_history = zeros(num_outputs, num_epochs);
rmse_history = zeros(num_outputs, num_epochs);

optimizer = struct();
optimizer.learning_rate = learning_rate;
optimizer.beta1 = 0.9;
optimizer.beta2 = 0.98;
optimizer.epsilon = 1e-9;
optimizer.m = struct(); % First moment estimate
optimizer.v = struct(); % Second moment estimate

% Initialize optimizer state
fields = fieldnames(transformer);
for k = 1:numel(fields)
    field = fields{k};
    if isstruct(transformer.(field))
        subfields = fieldnames(transformer.(field));
        for s = 1:numel(subfields)
            subfield = subfields{s};
            optimizer.m.(field).(subfield) = zeros(size(transformer.(field).(subfield)));
            optimizer.v.(field).(subfield) = zeros(size(transformer.(field).(subfield)));
        end
    else
        optimizer.m.(field) = zeros(size(transformer.(field)));
        optimizer.v.(field) = zeros(size(transformer.(field)));
    end
end

for epoch = 1:num_epochs
    % Shuffle data
    idx = randperm(num_samples);
    X_train = X_train(idx,:,:);
    Y_train = Y_train(idx,:);
    
    epoch_loss = 0;
    
    for batch = 1:num_batches
        % Get batch
        start_idx = (batch-1)*batch_size + 1;
        end_idx = min(batch*batch_size, num_samples);
        
        X_batch = X_train(start_idx:end_idx,:,:);
        Y_batch = Y_train(start_idx:end_idx,:);
        
        % Forward pass
        [loss, grads] = transformerForwardBackward(transformer, X_batch, Y_batch);
        
        % Update weights with Adam optimizer
        [transformer, optimizer] = adamUpdate(transformer, grads, optimizer, epoch);
        
        epoch_loss = epoch_loss + loss * (end_idx - start_idx + 1) / num_samples;
    end
    
    % Store training loss
    train_loss_history(epoch) = epoch_loss;
    
    % Calculate test metrics
    test_pred_scaled = transformerPredict(transformer, X_test);
    
    % Unscale predictions
    test_pred = zeros(size(test_pred_scaled));
    for i = 1:num_outputs
        test_pred(:,i) = test_pred_scaled(:,i) * y_std(i) + y_mean(i);
    end
    
    % Compute metrics for each output
    for i = 1:num_outputs
        metrics_test = computeMetrics(y_test_un(seq_length+1:end,i), test_pred(:,i));
        fit_history(i, epoch) = metrics_test.FIT;
        r2_history(i, epoch) = metrics_test.R2;
        mae_history(i, epoch) = metrics_test.MAE;
        rmse_history(i, epoch) = metrics_test.RMSE;
    end
    
    % Store test loss
    test_loss = mean(mean((test_pred_scaled - Y_test).^2));
    test_loss_history(epoch) = test_loss;
    
    % Display progress
    if mod(epoch, 1) == 0 || epoch == 1
        fprintf('Epoch %d/%d - Loss: %.4f | Test MSE: %.4f | ', ...
                epoch, num_epochs, epoch_loss, test_loss);
        fprintf('FIT: [%.2f, %.2f, %.2f] | ', fit_history(1, epoch), fit_history(2, epoch), fit_history(3, epoch));
        fprintf('R²: [%.4f, %.4f, %.4f]\n', ...
                r2_history(1, epoch), r2_history(2, epoch), r2_history(3, epoch));
    end
    
    % Early stopping if loss plateaus
    if epoch > 10 && abs(train_loss_history(epoch)-train_loss_history(epoch-10)) < 1e-5
        fprintf('Early stopping at epoch %d\n', epoch);
        break;
    end
end

%% Final Evaluation
train_pred_scaled = transformerPredict(transformer, X_train);
test_pred_scaled = transformerPredict(transformer, X_test);

% Unscale predictions
train_pred = zeros(size(train_pred_scaled));
test_pred = zeros(size(test_pred_scaled));
for i = 1:num_outputs
    train_pred(:,i) = train_pred_scaled(:,i) * y_std(i) + y_mean(i);
    test_pred(:,i) = test_pred_scaled(:,i) * y_std(i) + y_mean(i);
end

% Compute metrics
metrics_train = cell(1, num_outputs);
metrics_test = cell(1, num_outputs);
for i = 1:num_outputs
    metrics_train{i} = computeMetrics(y_train_un(seq_length+1:end,i), train_pred(:,i));
    metrics_test{i} = computeMetrics(y_test_un(seq_length+1:end,i), test_pred(:,i));
end

%% Save Model
save('mimo_transformer_model.mat', 'transformer', 'u_mean', 'u_std', 'y_mean', 'y_std', ...
     'metrics_train', 'metrics_test', 'train_loss_history', 'test_loss_history', '-v7.3');

%% Plot Results
% Prediction vs Actual - Training Data
figure(1);
for i = 1:num_outputs
    subplot(num_outputs, 1, i);
    plot(time_train(seq_length+1:end), y_train_un(seq_length+1:end,i), 'r-', 'LineWidth', 1.5); hold on;
    plot(time_train(seq_length+1:end), train_pred(:,i), 'b--', 'LineWidth', 1.5);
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
    plot(time_test(seq_length+1:end), y_test_un(seq_length+1:end,i), 'r-', 'LineWidth', 1.5); hold on;
    plot(time_test(seq_length+1:end), test_pred(:,i), 'b--', 'LineWidth', 1.5);
    xlabel('Time (s)'); 
    ylabel(['Output ' num2str(i)]); 
    title(['Test Data - Output ' num2str(i)]);
    legend('Actual', 'Predicted', 'Location', 'best'); 
    grid on;
end

% Training Progress
figure(3);
subplot(3,1,1);
plot(1:epoch, train_loss_history(1:epoch), 'b-', 'LineWidth', 1.5); hold on;
plot(1:epoch, test_loss_history(1:epoch), 'r-', 'LineWidth', 1.5);
xlabel('Epoch'); ylabel('Loss (MSE)'); title('Training Progress');
legend('Train Loss', 'Test Loss', 'Location', 'best'); grid on;

subplot(3,1,2);
plot(1:epoch, fit_history(1,1:epoch), 'r-', 'LineWidth', 1.5); hold on;
plot(1:epoch, fit_history(2,1:epoch), 'g-', 'LineWidth', 1.5);
plot(1:epoch, fit_history(3,1:epoch), 'b-', 'LineWidth', 1.5);
xlabel('Epoch'); ylabel('FIT Index'); title('FIT Index Over Time'); 
legend('Output 1', 'Output 2', 'Output 3', 'Location', 'best');
grid on;

subplot(3,1,3);
plot(1:epoch, r2_history(1,1:epoch), 'r-', 'LineWidth', 1.5); hold on;
plot(1:epoch, r2_history(2,1:epoch), 'g-', 'LineWidth', 1.5);
plot(1:epoch, r2_history(3,1:epoch), 'b-', 'LineWidth', 1.5);
xlabel('Epoch'); ylabel('R²'); title('R² Over Time');
legend('Output 1', 'Output 2', 'Output 3', 'Location', 'best');
grid on;

%% Attention Visualization
% Plot attention weights for first sample in test set
plotAttentionWeights(transformer, squeeze(X_test(1,:,:)));

%% Helper Functions
function [X, Y] = createSequences(u, y, seq_length)
    % Create input-output sequences for transformer
    num_samples = size(u, 1) - seq_length;
    num_inputs = size(u, 2);
    num_outputs = size(y, 2);
    
    X = zeros(num_samples, seq_length, num_inputs + num_outputs);
    Y = zeros(num_samples, num_outputs);
    
    for i = 1:num_samples
        X(i,:,:) = [u(i:i+seq_length-1,:), y(i:i+seq_length-1,:)];
        Y(i,:) = y(i+seq_length,:);
    end
end

function transformer = initializeTransformer(seq_length, num_inputs, num_outputs, ...
                                          d_model, num_heads, ff_dim, num_layers, dropout_rate)
    % Initialize transformer model
    
    transformer = struct();
    
    % Input embedding
    transformer.embedding = struct();
    transformer.embedding.W = randn(d_model, num_inputs + num_outputs) * sqrt(2/(num_inputs + num_outputs));
    transformer.embedding.b = zeros(d_model, 1);
    
    % Positional encoding
    transformer.positional_encoding = getPositionalEncoding(seq_length, d_model);
    
    % Transformer layers
    for l = 1:num_layers
        % Multi-head attention
        transformer.layers(l).attention = struct();
        transformer.layers(l).attention.Wq = randn(d_model, d_model) * sqrt(2/d_model);
        transformer.layers(l).attention.Wk = randn(d_model, d_model) * sqrt(2/d_model);
        transformer.layers(l).attention.Wv = randn(d_model, d_model) * sqrt(2/d_model);
        transformer.layers(l).attention.Wo = randn(d_model, d_model) * sqrt(2/d_model);
        
        % Layer normalization
        transformer.layers(l).ln1 = struct();
        transformer.layers(l).ln1.gamma = ones(d_model, 1);
        transformer.layers(l).ln1.beta = zeros(d_model, 1);
        
        % Feed-forward network
        transformer.layers(l).ffn = struct();
        transformer.layers(l).ffn.W1 = randn(ff_dim, d_model) * sqrt(2/d_model);
        transformer.layers(l).ffn.b1 = zeros(ff_dim, 1);
        transformer.layers(l).ffn.W2 = randn(d_model, ff_dim) * sqrt(2/ff_dim);
        transformer.layers(l).ffn.b2 = zeros(d_model, 1);
        
        % Second layer normalization
        transformer.layers(l).ln2 = struct();
        transformer.layers(l).ln2.gamma = ones(d_model, 1);
        transformer.layers(l).ln2.beta = zeros(d_model, 1);
        
        % Dropout
        transformer.layers(l).dropout_rate = dropout_rate;
    end
    
    % Output layer
    transformer.output = struct();
    transformer.output.W = randn(num_outputs, d_model) * sqrt(2/d_model);
    transformer.output.b = zeros(num_outputs, 1);
end

function pe = getPositionalEncoding(seq_length, d_model)
    % Create positional encoding matrix
    position = (0:seq_length-1)';
    div_term = exp((0:2:d_model-1) * -(log(10000.0)/d_model));
    
    pe = zeros(seq_length, d_model);
    pe(:,1:2:end) = sin(position * div_term);
    pe(:,2:2:end) = cos(position * div_term);
    pe = pe'; % Transpose to match embedding dimension
end

function [loss, grads] = transformerForwardBackward(transformer, X, Y)
    % Forward pass
    batch_size = size(X, 1);
    seq_length = size(X, 2);
    d_model = size(transformer.embedding.W, 1);
    num_layers = numel(transformer.layers);
    
    % Initialize gradients
    grads = struct();
    grads.embedding = struct();
    grads.embedding.W = zeros(size(transformer.embedding.W));
    grads.embedding.b = zeros(size(transformer.embedding.b));
    
    for l = 1:num_layers
        grads.layers(l).attention = struct();
        grads.layers(l).attention.Wq = zeros(size(transformer.layers(l).attention.Wq));
        grads.layers(l).attention.Wk = zeros(size(transformer.layers(l).attention.Wk));
        grads.layers(l).attention.Wv = zeros(size(transformer.layers(l).attention.Wv));
        grads.layers(l).attention.Wo = zeros(size(transformer.layers(l).attention.Wo));
        
        grads.layers(l).ln1 = struct();
        grads.layers(l).ln1.gamma = zeros(size(transformer.layers(l).ln1.gamma));
        grads.layers(l).ln1.beta = zeros(size(transformer.layers(l).ln1.beta));
        
        grads.layers(l).ffn = struct();
        grads.layers(l).ffn.W1 = zeros(size(transformer.layers(l).ffn.W1));
        grads.layers(l).ffn.b1 = zeros(size(transformer.layers(l).ffn.b1));
        grads.layers(l).ffn.W2 = zeros(size(transformer.layers(l).ffn.W2));
        grads.layers(l).ffn.b2 = zeros(size(transformer.layers(l).ffn.b2));
        
        grads.layers(l).ln2 = struct();
        grads.layers(l).ln2.gamma = zeros(size(transformer.layers(l).ln2.gamma));
        grads.layers(l).ln2.beta = zeros(size(transformer.layers(l).ln2.beta));
    end
    
    grads.output = struct();
    grads.output.W = zeros(size(transformer.output.W));
    grads.output.b = zeros(size(transformer.output.b));
    
    % Embedding
    X_flat = reshape(permute(X, [2 1 3]), seq_length, [])'; % [batch_size*seq_length, num_features]
    embedded = X_flat * transformer.embedding.W' + transformer.embedding.b'; % [batch_size*seq_length, d_model]
    embedded = reshape(embedded', d_model, seq_length, batch_size); % [d_model, seq_length, batch_size]
    
    % Add positional encoding
    embedded = embedded + transformer.positional_encoding;
    
    % Forward through layers
    cache = cell(num_layers, 1);
    for l = 1:num_layers
        % Multi-head attention
        Q = transformer.layers(l).attention.Wq * embedded; % [d_model, seq_length, batch_size]
        K = transformer.layers(l).attention.Wk * embedded;
        V = transformer.layers(l).attention.Wv * embedded;
        
        % Scaled dot-product attention
        attention_scores = (Q' * K) / sqrt(d_model); % [seq_length, seq_length, batch_size]
        attention_weights = softmax(attention_scores, 1);
        attention_output = attention_weights * V'; % [seq_length, d_model, batch_size]
        attention_output = permute(attention_output, [2 1 3]); % [d_model, seq_length, batch_size]
        
        % Projection
        attention_output = transformer.layers(l).attention.Wo * attention_output;
        
        % Residual connection and layer normalization
        attention_output = attention_output + embedded;
        [attention_output, cache{l}.ln1] = layernormForward(attention_output, ...
            transformer.layers(l).ln1.gamma, transformer.layers(l).ln1.beta);
        
        % Feed-forward network
        ffn_output = transformer.layers(l).ffn.W1 * attention_output; % [ff_dim, seq_length, batch_size]
        ffn_output = max(0, ffn_output); % ReLU
        ffn_output = transformer.layers(l).ffn.W2 * ffn_output + transformer.layers(l).ffn.b2;
        
        % Second residual connection and layer normalization
        ffn_output = ffn_output + attention_output;
        [ffn_output, cache{l}.ln2] = layernormForward(ffn_output, ...
            transformer.layers(l).ln2.gamma, transformer.layers(l).ln2.beta);
        
        embedded = ffn_output;
    end
    
    % Take only the last time step for prediction
    last_step = squeeze(embedded(:,end,:))'; % [batch_size, d_model]
    
    % Output layer
    Y_pred = last_step * transformer.output.W' + transformer.output.b';
    
    % Loss (MSE)
    loss = mean(sum((Y_pred - Y).^2, 2));
    
    % Backward pass
    dY_pred = 2 * (Y_pred - Y) / batch_size;
    
    % Output layer gradients
    grads.output.W = dY_pred' * last_step;
    grads.output.b = sum(dY_pred, 1)';
    
    dLast_step = dY_pred * transformer.output.W; % [batch_size, d_model]
    dEmbedded = zeros(size(embedded));
    dEmbedded(:,end,:) = dLast_step';
    
    % Backward through layers
    for l = num_layers:-1:1
        % Backward through second layer norm and residual
        [dEmbedded, dGamma2, dBeta2] = layernormBackward(dEmbedded, cache{l}.ln2);
        grads.layers(l).ln2.gamma = dGamma2;
        grads.layers(l).ln2.beta = dBeta2;
        
        % Backward through feed-forward network
        dFfn_output = dEmbedded;
        
        % Second linear layer
        ffn_input = max(0, transformer.layers(l).ffn.W1 * cache{l}.ln1.output);
        grads.layers(l).ffn.W2 = permute(sum(dFfn_output .* permute(ffn_input, [1 3 2]), 3), [1 2]);
        grads.layers(l).ffn.b2 = squeeze(sum(sum(dFfn_output, 3), 2));
        
        dFfn_input = transformer.layers(l).ffn.W2' * reshape(dFfn_output, size(dFfn_output,1), []);
        dFfn_input = reshape(dFfn_input, size(ffn_input));
        
        % ReLU gradient
        dFfn_input = dFfn_input .* (ffn_input > 0);
        
        % First linear layer
        grads.layers(l).ffn.W1 = permute(sum(dFfn_input .* permute(cache{l}.ln1.output, [1 3 2]), 3), [1 2]);
        grads.layers(l).ffn.b1 = squeeze(sum(sum(dFfn_input, 3), 2));
        
        dAttention_output = transformer.layers(l).ffn.W1' * dFfn_input + dEmbedded;
        
        % Backward through first layer norm and residual
        [dAttention_output, dGamma1, dBeta1] = layernormBackward(dAttention_output, cache{l}.ln1);
        grads.layers(l).ln1.gamma = dGamma1;
        grads.layers(l).ln1.beta = dBeta1;
        
        % Backward through attention
        dAttention = transformer.layers(l).attention.Wo' * dAttention_output;
        
        % Backward through attention weights
        attention_weights = softmax((transformer.layers(l).attention.Wk * cache{l}.ln1.input)' * ...
            (transformer.layers(l).attention.Wq * cache{l}.ln1.input) / sqrt(d_model), 1);
        
        dV = permute(attention_weights, [2 1 3]) * permute(dAttention, [2 1 3]);
        dV = permute(dV, [2 1 3]);
        
        dAttention_weights = permute(dAttention, [2 1 3]) * permute(transformer.layers(l).attention.Wv * cache{l}.ln1.input, [2 1 3]);
        
        dQ = zeros(size(transformer.layers(l).attention.Wq * cache{l}.ln1.input));
        dK = zeros(size(transformer.layers(l).attention.Wk * cache{l}.ln1.input));
        
        for b = 1:batch_size
            for t = 1:seq_length
                dAttention_weights_t = squeeze(dAttention_weights(t,:,b));
                attention_weights_t = squeeze(attention_weights(t,:,b));
                
                dSoftmax = (diag(attention_weights_t) - attention_weights_t' * attention_weights_t) * dAttention_weights_t';
                dQK = dSoftmax / sqrt(d_model);
                
                Q_t = squeeze((transformer.layers(l).attention.Wq * cache{l}.ln1.input(:,t,b)));
                K_t = squeeze((transformer.layers(l).attention.Wk * cache{l}.ln1.input(:,t,b)));
                
                dQ(:,t,b) = dQK * K_t';
                dK(:,t,b) = dQK' * Q_t';
            end
        end
        
        % Attention parameter gradients
        grads.layers(l).attention.Wq = permute(sum(dQ .* permute(cache{l}.ln1.input, [1 3 2]), 3), [1 2]);
        grads.layers(l).attention.Wk = permute(sum(dK .* permute(cache{l}.ln1.input, [1 3 2]), 3), [1 2]);
        grads.layers(l).attention.Wv = permute(sum(dV .* permute(cache{l}.ln1.input, [1 3 2]), 3), [1 2]);
        grads.layers(l).attention.Wo = permute(sum(dAttention_output .* permute(attention_output, [1 3 2]), 3), [1 2]);
        
        dEmbedded = transformer.layers(l).attention.Wq' * dQ + ...
                    transformer.layers(l).attention.Wk' * dK + ...
                    transformer.layers(l).attention.Wv' * dV + ...
                    dAttention_output;
    end
    
    % Backward through positional encoding and embedding
    dEmbedding = dEmbedded; % Positional encoding has no parameters
    
    % Embedding gradients
    dEmbedding_flat = reshape(permute(dEmbedding, [2 1 3]), seq_length, [])';
    grads.embedding.W = dEmbedding_flat' * X_flat;
    grads.embedding.b = sum(dEmbedding_flat, 1)';
end

function [model, optimizer] = adamUpdate(model, grads, optimizer, t)
    % Adam optimizer update
    beta1 = optimizer.beta1;
    beta2 = optimizer.beta2;
    epsilon = optimizer.epsilon;
    lr = optimizer.learning_rate;
    
    % Update first and second moment estimates
    fields = fieldnames(grads);
    for k = 1:numel(fields)
        field = fields{k};
        if isstruct(grads.(field))
            subfields = fieldnames(grads.(field));
            for s = 1:numel(subfields)
                subfield = subfields{s};
                optimizer.m.(field).(subfield) = beta1 * optimizer.m.(field).(subfield) + (1-beta1) * grads.(field).(subfield);
                optimizer.v.(field).(subfield) = beta2 * optimizer.v.(field).(subfield) + (1-beta2) * grads.(field).(subfield).^2;
                
                % Bias correction
                m_hat = optimizer.m.(field).(subfield) / (1 - beta1^t);
                v_hat = optimizer.v.(field).(subfield) / (1 - beta2^t);
                
                % Update parameters
                model.(field).(subfield) = model.(field).(subfield) - lr * m_hat ./ (sqrt(v_hat) + epsilon);
            end
        else
            optimizer.m.(field) = beta1 * optimizer.m.(field) + (1-beta1) * grads.(field);
            optimizer.v.(field) = beta2 * optimizer.v.(field) + (1-beta2) * grads.(field).^2;
            
            % Bias correction
            m_hat = optimizer.m.(field) / (1 - beta1^t);
            v_hat = optimizer.v.(field) / (1 - beta2^t);
            
            % Update parameters
            model.(field) = model.(field) - lr * m_hat ./ (sqrt(v_hat) + epsilon);
        end
    end
end

function y_pred = transformerPredict(transformer, X)
    % Make predictions with transformer
    batch_size = size(X, 1);
    seq_length = size(X, 2);
    d_model = size(transformer.embedding.W, 1);
    num_layers = numel(transformer.layers);
    
    % Embedding
    X_flat = reshape(permute(X, [2 1 3]), seq_length, [])';
    embedded = X_flat * transformer.embedding.W' + transformer.embedding.b';
    embedded = reshape(embedded', d_model, seq_length, batch_size);
    
    % Add positional encoding
    embedded = embedded + transformer.positional_encoding;
    
    % Forward through layers
    for l = 1:num_layers
        % Multi-head attention
        Q = transformer.layers(l).attention.Wq * embedded;
        K = transformer.layers(l).attention.Wk * embedded;
        V = transformer.layers(l).attention.Wv * embedded;
        
        % Scaled dot-product attention
        attention_scores = (Q' * K) / sqrt(d_model);
        attention_weights = softmax(attention_scores, 1);
        attention_output = attention_weights * V';
        attention_output = permute(attention_output, [2 1 3]);
        
        % Projection
        attention_output = transformer.layers(l).attention.Wo * attention_output;
        
        % Residual connection and layer normalization
        attention_output = attention_output + embedded;
        attention_output = layernormForward(attention_output, ...
            transformer.layers(l).ln1.gamma, transformer.layers(l).ln1.beta);
        
        % Feed-forward network
        ffn_output = transformer.layers(l).ffn.W1 * attention_output;
        ffn_output = max(0, ffn_output); % ReLU
        ffn_output = transformer.layers(l).ffn.W2 * ffn_output + transformer.layers(l).ffn.b2;
        
        % Second residual connection and layer normalization
        ffn_output = ffn_output + attention_output;
        ffn_output = layernormForward(ffn_output, ...
            transformer.layers(l).ln2.gamma, transformer.layers(l).ln2.beta);
        
        embedded = ffn_output;
    end
    
    % Take only the last time step for prediction
    last_step = squeeze(embedded(:,end,:))';
    
    % Output layer
    y_pred = last_step * transformer.output.W' + transformer.output.b';
end

function plotAttentionWeights(transformer, X_sample)
    % Plot attention weights for a sample
    seq_length = size(X_sample, 1);
    d_model = size(transformer.embedding.W, 1);
    num_layers = numel(transformer.layers);
    
    % Embedding
    embedded = X_sample * transformer.embedding.W' + transformer.embedding.b';
    embedded = embedded' + transformer.positional_encoding;
    
    % Prepare figure
    figure('Position', [100, 100, 1200, 800]);
    
    for l = 1:num_layers
        % Multi-head attention
        Q = transformer.layers(l).attention.Wq * embedded;
        K = transformer.layers(l).attention.Wk * embedded;
        
        % Scaled dot-product attention
        attention_scores = (Q' * K) / sqrt(d_model);
        attention_weights = softmax(attention_scores, 1);
        
        % Plot attention weights
        subplot(num_layers, 1, l);
        imagesc(attention_weights);
        colorbar;
        title(sprintf('Layer %d Attention Weights', l));
        xlabel('Key Position');
        ylabel('Query Position');
    end
end

function [output, cache] = layernormForward(x, gamma, beta)
    % Layer normalization forward pass
    mu = mean(x, 1);
    sigma2 = var(x, 0, 1);
    x_hat = (x - mu) ./ sqrt(sigma2 + 1e-5);
    output = gamma .* x_hat + beta;
    
    cache = struct();
    cache.x = x;
    cache.x_hat = x_hat;
    cache.mu = mu;
    cache.sigma2 = sigma2;
    cache.gamma = gamma;
end

function [dx, dgamma, dbeta] = layernormBackward(dout, cache)
    % Layer normalization backward pass
    x_hat = cache.x_hat;
    sigma2 = cache.sigma2;
    mu = cache.mu;
    x = cache.x;
    gamma = cache.gamma;
    
    N = size(x, 1);
    
    dgamma = sum(dout .* x_hat, 1);
    dbeta = sum(dout, 1);
    
    dx_hat = dout .* gamma;
    dsigma2 = sum(dx_hat .* (x - mu) .* (-0.5) .* (sigma2 + 1e-5).^(-1.5), 1);
    dmu = sum(dx_hat .* (-1) ./ sqrt(sigma2 + 1e-5), 1) + ...
          dsigma2 .* sum(-2 * (x - mu), 1) / N;
    
    dx = dx_hat ./ sqrt(sigma2 + 1e-5) + ...
         dsigma2 .* 2 * (x - mu) / N + ...
         dmu / N;
end

function y = softmax(x, dim)
    % Numerically stable softmax
    e_x = exp(x - max(x, [], dim));
    y = e_x ./ sum(e_x, dim);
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
