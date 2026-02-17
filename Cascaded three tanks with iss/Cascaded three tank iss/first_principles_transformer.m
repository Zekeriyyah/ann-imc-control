function first_principles_transformer()
    % Generate synthetic data (3 inputs, 3 outputs)
    [u_train, y_train, u_test, y_test] = generate_synthetic_data();
    
    % Model parameters
    seq_len = 24;
    d_model = 64;
    num_heads = 4;
    ff_dim = 128;
    num_layers = 3;
    batch_size = 32;
    learning_rate = 0.001;
    epochs = 50;
    
    % Initialize transformer
    transformer = init_transformer(3, 3, seq_len, d_model, num_heads, ff_dim, num_layers);
    
    % Training loop
    for epoch = 1:epochs
        % Create batches
        [X_batches, Y_batches] = create_batches(u_train, y_train, seq_len, batch_size);
        
        epoch_loss = 0;
        for b = 1:length(X_batches)
            % Forward pass
            [output, cache] = transformer_forward(transformer, X_batches{b});
            
            % Compute loss (MSE)
            batch_loss = 0;
            grad_output = zeros(size(output));
            for i = 1:size(output,1)
                for j = 1:size(output,2)
                    diff = output(i,j) - Y_batches{b}(i,j);
                    batch_loss = batch_loss + diff^2;
                    grad_output(i,j) = 2 * diff / batch_size;
                end
            end
            epoch_loss = epoch_loss + batch_loss / length(X_batches);
            
            % Backward pass
            grads = transformer_backward(transformer, grad_output, cache);
            
            % Update weights
            transformer = update_weights(transformer, grads, learning_rate);
        end
        
        % Validation
        test_pred = transformer_predict(transformer, u_test, y_test, seq_len);
        test_loss = compute_mse(test_pred, y_test(seq_len+1:end,:));
        
        fprintf('Epoch %d - Train Loss: %.4f | Test Loss: %.4f\n', epoch, epoch_loss, test_loss);
    end
    
    % Final prediction and plotting
    train_pred = transformer_predict(transformer, u_train, y_train, seq_len);
    test_pred = transformer_predict(transformer, u_test, y_test, seq_len);
    plot_predictions(y_train, train_pred, y_test, test_pred, seq_len);
end

%% Core Transformer Functions
function transformer = init_transformer(num_inputs, num_outputs, seq_len, d_model, num_heads, ff_dim, num_layers)
    % Initialize all weights from scratch
    
    transformer = struct();
    
    % Input embedding
    transformer.embedding.W = random_matrix(d_model, num_inputs + num_outputs, 0.01);
    transformer.embedding.b = zeros(d_model, 1);
    
    % Positional encoding
    transformer.pos_encoding = positional_encoding(seq_len, d_model);
    
    % Transformer layers
    for l = 1:num_layers
        % Attention weights
        transformer.layers(l).Wq = random_matrix(d_model, d_model, 0.01);
        transformer.layers(l).Wk = random_matrix(d_model, d_model, 0.01);
        transformer.layers(l).Wv = random_matrix(d_model, d_model, 0.01);
        transformer.layers(l).Wo = random_matrix(d_model, d_model, 0.01);
        
        % Feed-forward network
        transformer.layers(l).ffn.W1 = random_matrix(ff_dim, d_model, 0.01);
        transformer.layers(l).ffn.b1 = zeros(ff_dim, 1);
        transformer.layers(l).ffn.W2 = random_matrix(d_model, ff_dim, 0.01);
        transformer.layers(l).ffn.b2 = zeros(d_model, 1);
    end
    
    % Output layer
    transformer.output.W = random_matrix(num_outputs, d_model, 0.01);
    transformer.output.b = zeros(num_outputs, 1);
end

function [output, cache] = transformer_forward(transformer, X)
    % Manual implementation of forward pass
    batch_size = size(X,1);
    seq_len = size(X,2);
    d_model = size(transformer.embedding.W,1);
    num_layers = length(transformer.layers);
    
    cache = struct();
    
    % Input embedding
    embedded = zeros(d_model, seq_len, batch_size);
    for b = 1:batch_size
        for t = 1:seq_len
            for d = 1:d_model
                sum_val = transformer.embedding.b(d);
                for f = 1:size(X,3)
                    sum_val = sum_val + X(b,t,f) * transformer.embedding.W(d,f);
                end
                embedded(d,t,b) = sum_val;
            end
        end
    end
    cache.embedded = embedded;
    
    % Add positional encoding
    for b = 1:batch_size
        for t = 1:seq_len
            for d = 1:d_model
                embedded(d,t,b) = embedded(d,t,b) + transformer.pos_encoding(d,t);
            end
        end
    end
    
    % Transformer layers
    for l = 1:num_layers
        % Self-attention
        Q = zeros(d_model, seq_len, batch_size);
        K = zeros(d_model, seq_len, batch_size);
        V = zeros(d_model, seq_len, batch_size);
        
        % Compute Q, K, V
        for b = 1:batch_size
            for t = 1:seq_len
                for d = 1:d_model
                    % Q = Wq * embedded
                    q_val = 0;
                    k_val = 0;
                    v_val = 0;
                    for h = 1:d_model
                        q_val = q_val + transformer.layers(l).Wq(d,h) * embedded(h,t,b);
                        k_val = k_val + transformer.layers(l).Wk(d,h) * embedded(h,t,b);
                        v_val = v_val + transformer.layers(l).Wv(d,h) * embedded(h,t,b);
                    end
                    Q(d,t,b) = q_val;
                    K(d,t,b) = k_val;
                    V(d,t,b) = v_val;
                end
            end
        end
        
        % Attention scores
        attn_scores = zeros(seq_len, seq_len, batch_size);
        for b = 1:batch_size
            for i = 1:seq_len
                for j = 1:seq_len
                    score = 0;
                    for d = 1:d_model
                        score = score + Q(d,i,b) * K(d,j,b);
                    end
                    attn_scores(i,j,b) = score / sqrt(d_model);
                end
            end
        end
        
        % Softmax
        attn_weights = softmax_matrix(attn_scores);
        
        % Attention output
        attn_output = zeros(d_model, seq_len, batch_size);
        for b = 1:batch_size
            for t = 1:seq_len
                for d = 1:d_model
                    sum_val = 0;
                    for s = 1:seq_len
                        sum_val = sum_val + attn_weights(t,s,b) * V(d,s,b);
                    end
                    attn_output(d,t,b) = sum_val;
                end
            end
        end
        
        % Projection
        proj_output = zeros(d_model, seq_len, batch_size);
        for b = 1:batch_size
            for t = 1:seq_len
                for d = 1:d_model
                    sum_val = 0;
                    for h = 1:d_model
                        sum_val = sum_val + transformer.layers(l).Wo(d,h) * attn_output(h,t,b);
                    end
                    proj_output(d,t,b) = sum_val;
                end
            end
        end
        
        % Residual and simple norm
        for b = 1:batch_size
            for t = 1:seq_len
                for d = 1:d_model
                    embedded(d,t,b) = embedded(d,t,b) + proj_output(d,t,b);
                    % Simple normalization (divide by sqrt of sum of squares)
                    norm_factor = 0;
                    for h = 1:d_model
                        norm_factor = norm_factor + embedded(h,t,b)^2;
                    end
                    embedded(d,t,b) = embedded(d,t,b) / sqrt(norm_factor + 1e-8);
                end
            end
        end
        
        % Feed-forward network
        ffn_hidden = zeros(ff_dim, seq_len, batch_size);
        for b = 1:batch_size
            for t = 1:seq_len
                for f = 1:ff_dim
                    sum_val = transformer.layers(l).ffn.b1(f);
                    for d = 1:d_model
                        sum_val = sum_val + transformer.layers(l).ffn.W1(f,d) * embedded(d,t,b);
                    end
                    ffn_hidden(f,t,b) = max(0, sum_val); % ReLU
                end
            end
        end
        
        ffn_output = zeros(d_model, seq_len, batch_size);
        for b = 1:batch_size
            for t = 1:seq_len
                for d = 1:d_model
                    sum_val = transformer.layers(l).ffn.b2(d);
                    for f = 1:ff_dim
                        sum_val = sum_val + transformer.layers(l).ffn.W2(d,f) * ffn_hidden(f,t,b);
                    end
                    ffn_output(d,t,b) = sum_val;
                end
            end
        end
        
        % Residual and norm
        for b = 1:batch_size
            for t = 1:seq_len
                for d = 1:d_model
                    embedded(d,t,b) = embedded(d,t,b) + ffn_output(d,t,b);
                    % Simple normalization
                    norm_factor = 0;
                    for h = 1:d_model
                        norm_factor = norm_factor + embedded(h,t,b)^2;
                    end
                    embedded(d,t,b) = embedded(d,t,b) / sqrt(norm_factor + 1e-8);
                end
            end
        end
    end
    
    % Output prediction (last time step)
    output = zeros(batch_size, size(transformer.output.W,1));
    for b = 1:batch_size
        for o = 1:size(output,2)
            sum_val = transformer.output.b(o);
            for d = 1:d_model
                sum_val = sum_val + transformer.output.W(o,d) * embedded(d,end,b);
            end
            output(b,o) = sum_val;
        end
    end
end

%% Helper Functions (Implemented from First Principles)
function A = random_matrix(rows, cols, scale)
    A = zeros(rows, cols);
    for i = 1:rows
        for j = 1:cols
            A(i,j) = (rand() * 2 - 1) * scale;
        end
    end
end

function pe = positional_encoding(seq_len, d_model)
    pe = zeros(d_model, seq_len);
    for pos = 0:seq_len-1
        for i = 0:2:d_model-1
            pe(i+1,pos+1) = sin(pos / (10000^(i/d_model)));
            if i+1 < d_model
                pe(i+2,pos+1) = cos(pos / (10000^(i/d_model)));
            end
        end
    end
end

function sm = softmax_matrix(x)
    % x is [seq_len, seq_len, batch_size]
    sm = zeros(size(x));
    for b = 1:size(x,3)
        for i = 1:size(x,1)
            % Compute max for numerical stability
            max_val = x(i,1,b);
            for j = 2:size(x,2)
                if x(i,j,b) > max_val
                    max_val = x(i,j,b);
                end
            end
            
            % Compute exponentials and sum
            exp_sum = 0;
            for j = 1:size(x,2)
                sm(i,j,b) = exp(x(i,j,b) - max_val);
                exp_sum = exp_sum + sm(i,j,b);
            end
            
            % Normalize
            for j = 1:size(x,2)
                sm(i,j,b) = sm(i,j,b) / exp_sum;
            end
        end
    end
end

function [u, y] = generate_synthetic_data()
    % Simple synthetic data generation
    num_samples = 1000;
    u = zeros(num_samples, 3);
    y = zeros(num_samples, 3);
    
    % Generate random inputs
    for t = 1:num_samples
        for i = 1:3
            u(t,i) = sin(t/10 + i) + 0.1 * randn();
        end
    end
    
    % Generate outputs with some dynamics
    for t = 2:num_samples
        y(t,1) = 0.8*y(t-1,1) + 0.1*u(t,1) + 0.05*u(t,2);
        y(t,2) = 0.7*y(t-1,2) + 0.2*u(t,2) - 0.1*u(t,3);
        y(t,3) = 0.9*y(t-1,3) + 0.15*u(t,3) + 0.05*u(t,1);
    end
end

function [X_batches, Y_batches] = create_batches(u, y, seq_len, batch_size)
    num_samples = size(u,1) - seq_len;
    num_batches = floor(num_samples / batch_size);
    
    X_batches = cell(num_batches, 1);
    Y_batches = cell(num_batches, 1);
    
    for b = 1:num_batches
        X_batch = zeros(batch_size, seq_len, size(u,2)+size(y,2));
        Y_batch = zeros(batch_size, size(y,2));
        
        for i = 1:batch_size
            start_idx = (b-1)*batch_size + i;
            X_batch(i,:,:) = [u(start_idx:start_idx+seq_len-1,:), y(start_idx:start_idx+seq_len-1,:)];
            Y_batch(i,:) = y(start_idx+seq_len,:);
        end
        
        X_batches{b} = X_batch;
        Y_batches{b} = Y_batch;
    end
end

function loss = compute_mse(pred, true)
    loss = 0;
    for i = 1:size(pred,1)
        for j = 1:size(pred,2)
            loss = loss + (pred(i,j) - true(i,j))^2;
        end
    end
    loss = loss / (size(pred,1) * size(pred,2));
end

function plot_predictions(y_train, train_pred, y_test, test_pred, seq_len)
    figure;
    
    % Training results
    subplot(2,1,1);
    hold on;
    for i = seq_len+1:size(y_train,1)
        plot(i, y_train(i,1), 'b.');
    end
    for i = 1:size(train_pred,1)
        plot(i+seq_len, train_pred(i,1), 'r.');
    end
    title('Training Results');
    
    % Test results
    subplot(2,1,2);
    hold on;
    for i = seq_len+1:size(y_test,1)
        plot(i, y_test(i,1), 'b.');
    end
    for i = 1:size(test_pred,1)
        plot(i+seq_len, test_pred(i,1), 'r.');
    end
    title('Test Results');
end