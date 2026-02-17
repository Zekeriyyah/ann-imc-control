function is_stable = empirical_bibs_test(net, max_input_magnitude, num_tests)
    % net: your trained LSTM model
    % max_input_magnitude: based on your normalization (e.g., 1.0 for [-1,1])
    % num_tests: number of random sequences to test

    hidden_size = size(net.Wf, 1);
    max_hidden_norm = zeros(num_tests, 1);
    input_size = size(net.Wf, 2); % Should be size(X, 1) from your code

    for test = 1:num_tests
        % Generate a random, bounded, but persistent input sequence
        seq_length = 1000;
        X_test = max_input_magnitude * (2*rand(input_size, seq_length) - 1); % White noise in [-max, max]

        % Initialize state
        h_prev = zeros(hidden_size, 1);
        c_prev = zeros(hidden_size, 1);
        max_state = 0;

        for t = 1:seq_length
            % LSTM forward pass
            ft = sigmoid(net.Wf * X_test(:, t) + net.Uf * h_prev + net.bf);
            it = sigmoid(net.Wi * X_test(:, t) + net.Ui * h_prev + net.bi);
            ot = sigmoid(net.Wo * X_test(:, t) + net.Uo * h_prev + net.bo);
            ct_tilde = tanh(net.Wc * X_test(:, t) + net.Uc * h_prev + net.bc);
            ct = ft .* c_prev + it .* ct_tilde;
            ht = ot .* tanh(ct);

            % Check the norm of the hidden state
            current_norm = norm(ht);
            if current_norm > max_state
                max_state = current_norm;
            end

            % Update for next step
            h_prev = ht;
            c_prev = ct;
        end
        max_hidden_norm(test) = max_state;
        fprintf('Test %d/%d - Max Hidden State Norm: %.4f\n', test, num_tests, max_state);
    end

    % Check if any state norm became excessively large (indicating potential instability)
    stability_threshold = 1e5; % Set a practical threshold
    if all(max_hidden_norm < stability_threshold)
        is_stable = true;
        fprintf('Model passed empirical BIBS test. Max observed state norm: %.4f\n', max(max_hidden_norm));
    else
        is_stable = false;
        fprintf('Model may be unstable! Max observed state norm: %.4f\n', max(max_hidden_norm));
    end
end