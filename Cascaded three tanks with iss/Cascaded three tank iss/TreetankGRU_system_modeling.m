% =========================================================================
% GRU Neural Network for Tank System Modeling
% Complete code with validation and analysis
% =========================================================================

function TreetankGRU_system_modeling()
    % Clear workspace and command window
    clear all;
    clc;
    close all;
    
    fprintf('Starting Tank System Modeling...\n');
    
    % =========================================================================
    % STEP 1: LOAD AND PREPARE DATA
    % =========================================================================
    fprintf('Step 1: Loading and preparing data...\n');
    
    % Load training and testing data
    load train_data
    load test_data

    % Extract training signals
    yy1 = train.training.signals(1).values;
    yy2 = train.training.signals(3).values;
    yy3 = train.training.signals(5).values;

    uu1 = train.training.signals(2).values;
    uu2 = train.training.signals(4).values;
    uu3 = train.training.signals(6).values;

    % Extract testing signals
    yy1test = test.testing.signals(1).values;
    yy2test = test.testing.signals(3).values;
    yy3test = test.testing.signals(5).values;

    uu1test = test.testing.signals(2).values;
    uu2test = test.testing.signals(4).values;
    uu3test = test.testing.signals(6).values;

    % =========================================================================
    % STEP 2: NORMALIZE DATA (Scale between -1 and 1)
    % =========================================================================
    fprintf('Step 2: Normalizing data...\n');
    
    % Define normalization range
    low = -1;
    high = 1;

    % Find min and max values for training data
    u1_min = min(uu1); u2_min = min(uu2); u3_min = min(uu3);
    u1_max = max(uu1); u2_max = max(uu2); u3_max = max(uu3);

    y1_min = min(yy1); y2_min = min(yy2); y3_min = min(yy3);
    y1_max = max(yy1); y2_max = max(yy2); y3_max = max(yy3);

    % Normalize training data
    u1 = linear_interpolation(uu1, u1_min, u1_max, low, high);
    u2 = linear_interpolation(uu2, u2_min, u2_max, low, high);
    u3 = linear_interpolation(uu3, u3_min, u3_max, low, high);

    y1 = linear_interpolation(yy1, y1_min, y1_max, low, high);
    y2 = linear_interpolation(yy2, y2_min, y2_max, low, high);
    y3 = linear_interpolation(yy3, y3_min, y3_max, low, high);

    % Normalize testing data
    u1test = linear_interpolation(uu1test, min(uu1test), max(uu1test), low, high);
    u2test = linear_interpolation(uu2test, min(uu2test), max(uu2test), low, high);
    u3test = linear_interpolation(uu3test, min(uu3test), max(uu3test), low, high);

    y1test = linear_interpolation(yy1test, min(yy1test), max(yy1test), low, high);
    y2test = linear_interpolation(yy2test, min(yy2test), max(yy2test), low, high);
    y3test = linear_interpolation(yy3test, min(yy3test), max(yy3test), low, high);

    % Get data lengths
    Ntrain = length(u1);
    Ntest = length(u1test);

    % =========================================================================
    % STEP 3: CREATE LAGGED FEATURES (Time Series Data Preparation)
    % =========================================================================
    fprintf('Step 3: Creating time series features...\n');
    
    % Define operating points (normalized)
    yo = [14.29; 13.51; 16.06];
    uo = [100; 0.4; 0.2];

    % Normalize operating points
    u1o = linear_interpolation(uo(1), u1_min, u1_max, low, high);
    u2o = linear_interpolation(uo(2), u2_min, u2_max, low, high);
    u3o = linear_interpolation(uo(3), u3_min, u3_max, low, high);

    y1o = linear_interpolation(yo(1), y1_min, y1_max, low, high);
    y2o = linear_interpolation(yo(2), y2_min, y2_max, low, high);
    y3o = linear_interpolation(yo(3), y3_min, y3_max, low, high);

    % Create lagged features for training data
    u1_2 = [u1o, u1o, u1(1:Ntrain-2)'];
    u1_1 = [u1o, u1(1:Ntrain-1)'];

    y1_2 = [y1o, y1o, y1(1:Ntrain-2)'];
    y1_1 = [y1o, y1(1:Ntrain-1)'];

    u2_2 = [u2o, u2o, u2(1:Ntrain-2)'];
    u2_1 = [u2o, u2(1:Ntrain-1)'];

    y2_2 = [y2o, y2o, y2(1:Ntrain-2)'];
    y2_1 = [y2o, y2(1:Ntrain-1)'];

    u3_2 = [u3o, u3o, u3(1:Ntrain-2)'];
    u3_1 = [u3o, u3(1:Ntrain-1)'];

    y3_2 = [y3o, y3o, y3(1:Ntrain-2)'];
    y3_1 = [y3o, y3(1:Ntrain-1)'];

    % Create input (X) and target (T) matrices
    X = [y1_1; y2_1; y3_1; y1_2; y2_2; y3_2; u1_1; u2_1; u3_1; u1_2; u2_2; u3_2];
    T = [y1(1:Ntrain)'; y2(1:Ntrain)'; y3(1:Ntrain)'];

    % =========================================================================
    % STEP 4: SPLIT DATA INTO TRAINING AND VALIDATION SETS
    % =========================================================================
    fprintf('Step 4: Splitting data into training and validation...\n');
    
    % Use 80% for training, 20% for validation
    split_ratio = 0.8;
    split_idx = floor(Ntrain * split_ratio);

    % Training data
    X_train = X(:, 1:split_idx);
    T_train = T(:, 1:split_idx);

    % Validation data
    X_val = X(:, split_idx+1:end);
    T_val = T(:, split_idx+1:end);

    % =========================================================================
    % STEP 5: CREATE AND TRAIN GRU NEURAL NETWORK
    % =========================================================================
    fprintf('Step 5: Creating and training GRU neural network...\n');
    
    % Define network architecture
    net_inputs = size(X_train, 1);  % Number of input features
    net_outputs = size(T_train, 1); % Number of outputs
    num_hidden_units = 10;          % Number of neurons in each GRU layer

    % Create GRU network layers
    layers = [...
        sequenceInputLayer(net_inputs)          % Input layer
        gruLayer(num_hidden_units, 'OutputMode', 'sequence')  % First GRU layer
        gruLayer(num_hidden_units, 'OutputMode', 'sequence')  % Second GRU layer
        fullyConnectedLayer(net_outputs)        % Output layer
        regressionLayer];                       % For regression tasks

    % Set training options
    options = trainingOptions('adam', ...        % Adam optimizer
        'MaxEpochs', 1000, ...                  % Maximum training epochs
        'GradientThreshold', 1, ...             % Prevent exploding gradients
        'InitialLearnRate', 0.01, ...           % Learning rate
        'ValidationData', {X_val, T_val}, ...   % Validation data
        'ValidationFrequency', 30, ...          % Validate every 30 iterations
        'ValidationPatience', 50, ...           % Stop if no improvement for 50 epochs
        'Shuffle', 'never', ...                 % Don't shuffle time series data
        'Plots', 'training-progress', ...       % Show training progress
        'ExecutionEnvironment', 'cpu', ...      % Use CPU for training
        'Verbose', 1);                          % Show training details

    % Train the network
    fprintf('Training started - please wait...\n');
    tank_net_model = trainNetwork(X_train, T_train, layers, options);
    fprintf('Training completed successfully!\n');

    % =========================================================================
    % STEP 6: ANALYZE TRAINING RESULTS
    % =========================================================================
    fprintf('Step 6: Analyzing training results...\n');
    
    % Get training history
    trainingInfo = tank_net_model.TrainingHistory;

    % Plot training and validation loss
    figure('Name', 'Training Results Analysis', 'Position', [100, 100, 1200, 800]);
    
    % Main loss plot
    subplot(2, 2, [1, 2]);
    plot(trainingInfo.Iteration, trainingInfo.TrainingLoss, 'b-', 'LineWidth', 2, 'DisplayName', 'Training Loss');
    hold on;
    plot(trainingInfo.Iteration, trainingInfo.ValidationLoss, 'r-', 'LineWidth', 2, 'DisplayName', 'Validation Loss');
    xlabel('Iteration');
    ylabel('Loss');
    title('Training and Validation Loss');
    legend('Location', 'best');
    grid on;
    
    % Final loss comparison
    subplot(2, 2, 3);
    final_train_loss = trainingInfo.TrainingLoss(end);
    final_val_loss = trainingInfo.ValidationLoss(end);
    bar([final_train_loss, final_val_loss]);
    set(gca, 'XTickLabel', {'Training', 'Validation'});
    ylabel('Final Loss');
    title('Final Loss Comparison');
    grid on;
    
    % Loss ratio
    subplot(2, 2, 4);
    loss_ratio = final_val_loss / final_train_loss;
    bar(1, loss_ratio, 'FaceColor', [0.8, 0.2, 0.2]);
    hold on;
    plot([0.5, 1.5], [1, 1], 'k--', 'LineWidth', 2, 'DisplayName', 'Ideal Ratio');
    xlim([0.5, 1.5]);
    ylabel('Validation/Training Loss Ratio');
    title('Overfitting Indicator');
    set(gca, 'XTick', []);
    grid on;
    legend;

    % =========================================================================
    % STEP 7: VALIDATION SET PREDICTIONS AND ANALYSIS
    % =========================================================================
    fprintf('Step 7: Making validation predictions...\n');
    
    % Predict on validation data
    val_pred = predict(tank_net_model, X_val);

    % Plot validation results
    figure('Name', 'Validation Set Performance', 'Position', [100, 100, 1000, 900]);
    
    for i = 1:3
        % Predictions vs Actual
        subplot(3, 2, (i-1)*2 + 1);
        plot(val_pred(i,:), 'b-', 'LineWidth', 2, 'DisplayName', 'Predicted');
        hold on;
        plot(T_val(i,:), 'r--', 'LineWidth', 1.5, 'DisplayName', 'Actual');
        title(sprintf('Output %d - Predictions vs Actual', i));
        legend;
        grid on;
        ylabel('Normalized Value');
        
        % Prediction errors
        subplot(3, 2, (i-1)*2 + 2);
        error = val_pred(i,:) - T_val(i,:);
        plot(error, 'k-', 'LineWidth', 1.5);
        title(sprintf('Output %d - Prediction Error', i));
        ylabel('Error');
        grid on;
    end

    % =========================================================================
    % STEP 8: MODEL DIAGNOSTICS AND RECOMMENDATIONS
    % =========================================================================
    fprintf('Step 8: Generating model diagnostics...\n');
    
    fprintf('\n=== MODEL DIAGNOSTIC REPORT ===\n');
    fprintf('Final Training Loss: %.6f\n', final_train_loss);
    fprintf('Final Validation Loss: %.6f\n', final_val_loss);
    fprintf('Loss Ratio (Validation/Training): %.3f\n', loss_ratio);
    
    % Calculate performance metrics
    rmse_vals = zeros(1, 3);
    r2_vals = zeros(1, 3);
    
    for i = 1:3
        error = val_pred(i,:) - T_val(i,:);
        rmse_vals(i) = sqrt(mean(error.^2));
        r2_vals(i) = 1 - sum(error.^2) / sum((T_val(i,:) - mean(T_val(i,:))).^2);
        fprintf('Output %d - RMSE: %.4f, R²: %.4f\n', i, rmse_vals(i), r2_vals(i));
    end
    
    % Determine model status
    fprintf('\n=== MODEL STATUS ===\n');
    if final_train_loss > 0.1 && final_val_loss > 0.1
        fprintf('❌ UNDERFITTING: Both losses are high\n');
        fprintf('   → Try: Increase model complexity or train longer\n');
    elseif loss_ratio > 1.5
        fprintf('❌ OVERFITTING: Validation loss much higher\n');
        fprintf('   → Try: Add dropout, regularization, or get more data\n');
    elseif loss_ratio > 1.1
        fprintf('⚠️  MILD OVERFITTING: Validation loss slightly higher\n');
        fprintf('   → Try: Add slight regularization or early stopping\n');
    elseif abs(loss_ratio - 1) < 0.1
        fprintf('✅ WELL-FITTED: Losses are balanced\n');
        fprintf('   → Model is performing well!\n');
    else
        fprintf('ℹ️  GOOD FIT: Model is performing adequately\n');
    end

    % =========================================================================
    % STEP 9: TESTING ON UNSEEN DATA
    % =========================================================================
    fprintf('Step 9: Testing on unseen data...\n');
    
    % Prepare test data (similar to training data preparation)
    u1_2test = [u1o, u1o, u1test(1:Ntest-2)'];
    u1_1test = [u1o, u1test(1:Ntest-1)'];

    y1_2test = [y1o, y1o, y1test(1:Ntest-2)'];
    y1_1test = [y1o, y1test(1:Ntest-1)'];

    u2_2test = [u2o, u2o, u2test(1:Ntest-2)'];
    u2_1test = [u2o, u2test(1:Ntest-1)'];

    y2_2test = [y2o, y2o, y2test(1:Ntest-2)'];
    y2_1test = [y2o, y2test(1:Ntest-1)'];

    u3_2test = [u3o, u3o, u3test(1:Ntest-2)'];
    u3_1test = [u3o, u3test(1:Ntest-1)'];

    y3_2test = [y3o, y3o, y3test(1:Ntest-2)'];
    y3_1test = [y3o, y3test(1:Ntest-1)'];

    Xtest = [y1_1test; y2_1test; y3_1test; y1_2test; y2_2test; y3_2test; ...
             u1_1test; u2_1test; u3_1test; u1_2test; u2_2test; u3_2test];
    Ttest = [y1test(1:Ntest)'; y2test(1:Ntest)'; y3test(1:Ntest)'];

    % Make predictions on test data
    test_pred = predict(tank_net_model, Xtest);

    % Plot test results
    t = test.testing.time;
    figure('Name', 'Test Set Performance', 'Position', [100, 100, 1000, 800]);
    
    for i = 1:3
        subplot(3, 1, i);
        plot(t, test_pred(i,:), 'k-', 'LineWidth', 2, 'DisplayName', 'Predicted');
        hold on;
        plot(t, Ttest(i,:), ':r', 'LineWidth', 2, 'DisplayName', 'Actual');
        title(sprintf('Output %d - Test Predictions', i));
        legend;
        grid on;
        ylabel('Normalized Value');
        if i == 3
            xlabel('Time');
        end
    end

    fprintf('\n=== TESTING COMPLETED ===\n');
    fprintf('Model training and evaluation finished successfully!\n');
    fprintf('Check the figures to see the performance results.\n');
end

% =========================================================================
% HELPER FUNCTION: LINEAR INTERPOLATION
% =========================================================================
function y = linear_interpolation(x, xmin, xmax, ymin, ymax)
    % Scale input x from [xmin, xmax] to [ymin, ymax]
    y = ymin + (ymax - ymin) * (x - xmin) / (xmax - xmin);
end