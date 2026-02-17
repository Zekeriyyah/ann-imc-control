% LSTM Inverse Model for MIMO System
% Predicts system inputs (u) from outputs (y)
% Simplified for novice users with clear comments

close all; clear all; clc;

%% 1. Load Data
% Load the training and testing datasets
load train_data.mat;
load test_data.mat;

disp('Data loaded successfully');

%% 2. Extract and Prepare Data
% Get outputs (y) and inputs (u) from training data
y_train = [train.training.signals(1).values, ... % Output 1
           train.training.signals(3).values, ... % Output 2
           train.training.signals(5).values];    % Output 3
          
u_train = [train.training.signals(2).values, ... % Input 1
           train.training.signals(4).values, ... % Input 2
           train.training.signals(6).values];    % Input 3

% Get outputs (y) and inputs (u) from test data       
y_test = [test.testing.signals(1).values, ... % Output 1
          test.testing.signals(3).values, ... % Output 2
          test.testing.signals(5).values];    % Output 3
         
u_test = [test.testing.signals(2).values, ... % Input 1
          test.testing.signals(4).values, ... % Input 2
          test.testing.signals(6).values];    % Input 3

% Get time vectors for plotting
time_train = train.training.time(1:size(y_train,1));
time_test = test.testing.time(1:size(y_test,1));

disp('Data extracted successfully');

%% 3. Normalize Data (Important for LSTM performance)
% Calculate mean and standard deviation for normalization
y_mean = mean(y_train);
y_std = std(y_train);
u_mean = mean(u_train);
u_std = std(u_train);

% Normalize training data
y_train_norm = (y_train - y_mean) ./ y_std;
u_train_norm = (u_train - u_mean) ./ u_std;

% Normalize test data
y_test_norm = (y_test - y_mean) ./ y_std;
u_test_norm = (u_test - u_mean) ./ u_std;

disp('Data normalized successfully');

%% 4. Create Time-Lagged Features
% For inverse modeling, we use past outputs to predict current inputs
lag = 2; % Using 2 time steps of history

% Initialize empty matrices for features (X) and targets (T)
X_train = [];
T_train = [];
X_test = [];
T_test = [];

% Create training features
for i = (lag+1):size(y_train_norm,1)
    % Get current and past outputs (normalized)
    current_features = [];
    for l = 1:lag
        current_features = [current_features; y_train_norm(i-l,:)'];
    end
    X_train = [X_train current_features];
    
    % Target is current inputs (normalized)
    T_train = [T_train u_train_norm(i,:)'];
end

% Create test features
for i = (lag+1):size(y_test_norm,1)
    current_features = [];
    for l = 1:lag
        current_features = [current_features; y_test_norm(i-l,:)'];
    end
    X_test = [X_test current_features];
    
    T_test = [T_test u_test_norm(i,:)'];
end

disp('Time-lagged features created successfully');

%% 5. Define LSTM Network Architecture
% Simple architecture suitable for inverse modeling
numFeatures = size(X_train,1); % Number of input features
numResponses = size(T_train,1); % Number of outputs to predict

layers = [...
    sequenceInputLayer(numFeatures)
    lstmLayer(50) % 50 hidden units
    fullyConnectedLayer(30) % Additional fully connected layer
    dropoutLayer(0.2) % Helps prevent overfitting
    fullyConnectedLayer(numResponses)
    regressionLayer];

disp('Network architecture defined');

%% 6. Set Training Options
options = trainingOptions('adam', ...
    'MaxEpochs', 200, ...       % Number of training iterations
    'MiniBatchSize', 64, ...     % Process data in smaller batches
    'InitialLearnRate', 0.001, ... % Learning rate
    'LearnRateDropPeriod', 50, ... % Reduce learning rate periodically
    'LearnRateDropFactor', 0.5, ...
    'Shuffle', 'every-epoch', ... % Shuffle data each epoch
    'Plots', 'training-progress', ... % Show training progress
    'Verbose', 1);

disp('Training options set');

%% 7. Train the LSTM Network
% Reshape data for LSTM (MATLAB expects 3D arrays for sequences)
XTrain = reshape(X_train, [numFeatures, 1, size(X_train,2)]);
TTrain = T_train;

% Train the network
net = trainNetwork(XTrain, TTrain, layers, options);

disp('Network training complete');

%% 8. Make Predictions
% Predict on training data
YPredTrain = predict(net, XTrain);
YPredTrain = YPredTrain'; % Transpose to match original format

% Predict on test data
XTest = reshape(X_test, [numFeatures, 1, size(X_test,2)]);
YPredTest = predict(net, XTest);
YPredTest = YPredTest';

disp('Predictions made');

%% 9. Un-normalize the Predictions
% Convert predictions back to original scale
for i = 1:numResponses
    YPredTrain(i,:) = YPredTrain(i,:) * u_std(i) + u_mean(i);
    YPredTest(i,:) = YPredTest(i,:) * u_std(i) + u_mean(i);
end

% Extract actual values (already un-normalized)
YActualTrain = u_train((lag+1):end,:)';
YActualTest = u_test((lag+1):end,:)';

disp('Predictions un-normalized');

%% 10. Evaluate Model Performance
% Calculate performance metrics for each input
for i = 1:numResponses
    % Training metrics
    rmse_train = sqrt(mean((YPredTrain(i,:) - YActualTrain(i,:)).^2));
    r2_train = 1 - sum((YActualTrain(i,:) - YPredTrain(i,:)).^2) / ...
                     sum((YActualTrain(i,:) - mean(YActualTrain(i,:))).^2);
    
    % Test metrics
    rmse_test = sqrt(mean((YPredTest(i,:) - YActualTest(i,:)).^2));
    r2_test = 1 - sum((YActualTest(i,:) - YPredTest(i,:)).^2) / ...
                   sum((YActualTest(i,:) - mean(YActualTest(i,:))).^2);
    
    fprintf('Input %d:\n', i);
    fprintf('  Training RMSE: %.4f, R²: %.4f\n', rmse_train, r2_train);
    fprintf('  Test RMSE: %.4f, R²: %.4f\n\n', rmse_test, r2_test);
end

%% 11. Plot Results
% Training data results
figure('Name', 'Training Data Results', 'Position', [100 100 1200 800]);
for i = 1:numResponses
    subplot(numResponses, 1, i);
    plot(time_train((lag+1):end), YActualTrain(i,:), 'b-', 'LineWidth', 1.5);
    hold on;
    plot(time_train((lag+1):end), YPredTrain(i,:), 'r--', 'LineWidth', 1.5);
    title(sprintf('Input %d - Training Data', i));
    xlabel('Time');
    ylabel('Value');
    legend('Actual', 'Predicted', 'Location', 'best');
    grid on;
end

% Test data results
figure('Name', 'Test Data Results', 'Position', [100 100 1200 800]);
for i = 1:numResponses
    subplot(numResponses, 1, i);
    plot(time_test((lag+1):end), YActualTest(i,:), 'b-', 'LineWidth', 1.5);
    hold on;
    plot(time_test((lag+1):end), YPredTest(i,:), 'r--', 'LineWidth', 1.5);
    title(sprintf('Input %d - Test Data', i));
    xlabel('Time');
    ylabel('Value');
    legend('Actual', 'Predicted', 'Location', 'best');
    grid on;
end

% Training progress plot (automatically generated by MATLAB)

disp('All done! Check the figures for results.');