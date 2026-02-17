% Main script to compare models for 3-tank system and save .mat results
clear all
clc

% Load Data
load train_data
load test_data

% Extract signals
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

% Normalize inputs and outputs (using training bounds for test data)
low = -1; high = 1;

[u1, u1_min, u1_max] = normalize_signal(uu1, low, high);
[u2, u2_min, u2_max] = normalize_signal(uu2, low, high);
[u3, u3_min, u3_max] = normalize_signal(uu3, low, high);
[y1, y1_min, y1_max] = normalize_signal(yy1, low, high);
[y2, y2_min, y2_max] = normalize_signal(yy2, low, high);
[y3, y3_min, y3_max] = normalize_signal(yy3, low, high);

% Normalize test data using TRAINING bounds (avoid leakage)
u1test = normalize_signal_with_bounds(uu1test, u1_min, u1_max, low, high);
u2test = normalize_signal_with_bounds(uu2test, u2_min, u2_max, low, high);
u3test = normalize_signal_with_bounds(uu3test, u3_min, u3_max, low, high);
y1test = normalize_signal_with_bounds(yy1test, y1_min, y1_max, low, high);
y2test = normalize_signal_with_bounds(yy2test, y2_min, y2_max, low, high);
y3test = normalize_signal_with_bounds(yy3test, y3_min, y3_max, low, high);

Ntrain = length(u1);
Ntest = length(u1test);

% Operating points (normalized)
yo = [14.29; 13.51; 16.06];
uo = [100; 0.4; 0.2];

u1o = linear_interpolation(uo(1), u1_min, u1_max, low, high);
u2o = linear_interpolation(uo(2), u2_min, u2_max, low, high);
u3o = linear_interpolation(uo(3), u3_min, u3_max, low, high);

y1o = linear_interpolation(yo(1), y1_min, y1_max, low, high);
y2o = linear_interpolation(yo(2), y2_min, y2_max, low, high);
y3o = linear_interpolation(yo(3), y3_min, y3_max, low, high);

% Regressor construction
[X, T] = build_regression_input_output(y1, y2, y3, u1, u2, u3, y1o, y2o, y3o, u1o, u2o, u3o, Ntrain);
[Xtest, Ttest] = build_regression_input_output(y1test, y2test, y3test, u1test, u2test, u3test, y1o, y2o, y3o, u1o, u2o, u3o, Ntest);

% Model comparisons
model_list = {'LSTM', 'GRU', 'BiLSTM', 'SimpleRNN', 'CNN', 'TCN', 'Transformer'};
saved_models = {};

for i = 1:length(model_list)
    model_type = model_list{i};
    fprintf("Training %s model...\n", model_type);
    
    % Define deeper architectures (2 layers for RNN-based models)
    layers = define_model_layers(model_type, size(X,1), size(T,1));
    
    % Training options with progress plots
    options = trainingOptions('adam', ...
        'MaxEpochs', 1, ...
        'GradientThreshold', 1, ...
        'InitialLearnRate', 0.01, ...
        'Shuffle', 'never', ...
        'Plots', 'training-progress', ...
        'ExecutionEnvironment', 'cpu', ...
        'Verbose', 0);

    % Train model
    model = trainNetwork(X, T, layers, options);
    
    % Predict and plot results
    pred = predict(model, Xtest);
    
    % Plot predictions vs. actual
    t = test.testing.time;
    figure;
    subplot(3,1,1);
    plot(t, pred(1,:)) 
    hold on;
    plot(t, Ttest(1,:));
    title(sprintf('%s Model - Tank 1', model_type));
    legend('Predicted', 'Actual');
    
    subplot(3,1,2);
    plot(t, pred(2,:)), hold on;
    plot(t, Ttest(2,:));
    title(sprintf('%s Model - Tank 2', model_type));
    
    subplot(3,1,3);
    plot(t, pred(3,:)), hold on;
    plot(t, Ttest(3,:));
    title(sprintf('%s Model - Tank 3', model_type));
    
    % Save model and predictions
    save(sprintf('model_%s.mat', model_type), 'model', 'pred');
    saved_models{end+1} = model;
end

save('all_trained_models.mat', 'saved_models');

%% Helper Functions
function [y, min_val, max_val] = normalize_signal(x, low, high)
    min_val = min(x); max_val = max(x);
    y = linear_interpolation(x, min_val, max_val, low, high);
end

function y = normalize_signal_with_bounds(x, xmin, xmax, ymin, ymax)
    y = linear_interpolation(x, xmin, xmax, ymin, ymax);
end

function [X, T] = build_regression_input_output(y1, y2, y3, u1, u2, u3, y1o, y2o, y3o, u1o, u2o, u3o, N)
    y1_2 = [y1o, y1o, y1(1:N-2)'];
    y1_1 = [y1o, y1(1:N-1)'];
    y2_2 = [y2o, y2o, y2(1:N-2)'];
    y2_1 = [y2o, y2(1:N-1)'];
    y3_2 = [y3o, y3o, y3(1:N-2)'];
    y3_1 = [y3o, y3(1:N-1)'];

    u1_2 = [u1o, u1o, u1(1:N-2)'];
    u1_1 = [u1o, u1(1:N-1)'];
    u2_2 = [u2o, u2o, u2(1:N-2)'];
    u2_1 = [u2o, u2(1:N-1)'];
    u3_2 = [u3o, u3o, u3(1:N-2)'];
    u3_1 = [u3o, u3(1:N-1)'];

    X = [y1_1; y2_1; y3_1; y1_2; y2_2; y3_2; u1_1; u2_1; u3_1; u1_2; u2_2; u3_2];
    T = [y1(1:N)'; y2(1:N)'; y3(1:N)'];
end

function layers = define_model_layers(type, inputSize, outputSize)
    hiddenUnits = 10;
    switch type
        case 'LSTM'
            layers = [sequenceInputLayer(inputSize)
                      lstmLayer(hiddenUnits, 'OutputMode', 'sequence')
                      lstmLayer(hiddenUnits, 'OutputMode', 'sequence')  % Added 2nd LSTM layer
                      fullyConnectedLayer(outputSize)
                      regressionLayer];
        case 'GRU'
            layers = [sequenceInputLayer(inputSize)
                      gruLayer(hiddenUnits, 'OutputMode', 'sequence')
                      gruLayer(hiddenUnits, 'OutputMode', 'sequence')  % Added 2nd GRU layer
                      fullyConnectedLayer(outputSize)
                      regressionLayer];
        case 'BiLSTM'
            layers = [sequenceInputLayer(inputSize)
                      bilstmLayer(hiddenUnits, 'OutputMode', 'sequence')
                      bilstmLayer(hiddenUnits, 'OutputMode', 'sequence')  % Added 2nd BiLSTM layer
                      fullyConnectedLayer(outputSize)
                      regressionLayer];
        case 'SimpleRNN'
            layers = [sequenceInputLayer(inputSize)
                      lstmLayer(hiddenUnits, 'OutputMode', 'sequence', 'GateActivationFunction', 'sigmoid') % Simplified LSTM
                      fullyConnectedLayer(outputSize)
                      regressionLayer];
        case 'CNN'
            layers = [sequenceInputLayer(inputSize)
                      convolution1dLayer(3, 64, 'Padding', 'same')
                      reluLayer
                      convolution1dLayer(3, 64, 'Padding', 'same')
                      reluLayer
                      fullyConnectedLayer(outputSize)
                      regressionLayer];
        case 'TCN'
            layers = [sequenceInputLayer(inputSize)
                      convolution1dLayer(3, 64, 'Padding', 'causal', 'DilationFactor', 1)
                      reluLayer
                      convolution1dLayer(3, 64, 'Padding', 'causal', 'DilationFactor', 2)
                      reluLayer
                      fullyConnectedLayer(outputSize)
                      regressionLayer];
        case 'Transformer'
            % Fallback architecture that will work in all MATLAB versions
            layers = [sequenceInputLayer(inputSize)
                      lstmLayer(128, 'OutputMode', 'sequence')
                      fullyConnectedLayer(outputSize)
                      regressionLayer];  
        otherwise
            error('Model type not recognized');
    end
end