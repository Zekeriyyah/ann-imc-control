clear; clc;
load('ferm_data_bank3.mat');

%% Data preprocessing for training
d_train = training_data.ferm_dataset.signals(4).values;
x_train = training_data.ferm_dataset.signals(1).values;
d_test = testing_data.ferm_dataset.signals(4).values;
x_test = testing_data.ferm_dataset.signals(1).values;
time = testing_data.ferm_dataset.time;


d_max = max(d_train);
d_min = min(d_train);
x_max = max(x_train);
x_min = min(x_train);
d_init = 0.20;
x_init = 6.0677;

d0 = scale_input(d_init, d_min, d_max, 0, 1);
x0 = scale_input(x_init, x_min, x_max, 0, 1);
d_tr = scale_input(d_train, d_min, d_max, 0, 1)';
x_tr = scale_input(x_train, x_min, x_max, 0, 1)';

%% Data preprocessing for testing
d_max_t = max(d_test);
d_min_t = min(d_test);
x_max_t = max(x_test);
x_min_t = min(x_test);

d0_t = scale_input(d_init, d_min_t, d_max_t, 0, 1);
x0_t = scale_input(x_init, x_min_t, x_max_t, 0, 1);
d_te = scale_input(d_test, d_min_t, d_max_t, 0, 1)';
x_te = scale_input(x_test, x_min_t, x_max_t, 0, 1)';

%% Regression
data_size = numel(x_tr);
d1 = [d0, d_tr(1:data_size-1)];
d2 = [d0, d0, d_tr(1:data_size-2)];
%d3 = [d0, d0, d0, d_tr(1:data_size-3)];

x1 = [x0, x_tr(1:data_size-1)];
x2 = [x0, x0, x_tr(1:data_size-2)];
%x3 = [x0, x0, x0, x_tr(1:data_size-3)];

d = [x1;x2;d1;d2];
x = [x_tr(1:data_size)];



%% Train model network
inputDim = size(d);
outputDim = size(x);

numInput = inputDim(1); numOutput = outputDim(1); numHiddenLayer = 2;

layers = [...
    sequenceInputLayer(numInput)
    lstmLayer(numHiddenLayer, 'OutputMode', 'sequence')
    fullyConnectedLayer(numOutput)
    regressionLayer];

options = trainingOptions('adam', ...
    'MaxEpochs',2000, ...
    'GradientThreshold',1, ...
    'InitialLearnRate',0.01, ...
    'Shuffle','never', ...
    'Plots','training-progress', ...
    'ExecutionEnvironment', 'cpu', ...
    'Verbose',0);


ferm_nets = trainNetwork(d, x, layers, options);

%% Testing fermentor model LSTM Network
load('ferm_lstm_model_net2.mat');
data_size = numel(x_te);
d1 = [d0, d_te(1:data_size-1)];
d2 = [d0, d0, d_te(1:data_size-2)];
%d3 = [d0, d0, d0, d_te(1:data_size-3)];

x1 = [x0, x_tr(1:data_size-1)];
x2 = [x0, x0, x_te(1:data_size-2)];
%x3 = [x0, x0, x0, x_te(1:data_size-3)];
d_t = [x1; x2; d1; d2];
x_actual = x_te(1:data_size) ;

x_predicted = predict(ferm_nets, d_t);

LW = 1.4;
dataLen = 1:500;
f1 = figure('Visible', 'on');
    plot(time(dataLen),x_predicted(dataLen),'k-','LineWidth',LW)
    hold on
    plot(time(dataLen),x_actual(dataLen),'r--','LineWidth',LW)
    xlabel('Time')
    ylabel('X')
    title('FERMENTOR LSTM MODEL VALIDATION')
    grid on
    legend('Predicted', 'Actual');
 
% Computing mse value
squared_err = zeros(size(x_predicted));

mse = mean(((x_predicted - x_actual).^2), 2);
fprintf('Test Data MSE:  %d\n', mse(1));

%% Generating deep learning block for the network

dl_nets = dag2dlnetwork(ferm_nets);
mdlInfo = exportNetworkToSimulink(dl_nets);
save('ferm_lstm_model_net2.mat', 'ferm_nets', 'dl_nets', 'mdlInfo');

