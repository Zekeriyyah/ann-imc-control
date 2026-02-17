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
x_min = 0;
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
x_min_t = 0;

d0_t = scale_input(d_init, d_min_t, d_max_t, 0, 1);
x0_t = scale_input(x_init, x_min_t, x_max_t, 0, 1);
d_te = scale_input(d_test, d_min_t, d_max_t, 0, 1)';
x_te = scale_input(x_test, x_min_t, x_max_t, 0, 1)';

%% Input without Regression
data_size = numel(x_tr);

x = [x_tr; d_tr];
d = d_tr; % made changes here from 2:datasize-1


%% Train model network
inputDim = size(x);
outputDim = size(d);

numInput = inputDim(1); numOutput = outputDim(1); numHiddenLayer = 10;

layers = [...
    sequenceInputLayer(numInput)
    lstmLayer(numHiddenLayer, 'OutputMode', 'sequence')
    fullyConnectedLayer(numOutput)
    regressionLayer];

options = trainingOptions('adam', ...
    'MaxEpochs',2000, ...
    'MiniBatchSize',32, ...
    'GradientThreshold',1, ...
    'InitialLearnRate',0.01, ...
    'Shuffle','never', ...
    'Plots','training-progress', ...
    'ExecutionEnvironment', 'cpu', ...
    'Verbose',0);


ferm_nets_c = trainNetwork(x, d, layers, options);

%% Testing fermentor model LSTM Network

data_size_t = numel(x_te);
x_t = [x_te(2:data_size_t); d_te(1:data_size_t-1)];
d_actual = d_te(1:data_size_t-1) ;

d_predicted = predict(ferm_nets_c, x_t);
%%
LW = 1.4;

f1 = figure('Visible', 'on');
    plot(time(1:data_size_t-1),d_predicted','k-','LineWidth',LW)
    hold on
    plot(time(1:data_size_t-1),d_actual','r--','LineWidth',LW)
    xlabel('Time')
    ylabel('D')
    title('FERMENTOR LSTM CONTROLLER VALIDATION')
    grid on
    legend('Predicted', 'Actual');
 
% Computing mse value
squared_err = zeros(size(d_predicted));

mse = mean(((d_predicted - d_actual).^2), 2);
fprintf('Test Data MSE:  %d\n', mse(1));

%% Generating deep learning block for the network

dl_nets_c = dag2dlnetwork(ferm_nets_c);
mdlInfo_c = exportNetworkToSimulink(dl_nets_c);
dt = datetime('now', 'Format', 'yyyy-MM-dd_HH-mm-ss');
filename = sprintf('ferm_controller_S3_%s.mat', char(dt));
save(filename, 'ferm_nets_c', 'dl_nets_c', 'mdlInfo_c');