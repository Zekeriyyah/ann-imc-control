clear; clc;
load("siso_train_data.mat");
load("siso_test_data.mat");

%% Data preprocessing for training
d_max = max(d_train);
d_min = min(d_train);
x_max = max(x_train);
x_min = min(x_train);
d_init = 0.20;
x_init = 5;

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

hiddenSize = 8;
trainFcn = 'trainbr';

ferm_ffnn_net = feedforwardnet(hiddenSize, trainFcn);
ferm_ffnn_net.divideParam.trainRatio = 80/100;
ferm_ffnn_net.divideParam.valRatio = 10/100;
ferm_ffnn_net.divideParam.testRatio = 10/100;

[ferm_net, tr] = train(ferm_ffnn_net, d, x);

%% Test network
te_dataSize = numel(x_te);
d1_t = [d0_t, d_te(1:data_size-1)];
d2_t = [d0_t, d0_t, d_te(1:data_size-2)];
%d3_t = [d0_t, d0_t, d0_t, d_te(1:data_size-3)];

x1_t = [x0_t, x_te(1:data_size-1)];
x2_t = [x0_t, x0_t, x_te(1:data_size-2)];
%x3_t = [x0_t, x0_t, x0_t, x_te(1:data_size-3)];

d_t = [x1_t;x2_t;d1_t;d2_t];
x_t = [x_te(1:data_size)];

test_input = [d1_t;d2_t;x1_t;x2_t];

inputArr = con2seq(test_input);
% y_predicted = ffnn_model_net(inputArr);
x_predicted = ferm_net(inputArr);  % Uncomment here if using unscaled data
x_actual = x_te;

figure;              % Create a new figure
plot(1:te_dataSize, x_actual , 'r', 'LineWidth', 2);  % Plot y1 in red
hold on;                             % Hold the plot for overlaying y2
plot(1:te_dataSize, cell2mat(x_predicted), 'b', 'LineWidth', 2);  % Plot y2 in blue
hold off;

xlabel('Time(s)');
ylabel('X');
legend('X_Actual', 'X_Predict');
title('FEEDFORWARD NETWORK FOR FERMENTOR - TEST SIMULATION');
grid on;

%% SAVE THE BOTH THE MODEL AND CONTROLLER NETWORK AS .mat FILE
save('ferm_FFNN_IMC_Model.mat', 'ferm_net', 'tr');

%% GENERATE SIMULINK BLOCK FOR THE CONTROLLER NETWORK
%load('FFNN_IMC_Model.mat')
gensim(ferm_net);