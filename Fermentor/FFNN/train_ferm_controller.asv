clear; clc; close all;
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
d1 = [d0, d_tr(1:data_size-1-1)];
d2 = [d0, d0, d_tr(1:data_size-2-1)];
d3 = [d0, d0, d0, d_tr(1:data_size-3-1)];

xkplus1 = x_tr(2:data_size);
xk = x_tr(1:data_size-1);
x1 = [x0, x_tr(1:data_size-1-1)];
x2 = [x0, x0, x_tr(1:data_size-2-1)];
x3 = [x0, x0, x0, x_tr(1:data_size-3-1)];

x = [xkplus1;xk;x1;x2;x3;d1;d2;d3];
d = [d_tr(1:data_size-1)];

hiddenSize = 8;
trainFcn = 'trainbr';

ferm_ffnn_netc = feedforwardnet(hiddenSize, trainFcn);
ferm_ffnn_netc.divideParam.trainRatio = 80/100;
ferm_ffnn_netc.divideParam.valRatio = 10/100;
ferm_ffnn_netc.divideParam.testRatio = 10/100;

[ferm_netc, tr] = train(ferm_ffnn_netc, x, d);

%% Test network

t_data_size = numel(x_tr);
d1_t = [d0, d_te(1:t_data_size-1-1)];
d2_t = [d0, d0, d_te(1:t_data_size-2-1)];
d3_t = [d0, d0, d0, d_te(1:t_data_size-3-1)];

xkplus1_t = x_te(2:t_data_size);
xk_t = x_te(1:t_data_size-1);
x1_t = [x0, x_te(1:t_data_size-1-1)];
x2_t = [x0, x0, x_te(1:t_data_size-2-1)];
x3_t = [x0, x0, x0, x_te(1:t_data_size-3-1)];

x_t = [xkplus1_t;xk_t;x1_t;x2_t;x3_t;d1_t;d2_t;d3_t];

test_input = [xkplus1_t; xk_t; d1_t; d2_t; d3_t; x1_t; x2_t; x3_t];

inputArr = con2seq(test_input);
% y_predicted = ffnn_model_net(inputArr);
d_predicted = ferm_netc(inputArr);  % Uncomment here if using unscaled data
d_actual = d_te(1:t_data_size-1);

figure;              % Create a new figure
plot(1:t_data_size-1, d_actual , 'r', 'LineWidth', 2);  % Plot y1 in red
hold on;                             % Hold the plot for overlaying y2
plot(1:t_data_size-1, cell2mat(d_predicted), 'b', 'LineWidth', 2);  % Plot y2 in blue
hold off;

xlabel('Time(s)');
ylabel('D');
legend('D_Actual', 'D_Predict');
title('FEEDFORWARD NETWORK FOR FERMENTOR CONTROLLER- TEST SIMULATION');
grid on;

%% SAVE THE BOTH THE MODEL AND CONTROLLER NETWORK AS .mat FILE
save('ferm_FFNN_IMC_Controller.mat', 'ferm_netc', 'tr');

%% GENERATE SIMULINK BLOCK FOR THE CONTROLLER NETWORK
%load('FFNN_IMC_Controller.mat')
gensim(ferm_netc);

