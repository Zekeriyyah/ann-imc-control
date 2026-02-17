% Training NARX Model

 % clear; clc;

%==============================================

load("training_data_simple.mat")

[~, q3_init_ss] = get_init_op();

u_train_un = train_dataset.u.signals(1).values(:,1)';
y_train_un = train_dataset.x.signals(3).values(:,1)';

% scaled input and output
xmin=min(u_train_un)  ; xmax=max(u_train_un)  ; 
ymin=min(y_train_un)  ; ymax=max(y_train_un)  ; 
%% 

uo = scale_input(q3_init_ss,xmin,xmax,0,1);
u = scale_input(u_train_un,xmin,xmax,0,1);
y = scale_input(y_train_un,ymin,ymax,0,1);

% % unscaled input and output
% uo = q3_init_ss;
% u = u_train_un;
% y = y_train_un;

% Convert to cell array
T = con2seq(u);  
X = con2seq(y);  

% Create a Nonlinear Autoregressive Network with External Input
inputDelays = 1:5;
feedbackDelays = 1:3;
hiddenLayerSize = 10;

trainFcn = 'trainlm';

phController_net = narxnet(inputDelays,feedbackDelays,hiddenLayerSize,'open',trainFcn);
[yshifted, ui, ai, ushifted] = preparets(phController_net, X, {}, T);

phController_net.divideFcn = 'dividerand';
phController_net.divideParam.trainRatio = 80/100;
phController_net.divideParam.valRatio = 10/100;
phController_net.divideParam.testRatio = 10/100;

[phController_net, tr] = train(phController_net,yshifted, ushifted,ui, ai);
%% Save the controller network unscaled
save('NARX_IMC_CONTROLLER_NET_scaled.mat','phController_net');

%% generate simulink block for the controller network
gensim(phController_net);

%% 
% load('training_data_simple');


