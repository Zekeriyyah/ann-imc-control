% Training NARX Model

 clear; clc;

%==============================================

load("training_data_simple.mat")

[~, q3_init_ss] = get_init_op();

u_train_un = train_dataset.u.signals(1).values(:,1)';
y_train_un = train_dataset.x.signals(3).values(:,1)';

% scaled input and output
xmin=min(u_train_un)  ; xmax=max(u_train_un)  ; 
ymin=min(y_train_un)  ; ymax=max(y_train_un)  ; 

uo = scale_input(q3_init_ss,xmin,xmax,0,1);
u = scale_input(u_train_un,xmin,xmax,0,1);
y = scale_input(y_train_un,ymin,ymax,0,1);

% % unscaled input and output
% uo = q3_init_ss;
% u = u_train_un;
% y = y_train_un;

% Convert to cell array
X = con2seq(u);  
T = con2seq(y);  

inverseInputs = T(1:end); 
inverseTargets = X(1:end);

% Create a Nonlinear Autoregressive Network with External Input
inputDelays = 1:2;
feedbackDelays = 1:2;
hiddenLayerSize = 10;

% Choose a Training Function
trainFcn = 'trainbr';  

phModel = narxnet(inputDelays,feedbackDelays,hiddenLayerSize,'open',trainFcn);

% Prepare the Data for Training and Simulation

[Xshift,xi,ai,Tshift] = preparets(phModel,X,{},T);

% Setup Division of Data for Training, Validation, Testing
phModel.divideFcn = 'dividerand';
phModel.divideParam.trainRatio = 80/100;
phModel.divideParam.valRatio = 10/100;
phModel.divideParam.testRatio = 10/100;

% Train the Network
[phModel,tr] = train(phModel,Xshift,Tshift,xi,ai);

%% save trained network and the initial states

% save('trained_IMC_NARX_MODEL_unscaled.mat','phModel','xi','ai');
save('trained_IMC_NARX_MODEL_scaled.mat','phModel','xi','ai');
%% generate model simulink block

% load('trained_IMC_NARX_MODEL_scaled.mat');
gensim(phModel);
