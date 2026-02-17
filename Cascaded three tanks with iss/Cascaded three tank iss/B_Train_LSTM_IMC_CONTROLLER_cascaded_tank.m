%clear all
%clc

load train_data
load test_data


yy1=train.training.signals(1).values ;
yy2=train.training.signals(3).values ;
yy3=train.training.signals(5).values ;

uu1=train.training.signals(2).values ;
uu2=train.training.signals(4).values ;
uu3=train.training.signals(6).values ;

yy1test=test.testing.signals(1).values  ;
yy2test=test.testing.signals(3).values   ; 
yy3test=test.testing.signals(5).values  ;

uu1test=test.testing.signals(2).values   ;
uu2test=test.testing.signals(4).values   ;
uu3test=test.testing.signals(6).values   ;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
u1_min=min(uu1) ;u2_min=min(uu2)  ;u3_min=min(uu3)  ;
u1_max=max(uu1) ;u2_max=max(uu2)  ;u3_max=max(uu3)  ;

y1_min=min(yy1) ;y2_min=min(yy2)  ;y3_min=min(yy3)  ;
y1_max=max(yy1) ;y2_max=max(yy2)  ;y3_max=max(yy3)  ;
%%%%%%%%%%%%%%%%%%%%%%%%%%%
low=-1 ; high=1 ;

% y=linear_interpolation(x,xmin,xmax,ymin,ymax)
u1=linear_interpolation(uu1,u1_min,u1_max,low,high)  ;
u2=linear_interpolation(uu2,u2_min,u2_max,low,high)  ;
u3=linear_interpolation(uu3,u3_min,u3_max,low,high)  ;

y1=linear_interpolation(yy1,y1_min,y1_max,low,high)  ;
y2=linear_interpolation(yy2,y2_min,y2_max,low,high)  ;
y3=linear_interpolation(yy3,y3_min,y3_max,low,high)  ;

u1test=linear_interpolation(uu1test,min(uu1test),max(uu1test),low,high)  ;
u2test=linear_interpolation(uu2test,min(uu2test),max(uu2test),low,high)  ;
u3test=linear_interpolation(uu3test,min(uu3test),max(uu3test),low,high)  ;

y1test=linear_interpolation(yy1test,min(yy1test),max(yy1test),low,high)  ;
y2test=linear_interpolation(yy2test,min(yy2test),max(yy2test),low,high)  ;
y3test=linear_interpolation(yy3test,min(yy3test),max(yy3test),low,high)  ;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

Ntrain=length(u1)  ;
Ntest=length(u1test)  ;


yo=[14.29;13.51;16.06];
uo=[100;0.4;0.2]; 

% u1o=uo(1);        u2o=uo(2);        u3o=uo(3);
% y1o=yo(1);        y2o=yo(2);        y3o=yo(3);

u1o=linear_interpolation(uo(1),u1_min,u1_max,low,high)  ;
u2o=linear_interpolation(uo(2),u2_min,u2_max,low,high)  ;
u3o=linear_interpolation(uo(3),u3_min,u3_max,low,high)  ;

y1o=linear_interpolation(yo(1),y1_min,y1_max,low,high)  ;
y2o=linear_interpolation(yo(2),y2_min,y2_max,low,high)  ;
y3o=linear_interpolation(yo(3),y3_min,y3_max,low,high)  ;


% REGRESSED INPUTS AND OUTPUTS FOR 1
% REGRESSED INPUTS AND OUTPUTS FOR 1
u1_2=[u1o,u1o,u1(1:Ntrain-2-1)'];  
u1_1=[u1o,u1(1:Ntrain-1-1)'];

y1_2=[y1o,y1o,y1(1:Ntrain-2-1)'];
y1_1=[y1o,y1(1:Ntrain-1-1)'];

% REGRESSED INPUTS AND OUTPUTS FOR 2
u2_2=[u2o,u2o,u2(1:Ntrain-2-1)'];  
u2_1=[u2o,u2(1:Ntrain-1-1)'];

y2_2=[y2o,y2o,y2(1:Ntrain-2-1)'];
y2_1=[y2o,y2(1:Ntrain-1-1)'];


% REGRESSED INPUTS AND OUTPUTS FOR 3
u3_2=[u3o,u3o,u3(1:Ntrain-2-1)'];  
u3_1=[u3o,u3(1:Ntrain-1-1)'];

y3_2=[y3o,y3o,y3(1:Ntrain-2-1)'];
y3_1=[y3o,y3(1:Ntrain-1-1)'];

% computation of y1(k+1) and y2(k+1)
y1plus=[y1(2:Ntrain)'] ;
y2plus=[y2(2:Ntrain)'] ;
y3plus=[y3(2:Ntrain)'] ;

%computation of y1(k) and y2(k)
y1k=[y1(1:Ntrain-1)'] ;
y2k=[y2(1:Ntrain-1)'] ;
y3k=[y3(1:Ntrain-1)'] ;



X=[y1plus;y2plus;y3plus;y1k;y2k;y3k;...
    y1_1;  y2_1; y3_1 ;y1_2;  y2_2 ; y3_2;  u1_1;  u2_1; u3_1; u1_2;  u2_2;u3_2 ];

T=[ u1(1:Ntrain-1)'  ;   u2(1:Ntrain-1)';   u3(1:Ntrain-1)'];


train_data_u_dim = size(X);
train_data_y_dim = size(T);

net_inputs = train_data_u_dim(1);
net_outputs = train_data_y_dim(1);
num_hidden_units = 20;  % 50
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Define the LSTM network layers
layers = [ ...
    sequenceInputLayer(net_inputs)
    lstmLayer(num_hidden_units, 'OutputMode', 'sequence')
    dropoutLayer(0.5, 'Name', 'dropout') % Dropout layer with 50% probability
    fullyConnectedLayer(net_outputs)
    regressionLayer];



%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% layers = [...
%     sequenceInputLayer(net_inputs)
%     lstmLayer(num_hidden_units, 'OutputMode', 'sequence')
%     fullyConnectedLayer(net_outputs)
%     regressionLayer];

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% layers = [...
%     sequenceInputLayer(net_inputs)
%     lstmLayer(num_hidden_units, 'OutputMode', 'sequence')
%     fullyConnectedLayer(num_hidden_units)
%     fullyConnectedLayer(net_outputs)
%     regressionLayer];

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% layers = [...
%     sequenceInputLayer(net_inputs)
%     lstmLayer(num_hidden_units)
%     lstmLayer(num_hidden_units)
%     fullyConnectedLayer(net_outputs)
%     regressionLayer];

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% layers = [...
%     sequenceInputLayer(net_inputs)
%     fullyConnectedLayer(10)
%     lstmLayer(num_hidden_units)
%     lstmLayer(num_hidden_units)
%     fullyConnectedLayer(5)
%     reluLayer
%     fullyConnectedLayer(net_outputs)
%     regressionLayer];

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% layers = [...
%     sequenceInputLayer(net_inputs)
%     fullyConnectedLayer(num_hidden_units)
%     lstmLayer(5)
%     fullyConnectedLayer(num_hidden_units)
%     fullyConnectedLayer(net_outputs)
%     regressionLayer];

options = trainingOptions('adam', ...
    'MaxEpochs',400, ...
    'GradientThreshold',1, ...
    'InitialLearnRate',0.01, ... % 0.01
    'Shuffle','never', ...
    'Plots','training-progress', ...
    'ExecutionEnvironment', 'cpu', ...
    'Verbose',0);

% Define the training options
% options = trainingOptions('adam', ...
%     'MaxEpochs', 1000, ...
%     'GradientThreshold', 1, ...
%     'InitialLearnRate', 0.005, ...
%     'LearnRateSchedule', 'piecewise', ...
%     'LearnRateDropPeriod', 125, ...
%     'LearnRateDropFactor', 0.2, ...
%     'ExecutionEnvironment', 'cpu', ...
%     'Verbose', 0, ...
%     'Plots', 'training-progress');



tank_net_IMC = trainNetwork(X, T, layers, options);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Testing of Trained LSTM network using testing DATA

% data preparation for testing

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% REGRESSED INPUTS AND OUTPUTS FOR 1
u1_2test=[u1o,u1o,u1test(1:Ntest-2-1)'];  
u1_1test=[u1o,u1test(1:Ntest-1-1)'];

y1_2test=[y1o,y1o,y1test(1:Ntest-2-1)'];
y1_1test=[y1o,y1test(1:Ntest-1-1)'];

% REGRESSED INPUTS AND OUTPUTS FOR 2
u2_2test=[u2o,u2o,u2test(1:Ntest-2-1)'];  
u2_1test=[u2o,u2test(1:Ntest-1-1)'];

y2_2test=[y2o,y2o,y2test(1:Ntest-2-1)'];
y2_1test=[y2o,y2test(1:Ntest-1-1)'];

% REGRESSED INPUTS AND OUTPUTS FOR 3
u3_2test=[u3o,u3o,u3test(1:Ntest-2-1)'];  
u3_1test=[u3o,u3test(1:Ntest-1-1)'];

y3_2test=[y3o,y3o,y3test(1:Ntest-2-1)'];
y3_1test=[y3o,y3test(1:Ntest-1-1)'];

% computation of y1(k+1) and y2(k+1)
y1plus_test=[y1test(2:Ntest)'] ;
y2plus_test=[y2test(2:Ntest)'] ;
y3plus_test=[y3test(2:Ntest)'] ;

%computation of y1(k) and y2(k)
y1k_test=[y1test(1:Ntest-1)'] ;
y2k_test=[y2test(1:Ntest-1)'] ;
y3k_test=[y3test(1:Ntest-1)'] ;


Xtest=[y1plus_test;y2plus_test;y3plus_test;y1k_test;y2k_test;y3k_test;...
    y1_1test;  y2_1test; y3_1test ;y1_2test;  y2_2test ; y3_2test...
  ;u1_1test;  u2_1test; u3_1test; u1_2test;  u2_2test; u3_2test ];

% Xtest=[u1_1test;  u2_1test ; u3_1test ; u1_2test ;  u2_2test ;  u3_2test ];
Ttest=[ u1test(1:Ntest-1)'  ;   u2test(1:Ntest-1)';   u3test(1:Ntest-1)'];

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

pred_data_y_scaled = predict(tank_net_IMC,Xtest);
pred_data_y=pred_data_y_scaled ;

y1_pred=pred_data_y(1,:)  ;
y2_pred=pred_data_y(2,:)   ;
y3_pred=pred_data_y(3,:)   ;

y1_test=Ttest(1,:)   ;
y2_test=Ttest(2,:)    ;
y3_test=Ttest(3,:)    ;

t=test.testing.time(1:end-1)  ;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
subplot(3,1,1)
plot(t,y1_pred,'k-',t,y1_test,':r','LineWidth',2)
ylabel('Height 1')
subplot(3,1,2)
plot(t,y2_pred,'k-',t,y2_test,':r','LineWidth',2)
ylabel('Height 2')
subplot(3,1,3)
plot(t,y3_pred,'k-',t,y3_test,':r','LineWidth',2)
ylabel('Height 3')

% save tank_net_IMC.mat tank_net_IMC