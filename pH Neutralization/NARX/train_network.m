% Training NARX Model

 clear; clc;

%==============================================

load("training_data_simple.mat")

[~, q3_init_ss] = get_init_op();

u_train_un = train_dataset.u.signals(1).values(:,1)';
y_train_un = train_dataset.x.signals(3).values(:,1)';

% scaled input and output
% xmin=min(u_train_un)  ; xmax=max(u_train_un)  ; 
% ymin=min(y_train_un)  ; ymax=max(y_train_un)  ; 

% uo = scale_input(q3_init_ss,xmin,xmax,0,1);
% u = scale_input(u_train_un,xmin,xmax,0,1);
% y = scale_input(y_train_un,ymin,ymax,0,1);

% unscaled input and output
uo = q3_init_ss;
u = u_train_un;
y = y_train_un;

% Convert to cell array
X = con2seq(u);  
T = con2seq(y);  

inverseInputs = T(1:end); 
inverseTargets = X(1:end);

% Create a Nonlinear Autoregressive Network with External Input
inputDelays = 1:4;
feedbackDelays = 1:4;
hiddenLayerSize = 10;


% Create the inverse NARX network
invInputDelays = 1:4;
invFeedbackDelays = 1:4;
invHiddenLayerSize = 10;

%% TRAIN MODEL NETWORK V01 - OPEN-LOOP

clc;
clear Xs_om1 Ts_om1 xi_om1 ai_om1 

% Choose a Training Function
trainFcn = 'trainbr';  % Bayesian Regularization backpropagation

phModel_01 = narxnet(inputDelays,feedbackDelays,hiddenLayerSize,'open',trainFcn);

% Prepare the Data for Training and Simulation

[Xs_om1,xi_om1,ai_om1,Ts_om1] = preparets(phModel_01,X,{},T);

% Setup Division of Data for Training, Validation, Testing
phModel_01.divideFcn = 'dividerand';
phModel_01.divideParam.trainRatio = 70/100;
phModel_01.divideParam.valRatio = 15/100;
phModel_01.divideParam.testRatio = 15/100;

% Train the Network
[phModel_01,tr] = train(phModel_01,Xs_om1,Ts_om1,xi_om1,ai_om1);




%% TRAIN MODEL NETWORK V02 - OPEN-LOOP

clc;
clear Xs_om2 Ts_om2 xi_om2 ai_om2 

% Choose a Training Function
trainFcn = 'trainbr';  % ----- backpropagation

phModel_02 = narxnet(inputDelays,feedbackDelays,hiddenLayerSize,'open',trainFcn);

% Prepare the Data for Training and Simulation

[Xs_om2,xi_om2,ai_om2,Ts_om2] = preparets(phModel_02,X,{},T);

% Setup Division of Data for Training, Validation, Testing
phModel_02.divideFcn = 'dividerand';
phModel_02.divideParam.trainRatio = 90/100;
phModel_02.divideParam.valRatio = 5/100;
phModel_02.divideParam.testRatio = 5/100;

% Train the Network
[phModel_02,tr] = train(phModel_02,Xs_om2,Ts_om2,xi_om2,ai_om2);

%% TEST MODEL NETWORK V01 - OPEN-LOOP

[y_pred_om1, xf_om1, af_om1] = phModel_01(Xs_om1, xi_om1, ai_om1);

x = 0:1:1000;         % Example x data
y1 = cell2mat(Ts_om1(6197:end));         % First dataset
y2 = cell2mat(y_pred_om1(6197:end));          % Second dataset

figure;              % Create a new figure
plot(x, y1, 'b', 'LineWidth', 2);  % Plot y1 in red
hold on;                             % Hold the plot for overlaying y2
plot(x, y2, 'r', 'LineWidth', 2);  % Plot y2 in blue
hold off;

xlabel('x');
ylabel('y');
legend('y1 = y_actual', 'y2 = y_predicted');
title('NARX MODEL NETWORK SIMULATION V01-OPEN-LOOP');
grid on;



%% TRAIN MODEL NETWORK V01 - CLOSE-LOOP
% initing condition of variables
clc;
clear Xs_cm1 ypred_cm1 xi_cm1 ai_cm1 Ts_cm1 ypred_cm1 xf_cm1 af_cm1 y_actual y_predicted;

phModelC_01 = closeloop(phModel_01);

[Xs_cm1, xi_cm1, ai_cm1, Ts_cm1] = preparets(phModelC_01, X, {}, T);

[ypred_cm1, xf_cm1, af_cm1] = phModelC_01(Xs_cm1, xi_cm1, ai_cm1);

x = 0:1:1000;
y_actual = cell2mat(Ts_cm1(1, 6197:end));
y_predicted = cell2mat(ypred_cm1(1, 6197:end));

figure;
plot(x, y_actual, 'b', 'LineWidth', 2); hold on;
plot(x, y_predicted, 'r', 'LineWidth', 2); hold off;

xlabel('x');
ylabel('y');
legend('y_actual', 'y_predicted');
title('NARX MODEL NETWORK SIMULATION V01-CLOSE-LOOP');
grid on;






%% TEST MODEL NETWORK V02 - OPEN-LOOP

% Get the test data
u_test_m02 = con2seq(test_dataset.u.signals.values');
ph_test_m02 = con2seq(test_dataset.x.signals(3).values');

[u_shifted, ui_om2, ai_om2, ph_shifted] = preparets(phModel_02, u_test_m02,{}, ph_test_m02);

[ph_predicted, xf_om2, af_om2] = phModel_02(u_shifted, ui_om2, ai_om2);

Ts = length(u_shifted);         % Example x data

figure;              % Create a new figure
plot(1:Ts, cell2mat(ph_shifted), 'r', 'LineWidth', 2);  % Plot y1 in red
hold on;                             % Hold the plot for overlaying y2
plot(1:Ts, cell2mat(ph_predicted), 'b', 'LineWidth', 2);  % Plot y2 in blue
hold off;

xlabel('Time(s)');
ylabel('pH');
legend('pH_Actual', 'pH_Predicted');
title('NARX MODEL NETWORK TEST SIMULATION V02-OPEN-LOOP ( trainbr --- dividerand )');
grid on;

%% TRAIN CONTROLLER (INVERSE) NETWORK V01 - WITH OPEN-LOOP
load('OpenLoopModel_V01.mat');
% ypred_om1 = phModel(Xs_om1,xi_om1,ai_om1);  % Get NARX output (system response)

% Swapping pHModel output as input to phControl (inverse network)
clear Xs_oc1 Ts_oc1 xi_oc1 ai_oc1 phControl_01;

% Choose a Training Function
trainFcn = 'traincgb';  % Bayesian Regularization backpropagation

   
invFeedbackDelays = [];
phControl_01 = narxnet(invInputDelays, invFeedbackDelays, invHiddenLayerSize, 'open', trainFcn);

% % Prepare data for training the inverse model
[Xs_oc1,xi_oc1,ai_oc1,Ts_oc1] = preparets(phControl_01, T, {}, X);

% Setup Division of Data for Training, Validation, Testing
phControl_01.divideFcn = 'dividerand';
phControl_01.divideParam.trainRatio = 90/100;
phControl_01.divideParam.valRatio = 5/100;
phControl_01.divideParam.testRatio = 5/100;


% Train the inverse model
[phControl_01, tr] = train(phControl_01, Xs_oc1, Ts_oc1, xi_oc1, ai_oc1);



%% %% TRAIN CONTROLLER (INVERSE) NETWORK V02 - WITH OPEN-LOOP - MANUAL DATA PREPROCESSING

% ypred_om1 = phModel(Xs_om1,xi_om1,ai_om1);  % Get NARX output (system response)

% Swapping pHModel output as input to phControl (inverse network)
clear Xs_oc2 Ts_oc2 xi_oc2 ai_oc2 phControl_02;
   
% Choose a Training Function
trainFcn = 'trainbr';  % Bayesian Regularization backpropagation


invFeedbackDelays = [];
phControl_02 = narxnet(invInputDelays, invFeedbackDelays, invHiddenLayerSize, 'open', trainFcn);

% % Prepare data for training the inverse model
%[Xs_oc2,xi_oc2,ai_oc2,Ts_oc2] = preparets(phControl_02, T, X, {});
Xs_oc2 = T(length(inputDelays) + 1: end);
xi_oc2 = T(1:length(inputDelays));
ai_oc2 = {};
Ts_oc2 = X(length(inputDelays)+1: end);
if (length(Xs_oc2) == length(Ts_oc2))
    for i = 1:length(Ts_oc2)
        Xs_oc2{2,i} = Ts_oc2{1,i};
    end
end

for i = 1:length(inputDelays)
    xi_oc2{2,i} = X{1,i};
end


% Setup Division of Data for Training, Validation, Testing
phControl_02.divideFcn = 'dividerand';
phControl_02.divideParam.trainRatio = 90/100;
phControl_02.divideParam.valRatio = 5/100;
phControl_02.divideParam.testRatio = 5/100;


% Train the inverse model
[phControl_02, tr] = train(phControl_02, Xs_oc2, Ts_oc2, xi_oc2, ai_oc2);





%% %% %% TRAIN CONTROLLER (INVERSE) NETWORK V03 - WITH OPEN-LOOP - MANUAL DATA PREPROCESSING

% ypred_om1 = phModel(Xs_om1,xi_om1,ai_om1);  % Get NARX output (system response)

% Swapping pHModel output as input to phControl (inverse network)
clear Xs_oc3 Ts_oc3 xi_oc3 ai_oc3 phControl_03;
   
% Choose a Training Function
trainFcn = 'trainbr';  % Bayesian Regularization backpropagation


invFeedbackDelays = [];
phControl_03 = narxnet(invInputDelays, invFeedbackDelays, invHiddenLayerSize, 'open', trainFcn);

% % Prepare data for training the inverse model
%[Xs_oc3,xi_oc3,ai_oc3,Ts_oc3] = preparets(phControl_03, T, X, {});
Xs_oc3 = T(length(inputDelays) + 1: end);
xi_oc3 = T(1:length(inputDelays));
ai_oc3 = {};
Ts_oc3 = X(length(inputDelays)+1: end);
if (length(Xs_oc3) == length(Ts_oc3))
    for i = 1:length(Ts_oc3)
        Xs_oc3{2,i} = Ts_oc3{1,i};
    end
end

for i = 1:length(inputDelays)
    xi_oc3{2,i} = X{1,i};
end


% Setup Division of Data for Training, Validation, Testing
phControl_03.divideFcn = 'divideblock';
phControl_03.divideParam.trainRatio = 70/100;
phControl_03.divideParam.valRatio = 15/100;
phControl_03.divideParam.testRatio = 15/100;


% Train the inverse model
[phControl_03, tr] = train(phControl_03, Xs_oc3, Ts_oc3, xi_oc3, ai_oc3);



%% %% TRAIN CONTROLLER (INVERSE) NETWORK V04 - WITH OPEN-LOOP

% Swapping pHModel output as input to phControl (inverse network)
% load('OpenLoopModel_V01.mat');
% ypred_om1 = phModel(Xs_om1,xi_om1,ai_om1);  % Get NARX output (system response)


clear Xs_oc4 Ts_oc4 xi_oc4 ai_oc4 phControl_04;

% Choose a Training Function
trainFcn = 'traincgf';  % Bayesian Regularization backpropagation

   
invFeedbackDelays = 1:4;
phControl_04 = narxnet(invInputDelays, invFeedbackDelays, invHiddenLayerSize, 'open', trainFcn);

% % Prepare data for training the inverse model
[Xs_oc4,xi_oc4,ai_oc4,Ts_oc4] = preparets(phControl_04, T, {}, X);

% Setup Division of Data for Training, Validation, Testing
phControl_04.divideFcn = 'divideblock';
phControl_04.divideParam.trainRatio = 90/100;
phControl_04.divideParam.valRatio = 5/100;
phControl_04.divideParam.testRatio = 5/100;


% Train the inverse model
[phControl_04, tr] = train(phControl_04, Xs_oc4, Ts_oc4, xi_oc4, ai_oc4);


%% TEST CONTROLLER (INVERSE) NETWORK V04 - OPEN-LOOP

% Get the test data
u_test_c04 = con2seq(test_dataset.u.signals.values');
ph_test_c04 = con2seq(test_dataset.x.signals(3).values');

[ph_shifted, phi_oc4, ai_oc4, u_shifted] = preparets(phControl_04, ph_test_c04,{}, u_test_c04);

% % % Prepare data for training the inverse model
% %[Xs_oc2,xi_oc2,ai_oc2,Ts_oc2] = preparets(phControl_02, T, X, {});
% 
% ph_shifted = ph_test_c05(length(inputDelays) + 1: end);
% phi_oc5 = ph_test_c05(1:length(inputDelays));
% ai_oc5 = {};
% u_shifted = u_test_c05(length(inputDelays)+1: end);
% if (length(ph_shifted) == length(u_shifted))
%     for i = 1:length(u_shifted)
%         ph_shifted{2,i} = u_shifted{1,i};
%     end
% end
% 
% for i = 1:length(inputDelays)
%     phi_oc5{2,i} = u_test_c05{1,i};
% end

[u_predicted, uf_oc4, af_oc4] = phControl_04(ph_shifted, phi_oc4, ai_oc4);

Ts = length(u_shifted);         % Example x data

figure;              % Create a new figure
plot(1:Ts, cell2mat(u_shifted), 'r', 'LineWidth', 2);  % Plot y1 in red
hold on;                             % Hold the plot for overlaying y2
plot(1:Ts, cell2mat(u_predicted), 'b', 'LineWidth', 2);  % Plot y2 in blue
hold off;

xlabel('Time(s)');
ylabel('pH');
legend('pH_Actual', 'pH_Predicted');
title(sprintf('NARX CONTROLLER(INVERSE) NETWORK TEST SIMULATION V04-OPEN-LOOP ( %s --- %s )', trainFcn, phControl_04.divideFcn));
grid on;


%% %% TRAIN CONTROLLER (INVERSE) NETWORK V05 - WITH OPEN-LOOP

% Swapping pHModel output as input to phControl (inverse network)
% load('OpenLoopModel_V01.mat');
[ypred_om5, xf_om5, ai_om5] = phModel_02(Xs_om2,xi_om2,ai_om2);  % Get NARX output (system response)

ypred_om5_mat = cell2mat(ypred_om5);
Xs_om2_mat = cell2mat(Xs_om2);

if length(Xs_om2_mat) == length(ypred_om5_mat)
    for i = 1:length(ypred_om5_mat)
        ypred_om5_mat(2,i) = Xs_om2_mat(1,i);
    end
end

clear Xs_oc5 Ts_oc5 xi_oc5 ai_oc5 phControl_05;

% Choose a Training Function
trainFcn = 'traincgp';  % Bayesian Regularization backpropagation

   
invFeedbackDelays = 1:4;
phControl_05 = narxnet(invInputDelays, invFeedbackDelays, invHiddenLayerSize, 'open', trainFcn);

% % Prepare data for training the inverse model
% [Xs_oc5,xi_oc5,ai_oc5,Ts_oc5] = preparets(phControl_05, T, {}, X);
[Xs_oc5,xi_oc5,ai_oc5,Ts_oc5] = preparets(phControl_05, con2seq(ypred_om5_mat), {}, con2seq(Xs_om2_mat(1, :)));

% Setup Division of Data for Training, Validation, Testing
phControl_05.divideFcn = 'dividerand';
phControl_05.divideParam.trainRatio = 90/100;
phControl_05.divideParam.valRatio = 5/100;
phControl_05.divideParam.testRatio = 5/100;


% Train the inverse model
[phControl_05, tr] = train(phControl_05, Xs_oc5, Ts_oc5, xi_oc5, ai_oc5);



%% TESTING THE INVERSE NETWORK V01- CLOSE-LOOP

[u, xf_control, af_control] = phControl_CL(Xshifted_c,xi_c, ai_c);
% ts = 0:1:7000;
% u_pred = cell2mat(u(1:7001)); u_true = cell2mat(Tshifted_c(1:7001));

plot(ts,u_true, 'b', 'Linewidth', 2); hold on;
plot(ts, u_pred,'r', 'Linewidth', 2); hold off;

legend('u_trueValue','u_predicted');




%% CONVERT THE NETWORK TO CLOSE-LOOP AND SAVE FOR SIMULATION
[phModel_CL, xfc_m, afc_m] = closeloop(phModel,xi_m, ai_m);
[phControl_CL, xfc_cl, afc_cl] = closeloop(phControl, xi_c, ai_c);

% gensim(phModel_CL);
% gensim(phControl_CL);


%% TRYING THE CLOSE LOOP FOR SIMULATION
[Xshifted_c1,xi_c1,ai_c1,Tshifted_c1] = preparets(phControl_CL, inverseInputs, {}, inverseTargets);
[uc1, xfc1_control, afc1_control] = phControl_CL(Xshifted_c1,xi_c1, ai_c1);
ts = 0:1:7000;
u_pred = cell2mat(uc1(1:7001)); u_true = cell2mat(Tshifted_c1(1:7001));

plot(ts,u_true, 'b', 'linewidth', 2); hold on;
plot(ts, u_pred,'r', 'Linewidth', 2); hold off;

legend('u_true','u_predicted');
title('INVERSE NETWORK CLOSE-LOOP SIMULATION V01')







%% 

% Save both the phModel and phControl narx network (including useful
% variables)
numInputDelay = length(inputDelays);
numFeedbackDelay = length(feedbackDelays);
save('IMC_Controller_Model_pH.mat', 'phModel','phControl', 'xi_plant','ai_plant', 'xi_inv', 'ai_inv', 'xmin', 'xmax', 'ymin', 'ymax','numInputDelay', 'numFeedbackDelay');

%% GENERATING SIMULINK BLOCK FOR MODEL AND CONTROLLER

load('IMC_Controller_Model_pH.mat');
gensim(phModel);
gensim(phControl);

%% GENERATING FUNCTION FOR phModel and phControl
genFunction(phModel,'phModelFunc');   % as matlab function
genFunction(phControl, 'phControllerFunc')

% genFunction(phModel, 'phModelFunc','MatrixOnly','yes'); % as matrix only function
% genFunction(phControl, 'phControllerFunc','MatrixOnly','yes');

%% 
% Simulate the NARX model using the same input used for training
for i = 1:length(X)
    % Extract both input and feedback (2 rows, single column)
    x_t = X(:, i);  % x_t is a 2x1 cell array

    [y_pred, xi_plant, ai_plant] = phModelFunc(x_t, xi_plant, ai_plant);
    
    % Extract predicted and target values
    y_val = y_pred{1};   % prediction output
    t_val = T{i};        % ground truth (target) at that timestep
    u_val = X{1, i};     % input value at that timestep (for display)

    fprintf('%3d: input = %.4f   predicted = %.4f   target = %.4f\n', ...
        i, u_val, y_val, t_val);
end


%% % Plots
% Uncomment these lines to enable various plots.
% figure, plotperform(tr)
% figure, plottrainstate(tr)
% figure, ploterrhist(e)
% figure, plotregression(t,y)
% figure, plotresponse(t,y)
% figure, ploterrcorr(e)
% figure, plotinerrcorr(x,e)

%% SAVE NETWORKS

% save('OpenLoopModel_V01', 'phModel_01', 'Xs_om1', 'Ts_om1', 'xi_om1', 'ai_om1');
save('OpenLoopModel_V02', 'phModel_02', 'Xs_om2', 'Ts_om2', 'xi_om2', 'ai_om2');
% save('OpenLoopControl_V02', 'phControl_02', 'Xs_oc2', 'Ts_oc2', 'xi_oc2', 'ai_oc2')
% save('OpenLoopControl_V01', 'phControl_01', 'Xs_oc1', 'Ts_oc1', 'xi_oc1', 'ai_oc1')
% save('CloseLoopModel_V01', 'phModelC_01', 'Xs_cm1', 'ypred_cm1', 'xf_cm1','af_cm1')

% view(phControl_02)


%% GENERATE SIMULINK
% load('OpenLoopControl_V01.mat'); load('OpenLoopModel_V01.mat'); load('OpenLoopControl_V02.mat');

% gensim(phModel_01);
% gensim(phModel_02);
% gensim(phControl_01);
% gensim(phControl_02);
% gensim(phModelC_01)
% gensim(phControl_04);
gensim(phControl_05);


%%
% view(phModel_02)
view(phControl_04)