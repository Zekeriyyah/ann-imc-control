% load the training data
clear; clc;
load('training_data_simple.mat');


%% PREPARE INPUT AND OUTPUT DATA

% CONFIRM THAT YOU'RE USING THE RIGHT MODE OF DATA
scaled_mode = true;

switch scaled_mode  
    case 0

        [~, uo] = get_init_op();
        yo = 7;
        u = train_dataset.u.signals(1).values(:,1)';
        y = train_dataset.x.signals(3).values(:,1)';

    case 1

        [~, q3_init_ss] = get_init_op();
        u_train_un = train_dataset.u.signals(1).values(:,1)';
        y_train_un = train_dataset.x.signals(3).values(:,1)';
        y_initial = 7;

        umin=min(u_train_un)  ; umax=max(u_train_un)  ; 
        ymin=min(y_train_un)  ; ymax=max(y_train_un)  ; 

        uo= scale_input(q3_init_ss,umin,umax,0,1);
        yo = scale_input(y_initial, ymin, ymax, 0, 1);
        u = scale_input(u_train_un,umin,umax,0,1);
        y = scale_input(y_train_un,ymin,ymax,0,1);   
       
end

data_size = length(u);

ykplus1 = y(2:data_size);
yk = y(1:data_size-1);
y_1 = [yo, y(1:data_size-1-1)];
y_2 = [yo,yo, y(1:data_size-2-1)];
y_3 = [yo, yo, yo, y(1:data_size-3-1)];


u_1 = [uo, u(1:data_size-1-1)];
u_2 = [uo, uo, u(1:data_size-2-1)];
u_3 = [uo,uo, uo, u(1:data_size-3-1)];

X = [ykplus1; yk; y_1; y_2; y_3; u_1; u_2; u_3];
T = [u(1:data_size-1)];

hiddenSize = 10;
trainFcn = 'trainbr';

controller_net = feedforwardnet(hiddenSize,trainFcn);
controller_net.divideParam.trainRatio = 80/100;
controller_net.divideParam.valRatio = 10/100;
controller_net.divideParam.testRatio = 10/100;


%% SET UP THE NETWORK FOR TRAINING, THEN TRAIN

hiddenSize = 10;
trainFcn = 'trainbr';

controller_net = feedforwardnet(hiddenSize,trainFcn);
controller_net.divideParam.trainRatio = 80/100;
controller_net.divideParam.valRatio = 10/100;
controller_net.divideParam.testRatio = 10/100;

switch scaled_mode
    case 0
        [controller_net, tr] = train(controller_net, X, T);
        save('q3_net.mat', 'controller_net_un', 'tr');
    case 1
        [controller_net, tr] = train(controller_net, X, T);
        save('q3_nets.mat', "controller_net", "tr");
end

%% TEST CONTROLLER FEEDFORWARD NETWORK

close all; clear; clc;
load('training_data_simple.mat');

% CONFIRM THAT YOU'RE USING THE RIGHT FORM (scaled or unscaled) OF DATA
scaled_mode = true;

switch scaled_mode  
    case 0
        load('pH_net.mat');
        u = test_dataset.u.signals(1).values(:,1)';
        y = test_dataset.x.signals(3).values(:,1)';
        uo = u(1);
        yo = y(1);

    case 1
        % load('pH_nets.mat');
        u_test_un = test_dataset.u.signals(1).values(:,1)';
        y_test_un = test_dataset.x.signals(3).values(:,1)';

        umin=min(u_test_un)  ; umax=max(u_test_un)  ; 
        ymin=min(y_test_un)  ; ymax=max(y_test_un)  ; 

        u = scale_input(u_test_un,umin,umax,0,1);
        y = scale_input(y_test_un,ymin,ymax,0,1); 
        uo = u(1);
        yo = y(1);  
end

testDataSize = length(u);

% Regress inputs sequence
ykplus1_t = y(2:testDataSize);
yk_t = y(1:testDataSize-1);
yt_1 = [yo, y(1:testDataSize-1-1)];
yt_2 = [yo,yo, y(1:testDataSize-2-1)];
yt_3 = [yo, yo, yo, y(1:testDataSize-3-1)];

ut_1 = [uo, u(1:testDataSize-1-1)];
ut_2 = [uo, uo, u(1:testDataSize-2-1)];
ut_3 = [uo,uo, uo, u(1:testDataSize-3-1)];

% predict flowrate, the output
test_input = [ykplus1_t; yk_t; yt_1; yt_2; yt_3; ut_1; ut_2; ut_3];
inputArr = con2seq(test_input);

time = test_dataset.u.time(1:testDataSize-1)';
u_actual = u(1:testDataSize-1);

switch scaled_mode
    case 0
       load('q3_net.mat');
       u_predicted_cell= controller_net(inputArr);
       u_predicted = cell2mat(u_predicted_cell);
    case 1
       load('q3_nets.mat');
       u_predicted_cell = controller_net(inputArr);
       u_predicted = cell2mat(u_predicted_cell);
end


% Computing mse value
mse = mean(((u_actual - u_predicted).^2), 2);
fprintf('Inverse Model Network MSE: %.6f\n', mse);

% plot figure
plotFig(u_actual, u_predicted, time, scaled_mode, 'Script Validation of FFNN-IMC inverse model for pH System');

% % Plots
% % Uncomment these lines to enable various plots.

% % prepare variables (after you compute y_predicted and have y_actual)
% x = inputArr;
% t = con2seq(u_actual);
% y = con2seq(u_predicted);
% e = gsubtract(t,y);

% figure, plotperform(tr)
% figure, plottrainstate(tr)
% figure, ploterrhist(e)
% figure, plotregression(t,y)
% figure, plotresponse(t,y)
% figure, ploterrcorr(e)
% figure, plotinerrcorr(x,e)


%% GENERATE SIMULINK BLOCK FOR THE CONTROLLER NETWORK

scaled_mode = true;

switch scaled_mode
    case 0        
        load('q3_net.mat');
        gensim(controller_net);
        dt = datetime('now', 'Format', 'yyyy-MM-dd_HH-mm-ss');
        fname = sprintf('ffnnController_un_%s.mat', char(dt));
        save(fname, 'controller_net');
    case 1
        load('q3_nets.mat');
        % gensim(controller_net);
        dt = datetime('now', 'Format', 'yyyy-MM-dd_HH-mm-ss');
        fname = sprintf('ffnnController_%s.mat', char(dt));
        save(fname, 'controller_net');
end


%% HELPER FUNCTION

% plotFig   -   plot all the three heights agains time
function plotFig(uActual, uPredicted, time, scaledMode, plotTitle) 
    LW = 2.5;
    data_len = 1:600;
    xlimit = [0, 601];

    switch scaledMode
        case 0
            ylimit = [-0.1, 45];
        case 1
            ylimit = [-0.1, 1.1];
    end

    f1 = figure('Visible', 'on');

    plot(time(data_len),uActual(1,data_len),'k-','LineWidth',LW);
    hold on;
    plot(time(data_len),uPredicted(1,data_len),'r--','LineWidth',LW);
    xlabel('Time');
    ylabel('q3'); 
    xlim(xlimit);
    ylim(ylimit)
    grid off;
    legend('Actual', 'Predicted');

    sgtitle(plotTitle)
end
