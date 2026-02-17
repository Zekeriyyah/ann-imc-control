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

u_1 = [uo, u(1:data_size-1)];
u_2 = [uo, uo, u(1:data_size-2)];

y_1 = [yo, y(1:data_size-1)];
y_2 = [yo,yo, y(1:data_size-2)];

X = [y_1;y_2;u_1;u_2];
T = [y(1:data_size)];


%% SET UP THE NETWORK FOR TRAINING, THEN TRAIN

hiddenSize = 10;
trainFcn = 'trainbr';


ffnn_model_net = feedforwardnet(hiddenSize, trainFcn);
ffnn_model_net.divideParam.trainRatio = 80/100;
ffnn_model_net.divideParam.valRatio = 10/100;
ffnn_model_net.divideParam.testRatio = 10/100;

switch scaled_mode
    case 0
        [ffnn_model_net_un, tr_un] = train(ffnn_model_net, X, T);
        save('pH_net.mat', 'ffnn_model_net_un', 'tr');
    case 1
        [ffnn_model_net, tr] = train(ffnn_model_net, X, T);
        save('pH_nets.mat', "ffnn_model_net", "tr");
end

%% TEST MODEL NETWORK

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
        y_actual = y;

    case 1
        load('pH_nets.mat');
        u_test_un = test_dataset.u.signals(1).values(:,1)';
        y_test_un = test_dataset.x.signals(3).values(:,1)';

        umin=min(u_test_un)  ; umax=max(u_test_un)  ; 
        ymin=min(y_test_un)  ; ymax=max(y_test_un)  ; 

        u = scale_input(u_test_un,umin,umax,0,1);
        y = scale_input(y_test_un,ymin,ymax,0,1); 
        uo = u(1);
        yo = y(1);
        y_actual = y;       
end

testDataSize = length(u);


ut_1 = [uo, u(1:testDataSize-1)];
ut_2 = [uo, uo, u(1:testDataSize-2)];

yt_1 = [yo, y_actual(1:testDataSize-1)];
yt_2 = [yo,yo, y_actual(1:testDataSize-2)];

test_input = [yt_1;yt_2;ut_1;ut_2];
inputArr = con2seq(test_input);

time = test_dataset.u.time(1:testDataSize)';

switch scaled_mode
    case 0
       load('pH_net.mat');
       y_predicted_cell = ffnn_model_net_un(inputArr);
       y_predicted = cell2mat(y_predicted_cell);
    case 1
       load('pH_nets.mat');
       y_predicted_cell = ffnn_model_net(inputArr);
       y_predicted = cell2mat(y_predicted_cell);
end


% plot figure
plotFig(y_actual, y_predicted, time, scaled_mode, 'Script Validation of FFNN-IMC forward model for pH System');

% % Plots
% % Uncomment these lines to enable various plots.

% % prepare variables (after you compute y_predicted and have y_actual)
% x = inputArr;
% t = con2seq(y_actual);
% y = con2seq(y_predicted);
% e = gsubtract(t,y);

% figure, plotperform(tr)
% figure, plottrainstate(tr)
% figure, ploterrhist(e)
% figure, plotregression(t,y)
% figure, plotresponse(t,y)
% figure, ploterrcorr(e)
% figure, plotinerrcorr(x,e)


% Computing mse value
mse = mean(((y_actual - y_predicted).^2), 2);

fprintf('Forward Model Network MSE: %.6f\n', mse);



%% GENERATE SIMULINK BLOCK

scaled_mode = true;

switch scaled_mode
    case 0        
        load('pH_net.mat');
        gensim(ffnn_model_net_un);
        dt = datetime('now', 'Format', 'yyyy-MM-dd_HH-mm-ss');
        fname = sprintf('ffnnModel_un_%s.mat', char(dt));
        save(fname, 'ffnn_model_net_un');
    case 1
        load('pH_nets.mat');
        gensim(ffnn_model_net)
        dt = datetime('now', 'Format', 'yyyy-MM-dd_HH-mm-ss');
        fname = sprintf('ffnnModel_%s.mat', char(dt));
        save(fname, 'ffnn_model_net');
end




%% HELPER FUNCTION

% plotFig   -   plot all the three heights agains time
function plotFig(pHActual, pHPredicted, time, scaledMode, plotTitle) 
    LW = 2.5;
    data_len = 1:601;
    xlimit = [0, 601];

    switch scaledMode
        case 0
            ylimit = [-0.1, 14];
        case 1
            ylimit = [-0.1, 1.1];
    end

    f1 = figure('Visible', 'on');

    plot(time(data_len),pHActual(1,data_len),'k-','LineWidth',LW);
    hold on;
    plot(time(data_len),pHPredicted(1,data_len),'r-.','LineWidth',LW);
    xlabel('Time');
    ylabel('pH'); 
    xlim(xlimit);
    ylim(ylimit)
    grid off;
    legend('Actual', 'Predicted');

    sgtitle(plotTitle)
end

