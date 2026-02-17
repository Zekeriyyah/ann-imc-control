% MODEL TRAINING WITH UNSCALED INPUT/OUTPUT DATA

close all; clear; clc;

load('training_data_simple.mat');

% CONFIRM THAT YOU'RE USING THE RIGHT MODE OF DATA
scaled_mode = true;

switch scaled_mode  
    case 0

        [~, q3_init] = get_init_op();
        pH_initial = 7;
        q3 = train_dataset.u.signals(1).values(:,1)';
        pH = train_dataset.x.signals(3).values(:,1)';

    case 1

        [~, q3_init_ss] = get_init_op();
        u_train_un = train_dataset.u.signals(1).values(:,1)';
        y_train_un = train_dataset.x.signals(3).values(:,1)';
        y_initial = 7;

        umin=min(u_train_un)  ; umax=max(u_train_un)  ; 
        ymin=min(y_train_un)  ; ymax=max(y_train_un)  ; 

        q3_init= scale_input(q3_init_ss,umin,umax,0,1);
        pH_initial = scale_input(y_initial, ymin, ymax, 0, 1);
        q3 = scale_input(u_train_un,umin,umax,0,1);
        pH = scale_input(y_train_un,ymin,ymax,0,1);   
       
end

data_size = numel(q3);

q3_past_2 = [q3_init, q3_init, q3(1:data_size-2)];
q3_past = [q3_init, q3(1:data_size-1)];
pH_past_2 = [pH_initial, pH_initial, pH(1:data_size-2)];
pH_past = [pH_initial, pH(1:data_size-1)];

% train_data_u = [pH_past; pH_past_2; q3_past; q3_past_2];
train_data_u = [pH_past; q3_past; pH_past_2; q3_past_2];
train_data_y = pH(1:data_size);

train_data_u_dim = size(train_data_u);
train_data_y_dim = size(train_data_y);

net_inputs = train_data_u_dim(1);
net_outputs = train_data_y_dim(1);
numHiddenLayers = 128;

layers = [...
    sequenceInputLayer(net_inputs)
    lstmLayer(numHiddenLayers, 'OutputMode','sequence')
    fullyConnectedLayer(net_outputs)
    regressionLayer
];

options = trainingOptions('adam', ...
    'MaxEpochs',2000, ...
    'MiniBatchSize',32,...
    'GradientThreshold',1, ...
    'InitialLearnRate',0.01, ...
    'Shuffle','never', ...
    'Plots','training-progress', ...
    'ExecutionEnvironment', 'cpu', ...
    'Verbose',0);

switch scaled_mode
    case 0
        pH_net = trainNetwork(train_data_u, train_data_y, layers, options);
        save('pH_net.mat', 'pH_net');
    case 1
        pH_nets = trainNetwork(train_data_u, train_data_y, layers, options);
        save('pH_nets.mat', "pH_nets");
end



%% TESTING THE TRAINED NETWORK

% Network must be trained before testing

close all; clear; clc;
load('training_data_simple.mat');

% CONFIRM THAT YOU'RE USING THE RIGHT MODE OF DATA
scaled_mode = true;

switch scaled_mode  
    case 0
        load('pH_net.mat');
        q3_test = test_dataset.u.signals(1).values(:,1)';
        pH_test = test_dataset.x.signals(3).values(:,1)';
        q3_init = q3_test(1);
        pH_init = pH_test(1);

    case 1
        load('pH_nets.mat');
        u_test_un = test_dataset.u.signals(1).values(:,1)';
        y_test_un = test_dataset.x.signals(3).values(:,1)';

        umin=min(u_test_un)  ; umax=max(u_test_un)  ; 
        ymin=min(y_test_un)  ; ymax=max(y_test_un)  ; 

        q3_test = scale_input(u_test_un,umin,umax,0,1);
        pH_test = scale_input(y_test_un,ymin,ymax,0,1); 
        q3_init = q3_test(1);
        pH_init = pH_test(1);
       
end

test_data_size = numel(q3_test);

q3_test_past_2 = [q3_init, q3_init, q3_test(1:test_data_size-2)];
q3_test_past = [q3_init, q3_test(1:test_data_size-1)];
pH_test_past_2 = [pH_init, pH_init, pH_test(1:test_data_size-2)];
pH_test_past = [pH_init, pH_test(1:test_data_size-1)];

test_data_u = [pH_test_past; q3_test_past; pH_test_past_2; q3_test_past_2];
test_data_y = pH_test(1:test_data_size);

time = test_dataset.u.time(1:test_data_size)';

% Open loop

switch scaled_mode
    case 0
       pred_data_y = predict(pH_net,test_data_u);
    case 1
       pred_data_y = predict(pH_nets,test_data_u);
end

% plot figure
plotFig(test_data_y, pred_data_y, time, scaled_mode, 'Script Validation of LSTM-IMC forward model for pH System');

 
% Computing mse value
mse = mean(((test_data_y - pred_data_y).^2), 2);

fprintf('Forward Model Network MSE: %.6f\n', mse);



%% GENERATE SIMULINK BLOCK

% scaled_mode = false;
switch scaled_mode
    case 0        
        load('pH_net.mat');
        dlpH_net = dag2dlnetwork(pH_net);
        mdlInfo = exportNetworkToSimulink(dlpH_net);
        dt = datetime("now", 'Format','yyyy-MM-dd_HH-mm-ss');
        fname = sprintf('lstmModel_un_%s.mat', char(dt));
        save(fname, 'pH_net', 'dlpH_net', 'mdlInfo');
    case 1
        load('pH_nets.mat');
        dlpH_nets = dag2dlnetwork(pH_nets);
        mdlInfo = exportNetworkToSimulink(dlpH_nets);
        dt = datetime("now",'Format', 'yyyy-MM-dd_HH-mm-ss');
        fname = sprintf('lstmModel_%s.mat', char(dt));
        save(fname, 'pH_nets', 'dlpH_nets', 'mdlInfo')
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
    plot(time(data_len),pHPredicted(1,data_len),'r--','LineWidth',LW);
    xlabel('Time');
    ylabel('pH'); 
    xlim(xlimit);
    ylim(ylimit)
    grid off;
    legend('Actual', 'Predicted');

    sgtitle(plotTitle)
end