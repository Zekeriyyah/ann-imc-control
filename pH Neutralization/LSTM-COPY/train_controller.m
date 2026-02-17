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


% INPUT OUTPUT DATA REGRESSION

q3_past = [q3_init, q3(1:data_size-1-1)];
q3_past_2 = [q3_init, q3_init, q3(1:data_size-2-1)];
q3_past_3 = [q3_init, q3_init, q3_init, q3(1:data_size-3-1)];

pH_future = pH(2:data_size);
pH_present = pH(1:data_size-1);
pH_past = [pH_initial, pH(1:data_size-1-1)];
pH_past_2 = [pH_initial, pH_initial, pH(1:data_size-2-1)];
pH_past_3 = [pH_initial, pH_initial, pH_initial, pH(1:data_size-3-1)];


train_data_u = [pH_future; pH_present; pH_past; pH_past_2; pH_past_3; q3_past; q3_past_2; q3_past_3];
train_data_y = q3(1:data_size-1);

train_data_u_dim = size(train_data_u);
train_data_y_dim = size(train_data_y);

net_inputs = train_data_u_dim(1);
net_outputs = train_data_y_dim(1);
num_hidden_units = 5;

layers = [...
    sequenceInputLayer(net_inputs)
    lstmLayer(num_hidden_units,'OutputMode','sequence')
    fullyConnectedLayer(num_hidden_units)
    fullyConnectedLayer(net_outputs)
    regressionLayer
    ];

options = trainingOptions('adam', ...
    'MaxEpochs',1000, ...
    'GradientThreshold',1, ...
    'InitialLearnRate',0.01, ...
    'Shuffle','every-epoch', ...
    'Plots','training-progress', ...
    'Verbose',0);

switch scaled_mode
    case 0
        q3_net = trainNetwork(train_data_u, train_data_y, layers, options);
    case 1
        q3_nets = trainNetwork(train_data_u, train_data_y, layers, options);
end



%% TESTING THE TRAINED CONTROLLER NETWORK

% Network must be trained before testing

close all; clc;

% CONFIRM THAT YOU'RE USING THE RIGHT MODE OF DATA
scaled_mode = true;

switch scaled_mode  
    case 0

        q3_test = test_dataset.u.signals(1).values(:,1)';
        pH_test = test_dataset.x.signals(3).values(:,1)';
        q3_init = q3_test(1);
        pH_init = pH_test(1);

    case 1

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

% INPUT OUTPUT DATA REGRESSION

q3_test_past = [q3_init, q3_test(1:test_data_size-1-1)];
q3_test_past_2 = [q3_init, q3_init, q3_test(1:test_data_size-2-1)];
q3_test_past_3 = [q3_init, q3_init, q3_init, q3_test(1:test_data_size-3-1)];

pH_test_future = pH(2:test_data_size);
pH_test_present = pH(1:test_data_size-1);
pH_test_past = [pH_initial, pH(1:test_data_size-1-1)];
pH_test_past_2 = [pH_initial, pH_initial, pH(1:test_data_size-2-1)];
pH_test_past_3 = [pH_initial, pH_initial, pH_initial, pH(1:test_data_size-3-1)];

test_data_u = [pH_test_future; pH_test_present; pH_test_past; pH_test_past_2; pH_test_past_3; q3_test_past; q3_test_past_2; q3_test_past_3];
test_data_y = q3_test(1:test_data_size-1);

time = test_dataset.u.time(1:test_data_size-1)';

% Open loop

switch scaled_mode
    case 0
       pred_data_y = predict(q3_net,test_data_u, 'MiniBatchSize', test_data_size);
    case 1
       pred_data_y = predict(q3_nets,test_data_u, 'MiniBatchSize', test_data_size);
end

LW = 1.4;

f1 = figure(1);
    plot(time,pred_data_y,'k-','LineWidth',LW)
    hold on
    plot(time,test_data_y,'r--','LineWidth',LW)
    xlabel('Time (s)')
    ylabel('Flowrate')
    title('Validation Data (Open Loop)')
    grid on
    legend('Predicted', 'Actual');
 
% Computing mse value
squared_err = (pred_data_y - test_data_y').^2;
sum_sqErr = 0;
for i=1:size(squared_err)
    sum_sqErr = sum_sqErr+squared_err(1,i);
end

mse_value = sum_sqErr/length(pred_data_y);

fprintf('Test Data MSE (Open Loop) for the controller: %.6f\n', mse_value);


%% GENERATE SIMULINK BLOCK

% scaled_mode = false;
switch scaled_mode
    case 0        
        % load('trainedController_unscaled.mat');
        dlq3_net = dag2dlnetwork(q3_net);
        controllerInfo = exportNetworkToSimulink(dlq3_net);
    case 1
        % load('trainedController_scaled.mat');
        dlq3_nets = dag2dlnetwork(q3_nets);
        controllerInfo = exportNetworkToSimulink(dlq3_nets);
end


%% SAVE TRAINED NETWORK

% scaled_mode = false;
switch scaled_mode
    case 0
        save('trainedController_unscaled.mat', 'q3_net', 'dlq3_net');
    case 1
        save('trainedController_scaled.mat', 'q3_nets', 'dlq3_nets')
end

%% LOAD MODEL FOR SIMULATION
load('trainedController_unscaled.mat');
load('trainedController_scaled.mat')
