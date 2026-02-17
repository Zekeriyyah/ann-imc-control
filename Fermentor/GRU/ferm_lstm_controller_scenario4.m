clear; clc;
load('ferm_data_bank3.mat');

%% Data preprocessing for training
d_train = training_data.ferm_dataset.signals(4).values;
x_train = training_data.ferm_dataset.signals(1).values;
d_test = testing_data.ferm_dataset.signals(4).values;
x_test = testing_data.ferm_dataset.signals(1).values;
time = testing_data.ferm_dataset.time;


[XTrain, YTrain, dataSize] = dataPreprocessorFermCont(x_train, d_train, true);


%% Train model network

outputDim = size(YTrain); inputDim = size(XTrain);
numInputs = inputDim(1); numOutputs = outputDim(1);

numHiddenUnits = 128;

layers = [...
    sequenceInputLayer(numInputs)
    lstmLayer(numHiddenUnits, 'OutputMode', 'sequence')
    fullyConnectedLayer(numOutputs)
    regressionLayer];

options = trainingOptions('adam', ...
    'MaxEpochs',2000, ...
    'MiniBatchSize',32,...
    'GradientThreshold',1, ...
    'InitialLearnRate',0.01, ...
    'Shuffle','never', ...
    'Plots','training-progress', ...
    'ExecutionEnvironment', 'cpu', ...
    'Verbose',1);


ferm_nets_c = trainNetwork(XTrain, YTrain, layers, options);

%% Testing fermentor model LSTM Network

[XTest, YTest, dataSize_t] = dataPreprocessorFermCont(x_test, d_test, true);
d_actual = YTest;
d_predicted = double(predict(ferm_nets_c, XTest));

LW = 2;

f1 = figure('Visible', 'on');
    plot(time(2:500),d_predicted(2:500)','k-','LineWidth',LW)
    hold on
    plot(time(2:500),d_actual(2:500)','r--','LineWidth',LW)
    xlabel('Time')
    ylabel('D')
    title('SCRIPT VALIDATION OF INVERSE LSTM MODEL - FERMENTOR SYSTEM')
    grid off
    legend('Predicted', 'Actual');
 
% Computing mse value

mse = mean(((d_predicted - d_actual).^2), 2);
fprintf('Test Data MSE:  %d\n', mse);

%% Generating deep learning block for the network

dl_nets_c = dag2dlnetwork(ferm_nets_c);
mdlInfo_c = exportNetworkToSimulink(dl_nets_c);
dt = datetime('now', 'Format', 'yyyy-MM-dd_HH-mm-ss');
filename = sprintf('ferm_controller_S4_%s.mat', char(dt));
save(filename, 'ferm_nets_c', 'dl_nets_c', 'mdlInfo_c');



%% HELPER FUNCTIONS

function [input, output, dataSize] = dataPreprocessorFermCont(inData, outData, scaledMode)
  
     d_init = 0.20;   x_init = 6.0677;

    switch scaledMode  
    case 0
        % initialize 
        d = outData(:,1);              
        x = inData(:, 1);
                
    case 1
        
        d_un = outData(:, 1);
        x_un = inData(:, 1);
        
        d_max = max(d_un);
        d_min = min(d_un);
        x_max = max(x_un);
        x_min = min(x_un);
               
        d0 = scale_input(d_init, d_min, d_max, 0, 1);
        x0 = scale_input(x_init, x_min, x_max, 0, 1);
        d = scale_input(d_un, d_min, d_max, 0, 1);
        x = scale_input(x_un, x_min, x_max, 0, 1);

    end


    dataSize = length(x);

    % regressed input/ouput data


    xkplus1 = [x(2:dataSize)];

    dk = [d(1:end-1)];
    dk_1 = [d0; d(1:dataSize-1-1)];
    dk_2 = [d0; d0; d(1:dataSize-2-1)];
    dk_3 = [d0; d0; d0; d(1:dataSize-3-1)];

    xk = x(1:dataSize-1);
    xk_1 = [x0; x(1:dataSize-1-1)];
    xk_2 = [x0; x0; x(1:dataSize-2-1)];
    xk_3 = [x0; x0; x0; x(1:dataSize-3-1)];
    
    % in = [xkplus1, xk, xk_1, xk_2, xk_3, dk_1, dk_2, dk_3];
    in = [xkplus1, xk, xk_1, xk_2, dk_1, dk_2]; % mode_2
    out = [d(1:dataSize-1)];

    input = in'; output = out';
end