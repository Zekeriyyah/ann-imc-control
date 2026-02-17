clear; clc;
load('ferm_data_bank3.mat');

%% Data preprocessing for training
d_train = training_data.ferm_dataset.signals(4).values;
x_train = training_data.ferm_dataset.signals(1).values;
d_test = testing_data.ferm_dataset.signals(4).values;
x_test = testing_data.ferm_dataset.signals(1).values;
time = testing_data.ferm_dataset.time;


[XTrain, YTrain, dataSize] = dataPreprocessorFerm(d_train, x_train, true);


%% Train model network

outputDim = size(YTrain); inputDim = size(XTrain);
numInputs = inputDim(1); numOutputs = outputDim(1);

numHiddenUnits = 8;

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


ferm_nets = trainNetwork(XTrain, YTrain, layers, options);

%% Testing fermentor model LSTM Network

[XTest, YTest, dataSize_t] = dataPreprocessorFerm(d_test, x_test, true);
x_actual = YTest;
x_predicted = double(predict(ferm_nets, XTest));

LW = 2;

f1 = figure('Visible', 'on');
    plot(time(2:500),x_predicted(2:500)','k-','LineWidth',LW)
    hold on
    plot(time(2:500),x_actual(2:500)','r--','LineWidth',LW)
    xlabel('Time')
    ylabel('X')
    title('SCRIPT VALIDATION OF LSTM MODEL - FERMENTOR SYSTEM')
    grid off
    legend('Predicted', 'Actual');
 
% Computing mse value

mse = mean(((x_predicted - x_actual).^2), 2);
fprintf('Test Data of fermentor lstm model MSE:  %d\n', mse);

%% Generating deep learning block for the network

dl_nets = dag2dlnetwork(ferm_nets);
mdlInfo = exportNetworkToSimulink(dl_nets);
dt = datetime('now', 'Format', 'yyyy-MM-dd_HH-mm-ss');
filename = sprintf('ferm_model_S4_%s.mat', char(dt));
save(filename, 'ferm_nets', 'dl_nets', 'mdlInfo');



%% HELPER FUNCTIONS

% function [XTrain, YTrain] = prepareData(in, out, param)
% 
% 
%     x_tr = in(1:end-1);
%     d_tr = out(1:end-1);
%     dset = out(2:end);
% 
%     N = length(x_tr);
%     Nwin = param(3);
%     lagY = param(2);
%     lagX = param(1);
% 
% 
%     minIdx = max(lagY, lagX) + Nwin;
%     numSamples = N - Nwin - minIdx + 1;
% 
%     XTrain = cell(numSamples, 1);
%     YTrain = zeros(numSamples, 1);
% 
%     for i = 1:numSamples
%         idx = i + minIdx - 1;
%         X = zeros(Nwin, 1 + (lagY+1) + (lagX+1));
%         for t = 1:Nwin
%             rowIdx = idx - Nwin + 1;
%             row = [dset(rowIdx)];
%             for l = 0:lagY
%                 row = [row, d_tr(rowIdx-l)];
%             end
%             for l = 0:lagX
%                 row = [row, x_tr(rowIdx-l)];
%             end
%             X(t,:) = row;
%         end
%         XTrain{i} = X.';
%         YTrain(i) = d_tr(idx+1);
%     end
% 
% end


function [input, output, dataSize] = dataPreprocessorFerm(inData, outData, scaledMode)
  
     d_init = 0.20;   x_init = 6.0677;

    switch scaledMode  
    case 0
        % initialize 
        d = inData(:,1);              
        x = outData(:, 1);
                
    case 1
        
        d_un = inData(:, 1);
        x_un = outData(:, 1);
        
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


    dk_1 = [d0; d(1:dataSize-1)];
    dk_2 = [d0; d0; d(1:dataSize-2)];

    xk_1 = [x0; x(1:dataSize-1)];
    xk_2 = [x0; x0; x(1:dataSize-2)];
    
    in = [xk_1, xk_2, dk_1, dk_2];
    out = [x(1:dataSize)];

    input = in'; output = out';
end