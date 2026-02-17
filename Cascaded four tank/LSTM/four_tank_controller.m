% CONTROLLER TRAINING WITH SCALED/UNSCALED INPUT/OUTPUT DATA
clear; clc;
load('train_data.mat');

% CONFIRM THAT YOU'RE USING THE RIGHT MODE OF DATA
scaled_mode = true;

[input, output, ~] = dataPreprocessor4TankC(train, 'train4', scaled_mode);



%% Train model network
inputDim = size(input);
outputDim = size(output);

numInput = inputDim(1); numOutput = outputDim(1); numHiddenLayer = 256;

layers = [...
    sequenceInputLayer(numInput)
    lstmLayer(numHiddenLayer, 'OutputMode', 'sequence')
    fullyConnectedLayer(numOutput)
    regressionLayer];

options = trainingOptions('adam', ...
    'MaxEpochs',2000, ...
    'MiniBatchSize',32,...
    'GradientThreshold',1, ...
    'InitialLearnRate',0.01, ...
    'Shuffle','never', ...
    'Plots','training-progress', ...
    'ExecutionEnvironment', 'cpu', ...
    'Verbose',0);
%%
switch scaled_mode
    case 0
        fourTankController = trainNetwork(input, output, layers, options);
        save('fourTankTrainedController2.mat', 'fourTankController', 'scaled_mode');
    case 1
       fourTankController_sc = trainNetwork(input, output, layers, options);
       save('fourTankTrainedController_sc2.mat', 'fourTankController_sc');
end

%% Test Model network
clear; clc;
load("test_data.mat")
scaled_mode = true;

switch scaled_mode
    case 0
        load('fourTankTrainedController.mat');
        [input, uActual, time] = dataPreprocessor4TankC(test, 'test4', scaled_mode);
        uPredicted = predict(fourTankController, input);
    case 1
        load('fourTankTrainedController_sc2.mat');
        [input, uActual, time] = dataPreprocessor4TankC(test, 'test4', scaled_mode);
        uPredicted = predict(fourTankController_sc, input);
end



% plot the heights and the flowrates
plotFig(uActual, uPredicted, time,'LSTM Script Validation of the Inverse Model - Cascaded Four-Tank');

% Computing mse value
squared_err = zeros(size(uPredicted));

mse = mean(((double(uPredicted) - uActual).^2), 2);
fprintf('Test Data MSE:\nu1: %d    u2: %d\n', mse(1), mse(2));



%% GENERATE SIMULINK BLOCK

scaled_mode = true;
switch scaled_mode
    case 0        
        load('fourTankTrainedController.mat');
        dl_netc = dag2dlnetwork(fourTankController);
        mdlInfoC = exportNetworkToSimulink(dl_netc);
        save('dl_netC3.mat', 'dl_netc', 'mdlInfoC');
    case 1
        load('fourTankTrainedController_sc2.mat');
        dl_netc_s = dag2dlnetwork(fourTankController_sc);
        mdlInfoC = exportNetworkToSimulink(dl_netc_s);
        save('dl_netC_s3.mat', 'dl_netc_s', 'mdlInfoC');
end



%% HELPER FUNCTIONS)

function [input, output, time, dataSize] = dataPreprocessor4TankC(dataObject, varName, scaledMode)
  
     h1_0_un = 14; h2_0_un = 11.1; h3_0_un = 11.5; h4_0_un = 15;

     u1_0_un = 121; u2_0_un = 126;


    switch scaledMode  
    case 0
        % initialize 
        h1 = dataObject.(varName).signals(2).values;
        h2 = dataObject.(varName).signals(5).values;
        h3 = dataObject.(varName).signals(1).values;
        h4 = dataObject.(varName).signals(4).values;

        u1 = dataObject.(varName).signals(3).values;
        u2 = dataObject.(varName).signals(6).values;
        
    case 1

        h1_un = dataObject.(varName).signals(2).values;
        h2_un = dataObject.(varName).signals(5).values;
        h3_un = dataObject.(varName).signals(1).values;
        h4_un = dataObject.(varName).signals(4).values;

        u1_un = dataObject.(varName).signals(3).values;
        u2_un = dataObject.(varName).signals(6).values;

        % %%% Scale inputs/outputs
        h1min = min(h1_un); h1max = max(h1_un); h2min = min(h2_un);
        h2max = max(h2_un); h3min = min(h3_un); h3max = max(h3_un);
        h4min = min(h4_un); h4max = max(h4_un);
        u1min = min(u1_un); u1max = max(u1_un); u2min = min(u2_un);
        u2max = max(u2_un);

        h1_0 = scale_input(h1_0_un, h1min, h1max, 0, 1);
        h2_0 = scale_input(h2_0_un, h2min, h2max, 0, 1);
        h3_0 = scale_input(h3_0_un, h3min, h3max, 0, 1);
        h4_0 = scale_input(h4_0_un, h4min, h4max, 0, 1);
        u1_0 = scale_input(u1_0_un, u1min, u1max, 0, 1);
        u2_0 = scale_input(u2_0_un, u2min, u2max, 0, 1);


        h1 = scale_input(h1_un, h1min, h1max, 0, 1);
        h2 = scale_input(h2_un, h2min, h2max, 0, 1);
        h3 = scale_input(h3_un, h3min, h3max, 0, 1);
        h4 = scale_input(h4_un, h4min, h4max, 0, 1);

        u1 = scale_input(u1_un, u1min, u1max, 0, 1);
        u2 = scale_input(u2_un, u2min, u2max, 0, 1);
       
    end


    dataSize = size(u1,1);
    
    % regressed input/ouput data
    h1plus1 = [h1(2:dataSize)]; h1k = [h1(1:dataSize-1)];
    h2plus1 = [h2(2:dataSize)]; h2k = [h2(1:dataSize-1)];
    h3plus1 = [h3(2:dataSize)]; h3k = [h3(1:dataSize-1)];
    h4plus1 = [h4(2:dataSize)]; h4k = [h4(1:dataSize-1)];
    %u1k = [u1(1:dataSize-1)]; %u2k = [u2(1:dataSize-1)];
    h1_1 = [h1_0; h1(1:dataSize-1-1)]; h1_2 = [h1_0; h1_0; h1(1:dataSize-2-1)];
    h2_1 = [h2_0; h2(1:dataSize-1-1)]; h2_2 = [h2_0; h2_0; h2(1:dataSize-2-1)];
    h3_1 = [h3_0; h3(1:dataSize-1-1)]; h3_2 = [h3_0; h3_0; h3(1:dataSize-2-1)];
    h4_1 = [h4_0; h4(1:dataSize-1-1)]; h4_2 = [h4_0; h4_0; h4(1:dataSize-2-1)];
    u1_1 = [u1_0; u1(1:dataSize-1-1)]; u1_2 = [u1_0; u1_0; u1(1:dataSize-2-1)];
    u2_1 = [u2_0; u2(1:dataSize-1-1)]; u2_2 = [u2_0; u2_0; u2(1:dataSize-2-1)];
    
    %in = [h1plus1, h2plus1, h3plus1, h4plus1, h1k, h2k, h3k, h4k,  h1_1, h2_1, h3_1, h4_1, h1_2, h2_2, h3_2, h4_2, u1k, u2k, u1_1, u2_1]; % 1666x20 double
    %in = [h1plus1, h2plus1, h3plus1, h4plus1, h1k, h2k, h3k, h4k, h1_1, h2_1, h3_1, h4_1, h1_2, h2_2, h3_2, h4_2, u1_1, u2_1, u1_2, u2_2]; % 1666x20 double
    in = [h1plus1, h2plus1, h3plus1, h4plus1, h1k, h2k, h3k, h4k, h1_1, h2_1, h3_1, h4_1, u1_1, u2_1, h1_2, h2_2, h3_2, h4_2,  u1_2, u2_2]; % 1666x20 double - secnario 2
    %in = [h1_2, h2_2, h3_2, h4_2,  h1_1, h2_1, h3_1, h4_1, h1k, h2k, h3k, h4k, h1plus1, h2plus1, h3plus1, h4plus1, u1_1, u2_1, u1k, u2k]; % 1666x20 double - scenario 1
    out = [u1(1:dataSize-1), u2(1:dataSize-1)]; %1666x2 double
    
    input = in'; output = out';  % number of features(or responses) x time steps format
    t = dataObject.(varName).time;
    time = t(1:dataSize-1);

end

% % plotFig   -   plot all the four heights agains time
% function plotFig(uActual, uPredicted, time) 
%     LW = 1.4;
%     f1 = figure('Visible', 'on');
% 
%     sgtitle('Script Validation Using Test Data - Cascaded Four-Tank System');
% 
%     subplot(2,1,1);
%     plot(time,uActual(1,:),'k-','LineWidth',LW);
%     hold on;
%     plot(time,uPredicted(1,:),'r--','LineWidth',LW);
%     xlabel('Time');
%     ylabel('u1');   
%     grid on;
%     legend('Actual', 'Predicted');
% 
%     subplot(2,1,2);
%     plot(time,uActual(2,:),'k-','LineWidth',LW);
%     hold on;
%     plot(time,uPredicted(2,:),'r--','LineWidth',LW);
%     xlabel('Time');
%     ylabel('u2');
%     grid on;
%     legend('Actual', 'Predicted');
% end

function plotFig(uActual, uPredicted, time, plotTitle) 
    LW = 2;
    data_len = 1:666;
    xlimit = [0, 1000];
    ylimit = [-0.1, 1.1];
    f1 = figure('Visible', 'on');

    subplot(2,1,1);
    plot(time(data_len),uActual(1,data_len),'k-','LineWidth',LW);
    hold on;
    plot(time(data_len),uPredicted(1,data_len),'r--','LineWidth',LW);
    xlabel('Time');
    ylabel('u1'); 
    xlim(xlimit);
    ylim(ylimit)
    grid off;
    legend('Actual', 'Predicted');

    subplot(2,1,2);
    plot(time(data_len),uActual(2,data_len),'k-','LineWidth',LW);
    hold on;
    plot(time(data_len),uPredicted(2,data_len),'r--','LineWidth',LW);
    xlabel('Time');
    ylabel('u2');
    ylim(ylimit);
    xlim(xlimit);
    grid off;
    legend('Actual', 'Predicted');

    sgtitle(plotTitle)
end