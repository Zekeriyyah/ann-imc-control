% MODEL TRAINING WITH SCALED/UNSCALED INPUT/OUTPUT DATA
clear; clc;
load('train_data.mat');

% CONFIRM THAT YOU'RE USING THE RIGHT MODE OF DATA
scaled_mode = true;

[input, output, ~] = dataPreprocessor4Tank(train, 'train4', scaled_mode);



%% Train model network
inputDim = size(input);
outputDim = size(output);

numInput = inputDim(1); numOutput = outputDim(1); numHiddenLayer = 128;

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
        fourTankModel = trainNetwork(input, output, layers, options);
        save('fourTankTrainedModel2.mat', 'fourTankModel')
       
    case 1
       fourTankModel_sc = trainNetwork(input, output, layers, options);
       save('fourTankTrainedModel_sc2.mat', 'fourTankModel_sc')
       
end

%% Test Model network
clear; clc;
load("test_data.mat")
scaled_mode = true;

switch scaled_mode
    case 0
        load('fourTankTrainedModel.mat');
        [input, hActual, time] = dataPreprocessor4Tank(test, 'test4', scaled_mode);
        hPredicted = predict(fourTankModel, input);
    case 1
        load('fourTankTrainedModel_sc2.mat');
        [input, hActual, time] = dataPreprocessor4Tank(test, 'test4', scaled_mode);
        hPredicted = predict(fourTankModel_sc, input);
end



% plot the heights and the flowrates
plotFig(hActual, hPredicted, time, 'LSTM Script Validation of the forward Model - Cascaded Four-Tank');

% Computing mse value
squared_err = zeros(size(hPredicted));

mse = mean(((hPredicted - hActual).^2), 2);
fprintf('Test Data MSE:\nh1: %d    h2: %d  h3: %d  h4: %d\n', mse(1), mse(2), mse(3), mse(4));



%% GENERATE SIMULINK BLOCK

scaled_mode = true;
switch scaled_mode
    case 0        
        load('fourTankTrainedModel.mat');
        dl_net = dag2dlnetwork(fourTankModel);
        mdlInfo = exportNetworkToSimulink(dl_net);
        save('dl_net.mat', 'dl_net', 'mdlInfo');
    case 1
        load('fourTankTrainedModel_sc2.mat');
        dl_nets = dag2dlnetwork(fourTankModel_sc);
        mdlInfo = exportNetworkToSimulink(dl_nets);
        save('dl_nets2.mat', 'dl_nets', 'mdlInfo');
end



%% HELPER FUNCTIONS)

function [input, output, time, dataSize] = dataPreprocessor4Tank(dataObject, varName, scaledMode)
  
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

        h1_0 = scale_input(h1_0_un, h1min, h1max, 0,1);
        h2_0 = scale_input(h2_0_un, h2min, h2max, 0,1);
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
    
    h1_1 = [h1_0; h1(1:dataSize-1)]; h1_2 = [h1_0; h1_0; h1(1:dataSize-2)];
    h2_1 = [h2_0; h2(1:dataSize-1)]; h2_2 = [h2_0; h2_0; h2(1:dataSize-2)];
    h3_1 = [h3_0; h3(1:dataSize-1)]; h3_2 = [h3_0; h3_0; h3(1:dataSize-2)];
    h4_1 = [h4_0; h4(1:dataSize-1)]; h4_2 = [h4_0; h4_0; h4(1:dataSize-2)];
    u1_1 = [u1_0; u1(1:dataSize-1)]; u1_2 = [u1_0; u1_0; u1(1:dataSize-2)];
    u2_1 = [u2_0; u2(1:dataSize-1)]; u2_2 = [u2_0; u2_0; u2(1:dataSize-2)];
    
    %in = [h1_1, h2_1, h3_1, h4_1, h1_2, h2_2, h3_2, h4_2, u1, u2, u1_1, u2_1]; % 1667x12 double
    %in = [h1_1, h2_1, h3_1, h4_1, h1_2, h2_2, h3_2, h4_2, u1_1, u2_1, u1_2, u2_2]; % 1667x12 double
    in = [h1_1, h2_1, h3_1, h4_1, u1_1, u2_1, h1_2, h2_2, h3_2, h4_2, u1_2, u2_2]; % 1667x12 double - scenario 2
    %in = [h1_2, h2_2, h3_2, h4_2, h1_1, h2_1, h3_1, h4_1, u1_1, u2_1, u1, u2]; % 1667x12 double - scenario 1
    out = [h1(1:dataSize), h2(1:dataSize), h3(1:dataSize), h4(1:dataSize)]; %1667x4 double
    
    input = in'; output = out';  % number of features(or responses) x time steps format
    time = dataObject.(varName).time;

end

% % plotFig   -   plot all the four heights agains time
% function plotFig(hActual, hPredicted, time) 
%     LW = 1.4;
%     f1 = figure('Visible', 'on');
% 
%     title('Four Tank Cascaded System Validation');
% 
%     subplot(4,1,1);
%     plot(time,hActual(1,:),'k-','LineWidth',LW);
%     hold on;
%     plot(time,hPredicted(1,:),'r--','LineWidth',LW);
%     xlabel('Time');
%     ylabel('h1');   
%     grid on;
%     legend('Actual', 'Predicted');
% 
%     subplot(4,1,2);
%     plot(time,hActual(2,:),'k-','LineWidth',LW);
%     hold on;
%     plot(time,hPredicted(2,:),'r--','LineWidth',LW);
%     xlabel('Time');
%     ylabel('h2');
%     grid on;
%     legend('Actual', 'Predicted');
% 
%     subplot(4,1,3);
%     plot(time,hActual(3,:),'k-','LineWidth',LW);
%     hold on;
%     plot(time,hPredicted(3,:),'r--','LineWidth',LW);
%     xlabel('Time');
%     ylabel('h3');
%     grid on;
%     legend('Actual', 'Predicted');
% 
%     subplot(4,1,4);
%     plot(time,hActual(4,:),'k-','LineWidth',LW);
%     hold on;
%     plot(time,hPredicted(4,:),'r--','LineWidth',LW);
%     xlabel('Time');
%     ylabel('h4');
%     grid on;
%     legend('Actual', 'Predicted');
% 
% end


% plotFig   -   plot all the three heights agains time
function plotFig(hActual, hPredicted, time, plotTitle) 
    LW = 2;
    xlimit = [0, 1000];
    ylimit = [-0.1, 1.1];

   f1 = figure('Visible', 'on');

    subplot(4,1,1);
    plot(time,hActual(1,:),'k-','LineWidth',LW);
    hold on;
    plot(time,hPredicted(1,:),'r--','LineWidth',LW);
    xlabel('Time');
    ylabel('h1');
    xlim(xlimit);
    ylim(ylimit);
    grid off;
    legend('Actual', 'Predicted');

    subplot(4,1,2);
    plot(time,hActual(2,:),'k-','LineWidth',LW);
    hold on;
    plot(time,hPredicted(2,:),'r--','LineWidth',LW);
    xlabel('Time');
    ylabel('h2');
    xlim(xlimit);
    ylim(ylimit);
    grid off;
    legend('Actual', 'Predicted');

    subplot(4,1,3);
    plot(time,hActual(3,:),'k-','LineWidth',LW);
    hold on;
    plot(time,hPredicted(3,:),'r--','LineWidth',LW);
    xlabel('Time');
    ylabel('h3');
    xlim(xlimit);
    ylim(ylimit);
    grid off;
    legend('Actual', 'Predicted');

    subplot(4,1,4);
    plot(time,hActual(4,:),'k-','LineWidth',LW);
    hold on;
    plot(time,hPredicted(4,:),'r--','LineWidth',LW);
    xlabel('Time');
    ylabel('h4');
    xlim(xlimit);
    ylim(ylimit);
    grid off;
    legend('Actual', 'Predicted');

    sgtitle(plotTitle)
end