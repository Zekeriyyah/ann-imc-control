% CONTROLLER TRAINING WITH SCALED/UNSCALED INPUT/OUTPUT DATA
clear; clc;
load('new_Testdata.mat');

% CONFIRM THAT YOU'RE USING THE RIGHT MODE OF DATA
scaled_mode = true;

raw_in = [u1, u2, u3];
raw_out = [y1, y2, y3];

[input, output, ~] = dataPreprocessor4Tank(raw_in, raw_out, scaled_mode);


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
        threeTankController = trainNetwork(input, output, layers, options);
        save('threeTankTrainedController.mat', 'threeTankController', 'scaled_mode');
    case 1
       threeTankController_sc = trainNetwork(input, output, layers, options);
       save('threeTankTrainedController_sc.mat', 'threeTankController_sc');
end

%% Test Model network
clear; clc;
load("test_data_3_tank.mat");
scaled_mode = true;

h1 = test.tank3.signals(1).values;
h2 = test.tank3.signals(2).values;
h3 = test.tank3.signals(3).values;
       
u1 = test.tank3.signals(4).values;
u2 = test.tank3.signals(5).values;
u3 = test.tank3.signals(6).values;

t = test.tank3.time;

test_in = [u1, u2, u3];
test_out = [h1, h2, h3];
switch scaled_mode
    case 0
        load('threeTankTrainedController.mat');
        [input, uActual, testDatasize] = dataPreprocessor3TankC(test_in, test_out, scaled_mode);
        uPredicted = predict(threeTankController, input);
        time = t(1:testDatasize)';
    case 1
        load('threeTankTrainedController_sc.mat');
        [input, uActual, testDatasize] = dataPreprocessor3TankC(test_in, test_out, scaled_mode);
        uPredicted = predict(threeTankController_sc, input);
        time = t(1:testDatasize)';
end



% plot the heights and the flowrates
plotFig(uActual, uPredicted, time, 'LSTM Inverse Model Validation with Test Data - Cascaded Three-Tank');

% Computing mse value
squared_err = zeros(size(uPredicted));

mse = mean(((uPredicted - uActual).^2), 2);
fprintf('Test Data MSE:\nu1: %d    u2: %d   u3: %d\n', mse(1), mse(2), mse(3));



%% GENERATE SIMULINK BLOCK

scaled_mode = true;
switch scaled_mode
    case 0        
        load('threeTankTrainedController.mat');
        dl_netc = dag2dlnetwork(threeTankController);
        mdlInfoC = exportNetworkToSimulink(dl_netc);
        save('dl_netC.mat', 'dl_netc', 'mdlInfoC');
    case 1
        load('threeTankTrainedController_sc.mat');
        dl_netc_s = dag2dlnetwork(threeTankController_sc);
        mdlInfoC = exportNetworkToSimulink(dl_netc_s);
        save('dl_netC_s.mat', 'dl_netc_s', 'mdlInfoC');
end



%% HELPER FUNCTIONS)

function [input, output, dataSize] = dataPreprocessor3TankC(inData, outData, scaledMode)
  
      h1_0_un = 14.29; h2_0_un = 16; h3_0_un = 11.5; 
      u1_0_un = 100; u2_0_un = 0.4; u3_0_un = 0.2;

    switch scaledMode  
    case 0
        % initialize 
        h1 = outData(1);
        h2 = outData(2);
        h3 = outData(3);
       
        u1 = inData(1);
        u2 = inData(2);
        u3 = inData(3);
        
    case 1

        h1_un = outData(:,1);
        h2_un = outData(:,2);
        h3_un = outData(:,3);
       
        u1_un = inData(:,1);
        u2_un = inData(:,2);
        u3_un = inData(:,3);

        % %%% Scale inputs/outputs
        h1min = min(h1_un); h1max = max(h1_un); h2min = min(h2_un);
        h2max = max(h2_un); h3min = min(h3_un); h3max= max(h3_un);
       
        u1min = min(u1_un); u1max = max(u1_un); u2min = min(u2_un);
        u2max = max(u2_un); u3min = min(u3_un); u3max = max(u3_un);

        h1_0 = scale_input(h1_0_un, h1min, h1max, 0,1);
        h2_0 = scale_input(h2_0_un, h2min, h2max, 0,1);
        h3_0 = scale_input(h3_0_un, h3min, h3max, 0, 1);
  
        u1_0 = scale_input(u1_0_un, u1min, u1max, 0, 1);
        u2_0 = scale_input(u2_0_un, u2min, u2max, 0, 1);
        u3_0 = scale_input(u3_0_un, u3min, u3max, 0, 1);


        h1 = scale_input(h1_un, h1min, h1max, 0, 1);
        h2 = scale_input(h2_un, h2min, h2max, 0, 1);
        h3 = scale_input(h3_un, h3min, h3max, 0, 1);
      
        u1 = scale_input(u1_un, u1min, u1max, 0, 1);
        u2 = scale_input(u2_un, u2min, u2max, 0, 1);
        u3 = scale_input(u3_un, u3min, u3max, 0, 1);

    end


    dataSize = length(u1);

    % regressed input/ouput data
    h1plus1 = [h1(2:dataSize)]; h1k = [h1(1:dataSize-1)];
    h2plus1 = [h2(2:dataSize)]; h2k = [h2(1:dataSize-1)];
    h3plus1 = [h3(2:dataSize)]; h3k = [h3(1:dataSize-1)];
    
    %u1k = [u1(1:dataSize-1)]; %u2k = [u2(1:dataSize-1)];
    h1_1 = [h1_0; h1(1:dataSize-1-1)]; h1_2 = [h1_0; h1_0; h1(1:dataSize-2-1)];
    h2_1 = [h2_0; h2(1:dataSize-1-1)]; h2_2 = [h2_0; h2_0; h2(1:dataSize-2-1)];
    h3_1 = [h3_0; h3(1:dataSize-1-1)]; h3_2 = [h3_0; h3_0; h3(1:dataSize-2-1)];
  
    u1_1 = [u1_0; u1(1:dataSize-1-1)]; u1_2 = [u1_0; u1_0; u1(1:dataSize-2-1)];
    u2_1 = [u2_0; u2(1:dataSize-1-1)]; u2_2 = [u2_0; u2_0; u2(1:dataSize-2-1)];
    u3_1 = [u2_0; u2(1:dataSize-1-1)]; u3_2 = [u3_0; u3_0; u3(1:dataSize-2-1)];
    
    in = [h1plus1, h2plus1, h3plus1, h1k, h2k, h3k,  h1_1, h2_1, h3_1, h1_2, h2_2, h3_2, u1_1, u2_1, u3_1 u1_2, u2_2, u3_2]; % 1666x20 double
    out = [u1(1:end-1), u2(1:end-1), u3(1:end-1)]; %1666x2 double
    
    input = in'; output = out';  % number of features(or responses) x time steps format
end

% % plotFig   -   plot all the three heights agains time
% function plotFig(uActual, uPredicted, time) 
%     LW = 1.4;
%     f1 = figure('Visible', 'on');
% 
%     title('three Tank Cascaded System Controller Validation');
% 
%     subplot(3,1,1);
%     plot(time,uActual(1,:),'k-','LineWidth',LW);
%     hold on;
%     plot(time,uPredicted(1,:),'r--','LineWidth',LW);
%     xlabel('Time');
%     ylabel('u1');   
%     grid on;
%     legend('Actual', 'Predicted');
% 
%     subplot(3,1,2);
%     plot(time,uActual(2,:),'k-','LineWidth',LW);
%     hold on;
%     plot(time,uPredicted(2,:),'r--','LineWidth',LW);
%     xlabel('Time');
%     ylabel('u2');
%     grid on;
%     legend('Actual', 'Predicted');
% 
%     subplot(3,1,3);
%     plot(time,uActual(3,:),'k-','LineWidth',LW);
%     hold on;
%     plot(time,uPredicted(3,:),'r--','LineWidth',LW);
%     xlabel('Time');
%     ylabel('u3');
%     grid on;
%     legend('Actual', 'Predicted');
% end

function plotFig(uActual, uPredicted, time, plotTitle) 
    LW = 2;
    data_len = 1:1500;
    xlimit = [0, 500];
    ylimit = [-0.1, 1.1];
    f1 = figure('Visible', 'on');

    subplot(3,1,1);
    plot(time(data_len),uActual(1,data_len),'k-','LineWidth',LW);
    hold on;
    plot(time(data_len),uPredicted(1,data_len),'r--','LineWidth',LW);
    xlabel('Time');
    ylabel('u1'); 
    xlim(xlimit);
    ylim(ylimit)
    grid off;
    legend('Actual', 'Predicted');

    subplot(3,1,2);
    plot(time(data_len),uActual(2,data_len),'k-','LineWidth',LW);
    hold on;
    plot(time(data_len),uPredicted(2,data_len),'r--','LineWidth',LW);
    xlabel('Time');
    ylabel('u2');
    ylim(ylimit);
    xlim(xlimit);
    grid off;
    legend('Actual', 'Predicted');

    subplot(3,1,3);
    plot(time(data_len),uActual(3,data_len),'k-','LineWidth',LW);
    hold on;
    plot(time(data_len),uPredicted(3,data_len),'r--','LineWidth',LW);
    xlabel('Time');
    ylabel('u3');
    ylim(ylimit);
    xlim(xlimit);
    grid off;
    legend('Actual', 'Predicted');
    sgtitle(plotTitle)
end