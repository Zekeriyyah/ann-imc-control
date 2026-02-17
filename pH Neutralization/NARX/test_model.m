% load test data and model network
load('training_data_simple.mat');
load('trained_IMC_NARX_MODEL_unscaled.mat');

% prepare test data
ut = con2seq(test_dataset.u.signals.values');
yt = con2seq(test_dataset.x.signals(3).values');

inputDelays = 1:2;
feedbackDelays = 1:2;

[ushifted, xf, af, yshifted] = preparets(phModel, ut, {}, yt);
ypredicted = phModel(ushifted, xf, af);

ph_actual = cell2mat(yshifted);
ph_predicted = cell2mat(ypredicted);

ts = length(ushifted);

figure,
plot(1:ts, ph_actual, 'r', LineWidth=2); hold on;
plot(1:ts, ph_predicted,'b',LineWidth=2); hold off;

xlabel('ts');
ylabel('pH');

legend('pH_Actual', 'pH_Predicted');
title('IMC NARX MODEL NETWORK UNSCALED - open loop');
grid on;


%% generate simulink block for the trained model network

gensim(phModel);
