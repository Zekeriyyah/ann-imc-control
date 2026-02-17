% Run this in MATLAB Command Window BEFORE simulation
modelWorkspace = get_param('A_SIM_IMC_3TANK', 'ModelWorkspace');
modelWorkspace.assignin('modelPath', fullfile(pwd, 'mimo_lstm_3Tank_model.mat'));