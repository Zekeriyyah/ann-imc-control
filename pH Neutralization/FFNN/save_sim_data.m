%% SCRIPT TO AUTOMATICALLY SAVE CLOSELOOP SIMULATION DATA FROM SIMULINK
% USED IN THE stopfcn

scriptPath = fileparts(matlab.desktop.editor.getActiveFilename);
resultsFolder = fullfile(scriptPath, 'results\Closeloop Simulation Results');

% Create the folder if it doesn't exist
if ~exist(resultsFolder, 'dir')
    mkdir(resultsFolder);
end

% Save with timestamp
dt = datetime('now', 'Format', 'yyyy-MM-dd_HH-mm-ss');
fname = sprintf('pHSimulationData_%s.mat', char(dt));
filename = fullfile(resultsFolder, fname);
save(filename, 'pH_sim_data', 'ISE', 'ITSE', 'IAE', 'ITAE');