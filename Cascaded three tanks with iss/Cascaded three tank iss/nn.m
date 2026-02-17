% Clear workspace
clear all
clc

% Load data
load train_data
load test_data

% Extract signals
yy1 = train.training.signals(1).values;
yy2 = train.training.signals(3).values;
yy3 = train.training.signals(5).values;

uu1 = train.training.signals(2).values;
uu2 = train.training.signals(4).values;
uu3 = train.training.signals(6).values;

% Scaling parameters
low = -1; 
high = 1;

% Get min/max for scaling
u1_min = min(uu1); u2_min = min(uu2); u3_min = min(uu3);
u1_max = max(uu1); u2_max = max(uu2); u3_max = max(uu3);

y1_min = min(yy1); y2_min = min(yy2); y3_min = min(yy3);
y1_max = max(yy1); y2_max = max(yy2); y3_max = max(yy3);

% Scale training data
u1 = linear_interpolation(uu1, u1_min, u1_max, low, high);
u2 = linear_interpolation(uu2, u2_min, u2_max, low, high);
u3 = linear_interpolation(uu3, u3_min, u3_max, low, high);

y1 = linear_interpolation(yy1, y1_min, y1_max, low, high);
y2 = linear_interpolation(yy2, y2_min, y2_max, low, high);
y3 = linear_interpolation(yy3, y3_min, y3_max, low, high);

% Initial conditions (scaled)
yo = [14.29; 13.51; 16.06];
uo = [100; 0.4; 0.2]; 
y1o = linear_interpolation(yo(1), y1_min, y1_max, low, high);
y2o = linear_interpolation(yo(2), y2_min, y2_max, low, high);
y3o = linear_interpolation(yo(3), y3_min, y3_max, low, high);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Prepare PROPER training data for LSTM
% We need to create sequences of outputs to predict inputs

Ntrain = length(u1);
sequence_length = 3; % Using 3 time steps as history

% Initialize cell arrays for LSTM
X_inv = {};
T_inv = {};

for i = sequence_length:Ntrain-1
    % Input sequence: [y(k-2), y(k-1), y(k)]
    input_seq = [y1(i-2:i)' y2(i-2:i)' y3(i-2:i)']';
    
    % Target: u(k)
    target = [u1(i); u2(i); u3(i)];
    
    X_inv{end+1} = input_seq;
    T_inv{end+1} = target;
end

% Convert to cell arrays
X_inv = X_inv';
T_inv = T_inv';

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Network Architecture
input_size = size(X_inv{1}, 1);  % Should be 9 (3 outputs × 3 time steps)
num_hidden_units = 20;
output_size = size(T_inv{1}, 1); % Should be 3 (3 inputs)

layers = [
    sequenceInputLayer(input_size)
    lstmLayer(num_hidden_units)
    fullyConnectedLayer(output_size)
    regressionLayer];

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Training Options
options = trainingOptions('adam', ...
    'MaxEpochs', 100, ...
    'MiniBatchSize', 64, ...
    'GradientThreshold', 1, ...
    'InitialLearnRate', 0.005, ...
    'Shuffle', 'every-epoch', ...
    'Plots', 'training-progress', ...
    'Verbose', 1);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Train Inverse Model
tank_net_IMC = trainNetwork(X_inv, T_inv, layers, options);

% Save model
save('tank_net_IMC_corrected.mat', 'tank_net_IMC', 'u1_min', 'u1_max', ...
     'u2_min', 'u2_max', 'u3_min', 'u3_max', 'y1_min', 'y1_max', ...
     'y2_min', 'y2_max', 'y3_min', 'y3_max', 'low', 'high');

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Helper function for scaling
function y = linear_interpolation(x, xmin, xmax, ymin, ymax)
    y = ymin + (x - xmin) * (ymax - ymin) / (xmax - xmin);
end