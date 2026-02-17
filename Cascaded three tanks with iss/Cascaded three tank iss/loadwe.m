% Load your trained model
load('mimo_lstm_ph_model'); 

% Extract LSTM layer parameters (adjust names based on your model)
lstmLayer = net.Layers(1);  % Change index to match your LSTM layer position

% Get weights and biases
inputWeights = lstmLayer.InputWeights;    % W_i
recurrentWeights = lstmLayer.RecurrentWeights; % W_r
bias = lstmLayer.Bias;                   % b

% Get activation functions
stateActivation = lstmLayer.StateActivation;    % Usually 'tanh'
gateActivation = lstmLayer.GateActivation;      % Usually 'sigmoid'