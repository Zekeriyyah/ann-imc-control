clc
clear all
close all
load('mimo_lstm_pH_model.mat')

num_hidden_units=10;

Wu1 = [net.Wi; net.Wf; net.Wc; net.Wo];  % Combined input weights
WR1 = [net.Ui; net.Uf; net.Uc; net.Uo];  % Combined recurrent weights
b1 = [net.bi; net.bf; net.bc; net.bo];   % Combined biases
Wy = net.Wy;  % Output weights
by = net.by;  % Output bias




%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Define the model weights and biases for each LSTM layer
% First LSTM Layer
Wi1 = Wu1(1:num_hidden_units,:);  % Forget gate input weights (layer 1)
Ui1 = WR1(1:num_hidden_units,:);  % Forget gate recurrent weights (layer 1)
bi1 = b1(1:num_hidden_units,:);  % Forget gate biases (layer 1)

Wf1 = Wu1(num_hidden_units+1:2*num_hidden_units,:);  % Input gate input weights (layer 1)
Uf1 = WR1(num_hidden_units+1:2*num_hidden_units,:);  % Input gate recurrent weights (layer 1)
bf1 = b1(num_hidden_units+1:2*num_hidden_units,:);  % Input gate biases (layer 1)

Wc1 = Wu1(2*num_hidden_units+1:3*num_hidden_units,:);  % Output gate input weights (layer 1)
Uc1 = WR1(2*num_hidden_units+1:3*num_hidden_units,:);  % Output gate recurrent weights (layer 1)
bc1 = b1(2*num_hidden_units+1:3*num_hidden_units,:);  % Output gate biases (layer 1)

Wo1 = Wu1(3*num_hidden_units+1:4*num_hidden_units,:);  % Cell state input weights (layer 1)
Uo1 = WR1(3*num_hidden_units+1:4*num_hidden_units,:);  % Cell state recurrent weights (layer 1)
bo1 = b1(3*num_hidden_units+1:4*num_hidden_units,:);  % Cell state biases (layer 1)


save mimolstm_pH_dataaa.mat Wu1 WR1 b1 Wy by
% load('training_data_simple.mat')
load('mimolstm_pH_dataaa.mat')
% net_inputs=4;
num_hidden_units=10 ;


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Define the model weights and biases for each LSTM layer
% First LSTM Layer
Wi1 = Wu1(1:num_hidden_units,:);  % Forget gate input weights (layer 1)
Ui1 = WR1(1:num_hidden_units,:);  % Forget gate recurrent weights (layer 1)
bi1 = b1(1:num_hidden_units,:);  % Forget gate biases (layer 1)

Wf1 = Wu1(num_hidden_units+1:2*num_hidden_units,:);  % Input gate input weights (layer 1)
Uf1 = WR1(num_hidden_units+1:2*num_hidden_units,:);  % Input gate recurrent weights (layer 1)
bf1 = b1(num_hidden_units+1:2*num_hidden_units,:);  % Input gate biases (layer 1)

Wc1 = Wu1(2*num_hidden_units+1:3*num_hidden_units,:);  % Output gate input weights (layer 1)
Uc1 = WR1(2*num_hidden_units+1:3*num_hidden_units,:);  % Output gate recurrent weights (layer 1)
bc1 = b1(2*num_hidden_units+1:3*num_hidden_units,:);  % Output gate biases (layer 1)

Wo1 = Wu1(3*num_hidden_units+1:4*num_hidden_units,:);  % Cell state input weights (layer 1)
Uo1 = WR1(3*num_hidden_units+1:4*num_hidden_units,:);  % Cell state recurrent weights (layer 1)
bo1 = b1(3*num_hidden_units+1:4*num_hidden_units,:);  % Cell state biases (layer 1)



% % Second LSTM Layer
% Wi2 = Wu2(1:num_hidden_units,:);  % Forget gate input weights (layer 1)
% Ui2 = WR2(1:num_hidden_units,:);  % Forget gate recurrent weights (layer 1)
% bi2 = b2(1:num_hidden_units,:);  % Forget gate biases (layer 1)
% 
% Wf2 = Wu2(num_hidden_units+1:2*num_hidden_units,:);  % Input gate input weights (layer 1)
% Uf2 = WR2(num_hidden_units+1:2*num_hidden_units,:);  % Input gate recurrent weights (layer 1)
% bf2 = b2(num_hidden_units+1:2*num_hidden_units,:);  % Input gate biases (layer 1)
% 
% Wc2 = Wu2(2*num_hidden_units+1:3*num_hidden_units,:);  % Output gate input weights (layer 1)
% Uc2 = WR2(2*num_hidden_units+1:3*num_hidden_units,:);  % Output gate recurrent weights (layer 1)
% bc2 = b2(2*num_hidden_units+1:3*num_hidden_units,:);  % Output gate biases (layer 1)
% 
% Wo2 = Wu2(3*num_hidden_units+1:4*num_hidden_units,:);  % Cell state input weights (layer 1)
% Uo2 = WR2(3*num_hidden_units+1:4*num_hidden_units,:);  % Cell state recurrent weights (layer 1)
% bo2 = b2(3*num_hidden_units+1:4*num_hidden_units,:);  % Cell state biases (layer 1)


% Wy=poly_net.Layers(3,1).Weights ;
% by=poly_net.Layers(3,1).Bias ;
