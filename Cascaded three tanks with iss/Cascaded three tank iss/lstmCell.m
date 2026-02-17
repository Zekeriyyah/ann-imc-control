function [output, hiddenState, cellState] = lstmCell(input, hiddenState, cellState, ...
                                      inputWeights, recurrentWeights, bias)
% LSTM cell implementation for code generation
    
    % Combine input and recurrent weights
    W = inputWeights;
    R = recurrentWeights;
    b = bias;
    
    % Split bias into components (order: input, forget, cell, output)
    b_i = b(1:end/4);
    b_f = b(end/4+1:end/2);
    b_g = b(end/2+1:3*end/4);
    b_o = b(3*end/4+1:end);
    
    % Gates computation
    gates = W * input + R * hiddenState + b;
    input_gate = 1./(1 + exp(-(gates(1:end/4))));        % Sigmoid
    forget_gate = 1./(1 + exp(-(gates(end/4+1:end/2)))); % Sigmoid
    cell_gate = tanh(gates(end/2+1:3*end/4));            % Tanh
    output_gate = 1./(1 + exp(-(gates(3*end/4+1:end)))); % Sigmoid
    
    % Cell state update
    cellState = forget_gate .* cellState + input_gate .* cell_gate;
    
    % Hidden state update
    hiddenState = output_gate .* tanh(cellState);
    output = hiddenState;
end