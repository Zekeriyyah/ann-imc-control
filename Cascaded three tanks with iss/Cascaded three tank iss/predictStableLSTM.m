function [y_pred, h_new, c_new] = predictStableLSTM(net, u, h_prev, c_prev)
    % LSTM step
    f = sigmoid(net.Wf * u + net.Uf * h_prev + net.bf);
    i = sigmoid(net.Wi * u + net.Ui * h_prev + net.bi);
    o = sigmoid(net.Wo * u + net.Uo * h_prev + net.bo);
    c_tilde = tanh(net.Wc * u + net.Uc * h_prev + net.bc);
    
    % Update states
    c_new = f .* c_prev + i .* c_tilde;
    h_new = o .* tanh(c_new);
    
    % Output
    y_pred = net.Wy * h_new + net.by;
end