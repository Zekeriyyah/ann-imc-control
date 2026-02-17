function y_pred = lstmPredictWrapper(u)
    persistent h c;
    net = evalin('base', 'net'); % Get net from workspace
    
    if isempty(h)
        h = zeros(size(net.Wf, 1), 1);
        c = zeros(size(net.Wf, 1), 1);
    end
    
    [y_pred, h, c] = predictStableLSTM(net, u, h, c);
end