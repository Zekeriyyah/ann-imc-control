 load('inverse_model_lstm_trained.mat')
% After training, extract the weights
fprintf('Extracting trained weights...\n');

% Display the weights (you'll copy these into the initializeNetwork function)
fprintf('net.Wf = \n'); disp(inv_net.Wf);
fprintf('net.Wi = \n'); disp(inv_net.Wi);
fprintf('net.Wc = \n'); disp(inv_net.Wc);
fprintf('net.Wo = \n'); disp(inv_net.Wo);

fprintf('net.Uf = \n'); disp(inv_net.Uf);
fprintf('net.Ui = \n'); disp(inv_net.Ui);
fprintf('net.Uc = \n'); disp(inv_net.Uc);
fprintf('net.Uo = \n'); disp(inv_net.Uo);

fprintf('net.bf = \n'); disp(inv_net.bf);
fprintf('net.bi = \n'); disp(inv_net.bi);
fprintf('net.bc = \n'); disp(inv_net.bc);
fprintf('net.bo = \n'); disp(inv_net.bo);

fprintf('net.Wy = \n'); disp(inv_net.Wy);
fprintf('net.by = \n'); disp(inv_net.by);

% Also update the normalization parameters with your actual values
fprintf('Update these normalization parameters:\n');
fprintf('u1_min = %.6f; u1_max = %.6f;\n', u1_min, u1_max);
fprintf('u2_min = %.6f; u2_max = %.6f;\n', u2_min, u2_max);
fprintf('u3_min = %.6f; u3_max = %.6f;\n', u3_min, u3_max);
fprintf('y1_min = %.6f; y1_max = %.6f;\n', y1_min, y1_max);
fprintf('y2_min = %.6f; y2_max = %.6f;\n', y2_min, y2_max);
fprintf('y3_min = %.6f; y3_max = %.6f;\n', y3_min, y3_max);