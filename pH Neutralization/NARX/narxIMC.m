% Define IMC tuning parameter
lambda = 0.5; % Adjust this value for better performance

% Define Discrete IMC Filter (First-Order Low-Pass)
IMC_filter = tf([lambda], [1, lambda - 1], 1);  % Sample time = 1

% Use inverse model to compute control input
u_control = inverseNet(x_inv, xi_inv, ai_inv);  % inverseNet prediction

% Convert to matrix and apply IMC filter
u_control_mat = cell2mat(u_control);
u_filtered = filter([lambda], [1, lambda - 1], u_control_mat);  % Filtered control input

% Convert filtered input to cell for NARX simulation
u_filtered_seq = con2seq(u_filtered);  % Convert matrix to cell format

% Prepare data and simulate the forward model (NARX)
[x_cl, xi_cl, ai_cl, ~] = preparets(net, u_filtered_seq, {}, {});
y_cl = net(x_cl, xi_cl, ai_cl);  % Simulated closed-loop system response

% Plot IMC Control Input vs Reference
figure;
subplot(2,1,1);
plot(cell2mat(T), 'b', 'LineWidth', 1.5); hold on;
plot(u_filtered, 'r--', 'LineWidth', 1.5);
legend('Reference Output (T)', 'Filtered Control Input (u_{IMC})');
title('IMC Control Input vs Reference');
xlabel('Time Steps'); ylabel('Control Input');
grid on;

% Plot Closed-Loop System Output
subplot(2,1,2);
plot(cell2mat(T), 'b', 'LineWidth', 1.5); hold on;
plot(cell2mat(y_cl), 'm--', 'LineWidth', 1.5);
legend('Reference Output (T)', 'Closed-Loop System Output');
title('IMC Closed-Loop Output via Forward NARX');
xlabel('Time Steps'); ylabel('System Output');
grid on;
