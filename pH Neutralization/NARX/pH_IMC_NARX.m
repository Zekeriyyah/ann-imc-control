% IMC Closed-Loop Control for pH Plant with Dynamic Setpoint

clear; clc;

% =======================================

% Load trained neural network (plant model) and inverse model (controller)
load('IMC_Controller_Model_pH.mat');  % Plant model and controller (NARX)

%% 

% =======================================
% Define initial desired output (Setpoint)
T = 100;  % Total number of time steps (or iterations)
setpoint = ones(1, T) * 7;  % Default setpoint = 7 (pH)

% Create a dynamic setpoint that changes at some intervals
setpoint(1:20) = 6.5;       % Setpoint = 6.5 for the first 20 steps
setpoint(21:40) = 7;        % Setpoint = 7 for steps 21 to 40
setpoint(41:60) = 6.8;      % Setpoint = 6.8 for steps 41 to 60
setpoint(61:80) = 7.2;      % Setpoint = 7.2 for steps 61 to 80
setpoint(81:T) = 7;         % Setpoint = 7 for the remaining steps

% Initialize system states and variables
u_plant = zeros(1, T);    % Control input for plant
y_plant = zeros(1, T);    % Output (measured pH value)
e = zeros(1, T);          % Error signal
u_control = zeros(1, T);  % Control signal from inverse model
y_plant(1) = 6.5;         % Initial pH value (initial plant state)
u_control(1) = 0.5;       % Initial control input

% =======================================
% IMC filter (First-order low-pass filter)
lambda = 0.1; % Adjust this for better performance
IMC_filter = tf([lambda], [1, lambda-1], 1);  % Discrete IMC filter

% Simulate the system (Closed-loop IMC Control)
for t = 2:T
    % Compute error signal (e = Desired Output - Actual Output)
    e(t) = setpoint(t) - y_plant(t-1);  % Error changes based on dynamic setpoint
    
    % Apply IMC filter to the error signal
    e_filtered = filter([lambda], [1, lambda-1], e(1:t));
    
    % Use the inverse model to generate controller input from the filtered error
    u_control(t) = phControl(con2seq(e_filtered), xi_inv,ai_inv);
    
    % Convert control input to matrix form
    u_control_mat = cell2mat(u_control(t));
    
    % Apply control input to the plant (use the NARX model)
    [y_plant(t), xi_plant, ai_plant] = net(con2seq(u_control_mat), xi_plant, ai_plant);
    
    % Optional: Apply constraints (if necessary)
    % Example: if y_plant(t) > 8, y_plant(t) = 8; (for pH limits)
    %           if y_plant(t) < 6, y_plant(t) = 6; (for pH limits)
    
end

% =======================================
% Plot the results
figure;
plot(1:T, setpoint, 'g', 'LineWidth', 2); hold on;  % Desired Output (Dynamic Setpoint)
plot(1:T, y_plant, 'b--', 'LineWidth', 1.5);  % Actual pH (plant output)
plot(1:T, u_control, 'r--', 'LineWidth', 1.5);  % Control input to the plant
legend('Desired Output (Setpoint)', 'Actual Output (Plant)', 'Control Input');
title('IMC Closed-Loop Control of pH Plant with Dynamic Setpoint');
xlabel('Time Steps');
ylabel('pH Level / Control Input');
grid on;
