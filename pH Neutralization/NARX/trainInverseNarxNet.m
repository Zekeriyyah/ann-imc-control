% Training Inverse Neural Nonlinear AutoRegressive eXogenous Model

clear; clc;

% ==============================================

load("training_data_simple.mat")
load('trained_narx_ph.mat', 'net')
 

[~, q3_init_ss] = get_init_op();

u_train_un = train_dataset.u.signals(1).values(:,1);
y_train_un = train_dataset.x.signals(3).values(:,1);

xmin=min(u_train_un)  ; xmax=max(u_train_un)  ; 
ymin=min(y_train_un)  ; ymax=max(y_train_un)  ; 

uo = scale_input(q3_init_ss,xmin,xmax,0,1);
u = scale_input(u_train_un,xmin,xmax,0,1);
y = scale_input(y_train_un,ymin,ymax,0,1);

data_size = numel(u);
Ndata = data_size;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
u_2=[uo , uo,u(1:Ndata-2)'];  
u_1=[uo, u(1:Ndata-1)'];


% REGRESSED INPUTS AND OUTPUTS FOR 3
X = [u_1 ;  u_2 ];
T = y(1:Ndata)';

% Convert to cell array
X = con2seq(X);  
T = con2seq(T);  

% Prepare the Data for Training
[x,xi,ai,t] = preparets(net,X,{},T);
y_model = net(x,xi,ai);  % Get NARX output (system response)

% Now, swap the inputs and outputs to train the inverse model
inverseInputs = y_model; % The NARX output becomes input to inverse model
inverseTargets = X;      % The original input becomes the target

% Trim the input and outputs 
minLength = min(length(inverseInputs), length(inverseTargets));

inverseInputs = inverseInputs(1:minLength);
inverseTargets = inverseTargets(1:minLength);

% Prepare data for training the inverse model
[x_inv,xi_inv,ai_inv,t_inv] = preparets(net,inverseInputs,{},inverseTargets);
disp(x_inv)
%% TRAINING THE INVERSE MODEL       <comment out inverseNet at line 64 and 67 if need to train afresh>

% Define a new NARX network for the inverse model
inputDelays = 1:4;
feedbackDelays = 1:4;
hiddenLayerSize = 10;
trainFcn = 'trainbr';  % Bayesian Regularization for better generalization

% Create the inverse NARX network
% inverseNet = narxnet(inputDelays, feedbackDelays, hiddenLayerSize, 'open', trainFcn);

% Train the inverse model
% [inverseNet, tr] = train(inverseNet, x_inv, t_inv, xi_inv, ai_inv);

% Save the trained inverse model
load('inverseNARX.mat',"inverseNet","x_inv")
% % save('inverseNARX.mat', "inverseNet", "y_model", "inverseInputs", "inverseTargets","x_inv", "xi_inv", "ai_inv", "T");

% Validate the inverse model by checking if it recovers the original input
y_inverse = inverseNet(x_inv,xi_inv,ai_inv); % Inverse Model Prediction

% % Plot the results
% figure;
% plot(cell2mat(inverseTargets), 'b'); hold on;
% plot(cell2mat(y_inverse), 'r--');
% legend('Original Input', 'Recovered Input from Inverse NARX');
% title('Validation of Inverse NARX Model');
% xlabel('Time Steps'); ylabel('Input Value');
% grid on;

%% GENERATE FUNCTION, SIMULINK FOR THE INVERSE NARX MODEL

% Deployment
% Change the (false) values to (true) to enable the following code blocks.
% See the help for each generation function for more information.
if (false)
    % Generate MATLAB function for neural network for application
    % deployment in MATLAB scripts or with MATLAB Compiler and Builder
    % tools, or simply to examine the calculations your trained neural
    % network performs.
    genFunction(inverseNet,'InvNarx_pH_net');
    y_inverse = inverseNet(x_inv,xi_inv,ai_inv); % Inverse Model Prediction

end
if (false)
    % Generate a matrix-only MATLAB function for neural network code
    % generation with MATLAB Coder tools.
    genFunction(inverseNet,'InvNarx_pH_net','MatrixOnly','yes');
    x1 = cell2mat(x(1,:));
    x2 = cell2mat(x(2,:));
    xi1 = cell2mat(xi(1,:));
    xi2 = cell2mat(xi(2,:));
    y_inverse = inverseNet(x_inv,xi_inv,ai_inv); % Inverse Model Prediction

end
if (false)
    % Generate a Simulink diagram for simulation or deployment with.
    % Simulink Coder tools.
    gensim(inverseNet);
end

