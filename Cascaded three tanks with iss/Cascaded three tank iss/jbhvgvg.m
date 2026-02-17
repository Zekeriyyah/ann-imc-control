% Clear workspace
clear all
clc

% Load your data
load train_data
load test_data

% Data extraction
yy1 = train.training.signals(1).values;
yy2 = train.training.signals(3).values;
yy3 = train.training.signals(5).values;

uu1 = train.training.signals(2).values;
uu2 = train.training.signals(4).values;
uu3 = train.training.signals(6).values;

yy1test = test.testing.signals(1).values;
yy2test = test.testing.signals(3).values;
yy3test = test.testing.signals(5).values;

uu1test = test.testing.signals(2).values;
uu2test = test.testing.signals(4).values;
uu3test = test.testing.signals(6).values;

% Normalization function
normalize = @(x, low, high) low + (x - min(x))*(high - low)/(max(x) - min(x));

% Normalize data
low = -1; high = 1;
u1 = normalize(uu1, low, high);
u2 = normalize(uu2, low, high);
u3 = normalize(uu3, low, high);

y1 = normalize(yy1, low, high);
y2 = normalize(yy2, low, high);
y3 = normalize(yy3, low, high);

u1test = normalize(uu1test, low, high);
u2test = normalize(uu2test, low, high);
u3test = normalize(uu3test, low, high);

y1test = normalize(yy1test, low, high);
y2test = normalize(yy2test, low, high);
y3test = normalize(yy3test, low, high);

% Create state-action pairs
Ntrain = length(u1);
Ntest = length(u1test);

% Initialize state and action matrices with correct dimensions
state_size = 15; % Current + 2 steps history
states = zeros(Ntrain-2, state_size);
actions = zeros(Ntrain-2, 3);

% Create state vectors (corrected dimensions)
for k = 3:Ntrain
    states(k-2,:) = [y1(k); y2(k); y3(k); ...           % Current outputs
                    y1(k-1); y2(k-1); y3(k-1); ...      % Previous outputs
                    y1(k-2); y2(k-2); y3(k-2); ...      % Two steps back outputs
                    u1(k-1); u2(k-1); u3(k-1); ...      % Previous inputs
                    u1(k-2); u2(k-2); u3(k-2)]';        % Two steps back inputs
    actions(k-2,:) = [u1(k-1), u2(k-1), u3(k-1)];
end

% Create RL environment - fixed version
obsInfo = rlNumericSpec([state_size 1]);
actInfo = rlNumericSpec([3 1], 'LowerLimit', -1, 'UpperLimit', 1);

% Initialize persistent variables for the step function
currentIdx = 1;

% Define step function handle
stepHandle = @(action, ~) stepFcn(action, states, actions);

% Define reset function handle
resetHandle = @() resetFcn(states);

% Create environment with corrected function handles
env = rlFunctionEnv(obsInfo, actInfo, stepHandle, resetHandle);

% Create DDPG agent with simpler network for faster training
actorNetwork = [
    featureInputLayer(state_size)
    fullyConnectedLayer(64)
    reluLayer
    fullyConnectedLayer(64)
    reluLayer
    fullyConnectedLayer(3)
    tanhLayer
];

criticNetwork = [
    featureInputLayer(state_size)
    fullyConnectedLayer(64)
    reluLayer
    concatenationLayer(1,2,'Name','concat')
    fullyConnectedLayer(64)
    reluLayer
    fullyConnectedLayer(1)
];

actorOpts = rlOptimizerOptions('LearnRate',1e-4);
criticOpts = rlOptimizerOptions('LearnRate',1e-3);

agentOpts = rlDDPGAgentOptions(...
    'SampleTime',1,...
    'TargetSmoothFactor',1e-3,...
    'ExperienceBufferLength',1e6,...
    'MiniBatchSize',64);

agent = rlDDPGAgent(...
    rlContinuousDeterministicActor(actorNetwork,obsInfo,actInfo),...
    rlQValueFunction(criticNetwork,obsInfo,actInfo),...
    agentOpts);

% Training options optimized for quick results
trainOpts = rlTrainingOptions(...
    'MaxEpisodes',50,...  % Reduced for quick results
    'MaxStepsPerEpisode',Ntrain-2,...
    'ScoreAveragingWindowLength',5,...
    'StopTrainingCriteria','AverageReward',...
    'StopTrainingValue',-0.1,...
    'SaveAgentCriteria','EpisodeReward',...
    'SaveAgentValue',-0.1,...
    'Plots','training-progress',...
    'Verbose',false);

% Train the agent
trainingStats = train(agent, env, trainOpts);

% Prepare test data
testStates = zeros(Ntest-2, state_size);
testActions = zeros(Ntest-2, 3);

for k = 3:Ntest
    testStates(k-2,:) = [y1test(k); y2test(k); y3test(k); ...
                        y1test(k-1); y2test(k-1); y3test(k-1); ...
                        y1test(k-2); y2test(k-2); y3test(k-2); ...
                        u1test(k-1); u2test(k-1); u3test(k-1); ...
                        u1test(k-2); u2test(k-2); u3test(k-2)]';
    testActions(k-2,:) = [u1test(k-1), u2test(k-1), u3test(k-1)];
end

% Test the agent
predictedActions = zeros(size(testActions));
for i = 1:size(testStates,1)
    predictedActions(i,:) = getAction(agent, testStates(i,:)');
end

% Denormalize for plotting
denormalize = @(x, orig) min(orig) + (x - low)*(max(orig) - min(orig))/(high - low);

pred_u1 = denormalize(predictedActions(:,1), uu1test(2:end-1));
pred_u2 = denormalize(predictedActions(:,2), uu2test(2:end-1));
pred_u3 = denormalize(predictedActions(:,3), uu3test(2:end-1));

true_u1 = uu1test(2:end-1);
true_u2 = uu2test(2:end-1);
true_u3 = uu3test(2:end-1);

% Plot results
t = test.testing.time(2:end-1);

figure;
subplot(3,1,1)
plot(t, pred_u1, 'k-', t, true_u1, ':r', 'LineWidth', 1.5)
title('Control Action 1')
legend('Predicted', 'Actual')
ylabel('Value')

subplot(3,1,2)
plot(t, pred_u2, 'k-', t, true_u2, ':r', 'LineWidth', 1.5)
title('Control Action 2')
ylabel('Value')

subplot(3,1,3)
plot(t, pred_u3, 'k-', t, true_u3, ':r', 'LineWidth', 1.5)
title('Control Action 3')
ylabel('Value')
xlabel('Time')

% Save the agent
save('tank_net_IMC_RL.mat', 'agent');

% Fixed step function
function [nextObs, reward, isDone, loggedSignals] = stepFcn(action, states, actions)
    persistent currentIdx
    if isempty(currentIdx)
        currentIdx = 1;
    end
    
    % Calculate reward (negative MSE)
    target = actions(currentIdx,:)';
    reward = -mean((action - target).^2);
    
    % Update index
    currentIdx = currentIdx + 1;
    
    % Check if done
    if currentIdx > size(states,1)
        isDone = true;
        nextObs = states(1,:)';
    else
        isDone = false;
        nextObs = states(currentIdx,:)';
    end
    
    loggedSignals = [];
end

% Fixed reset function
function initialObs = resetFcn(states)
    persistent currentIdx
    currentIdx = 1;
    initialObs = states(1,:)';
end