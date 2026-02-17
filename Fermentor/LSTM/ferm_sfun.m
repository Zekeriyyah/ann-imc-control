function ferm_sfun(block)
    
    setup(block);

end

function setup(block)

  % Register the number of ports.
  block.NumInputPorts  = 3;
  block.NumOutputPorts = 3;
  
  % Set up the port properties to be inherited or dynamic.
  block.SetPreCompInpPortInfoToDynamic;
  block.SetPreCompOutPortInfoToDynamic;

  % Override the input port properties.
  block.InputPort(1).DatatypeID  = 0;  % double
  block.InputPort(1).Complexity  = 'Real';
  block.InputPort(2).DatatypeID  = 0;  % double
  block.InputPort(2).Complexity  = 'Real';

  % Override the output port properties.
  block.OutputPort(1).DatatypeID  = 0; % double
  block.OutputPort(1).Complexity  = 'Real';
  block.OutputPort(2).DatatypeID  = 0; % double
  block.OutputPort(2).Complexity  = 'Real';


  % Register the parameters.
  block.NumDialogPrms     = 0;
  
  % Set up the continuous states.
  block.NumContStates = 3;

  % Register the sample times.
  block.SampleTimes = [-1 0];

  block.SetAccelRunOnTLC(false);
  block.OperatingPointCompliance = 'Default';
  

  % Register necessary methods

  block.RegBlockMethod('SetInputPortSamplingMode', @SetInpPortFrameData);
 
  block.RegBlockMethod('InitializeConditions', @InitializeConditions);
  block.RegBlockMethod('Outputs', @Outputs);

  block.RegBlockMethod('Derivatives', @Derivatives);
  

  block.RegBlockMethod('Terminate', @Terminate);
end


% define sampling mode
function SetInpPortFrameData(block, idx, fd)
  
  block.InputPort(idx).SamplingMode = fd;
  for i=1:block.NumOutputPorts
      block.OutputPort(i).SamplingMode  = fd;
  end
end

% initialize parameters
function InitializeConditions(block)
    X = 1; % g/l
    S = 1;  % g/l
    P = 1; % g/l
    block.ContStates.Data = [X; S; P];

end

% define the output ports data
function Outputs(block)  
  block.OutputPort(1).Data = block.ContStates.Data(1);
  block.OutputPort(2).Data = block.ContStates.Data(2);
  block.OutputPort(3).Data = block.ContStates.Data(3);
end

function Derivatives(block)
    X = block.ContStates.Data(1);
    S = block.ContStates.Data(2);
    P = block.ContStates.Data(3);

    miu_m = block.InputPort(1).Data;
    Y_x = block.InputPort(2).Data;
    D = block.InputPort(3).Data;

    % constant parameters   """ THE CONSTANTS COMMENTED ARE THE
    % INPUTS/OUTPUT SPECIFIED IN THE SIMULINK BLOCK, NOT NEEDED HERE

    %Y_x = 0.4;    % g/g
    alpha = 2.2;   % g/g
    beta = 0.2;  % 1/h
    %miu_m = 0.48;    % g/l
    Pm = 50;   % g/l
    Km = 1.2;    % g/l
    Ki = 22; % g/l
    Sf = 20;  % cal/mol
    %D = 0.202;  %1/h
    %X = 6.0; %g/l
    %S = 5.0; % g/l
    %P = 19.14;     % g/l
    
  % Check for valid indices
    if P >= Pm
        error('P must be less than Pm to compute valid indices.');
    end

    miu = (miu_m * (1 - (P / Pm)) * S) / (Km + S + (S^2 / Ki));
    dXdt = -D * X + (miu * X);
    dSdt = D * (Sf - S) - ((miu * X) / Y_x);
    dPdt = -D * P + (alpha * miu + beta) * X;

    block.Derivatives.Data = [dXdt; dSdt; dPdt];
end
function Terminate(block)
    disp(['Terminating the block with handle ' num2str(block.BlockHandle) '.']);
end
