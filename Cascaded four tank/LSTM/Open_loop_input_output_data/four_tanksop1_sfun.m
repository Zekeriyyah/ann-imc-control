function [sys,xo,str,ts]=four_tanksop1_sfun(t,x,u,flag) ;%xdot=dT/dt
switch flag
    case 0
        sizes = simsizes;

sizes.NumContStates  = 4;
sizes.NumDiscStates  = 0;
sizes.NumOutputs     = 4;
sizes.NumInputs      = 3;
sizes.DirFeedthrough = 0;
sizes.NumSampleTimes = 1;   % at least one sample time is needed

sys = simsizes(sizes);

%input the initial conditions
%xo=[10;10;5;18]  ;
xo=[3.4;3;22;15.5]  ;

str=[]  ;
ts=[0 0]  ;
    case 1
        h1=x(1) ;  h2=x(2);  h3=x(3);  h4=x(4)  ;
          v1=u(1) ;v2=u(2);  d=u(3)   ;

%values of parameters
A1=35; A3=35; A2=39  ;A4=39  ;

a1=0.97  ;a3=0.42;  a2=0.9620  ;a4=0.426   ;g=981  ;

% alpha1=0.8196*1.05; alpha2=0.8952*0.85;  alpha3=0.5570;  alpha4=0.7359*0.91;
alpha1=0.8196; alpha2=0.8952;  alpha3=0.5570;  alpha4=0.7359;

gamma1=0.23   ;
gamma2=0.19   ;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

dh1dt=-(a1*alpha1/A1)*(2*g*h1)^0.5+(a3*alpha3/A1)*(2*g*h3)^0.5+(gamma1/A1)*v1+d/A1  ;
dh2dt=-(a2*alpha2/A2)*(2*g*h2)^0.5+(a4*alpha4/A2)*(2*g*h4)^0.5+(gamma2/A2)*v2-d/A2   ;
dh3dt=-(a3*alpha3/A3)*(2*g*h3)^0.5+((1-gamma2)/A3)*v2   ;
dh4dt=-(a4*alpha4/A4)*(2*g*h4)^0.5+((1-gamma1)/A4)*v1   ;

sys=[dh1dt;dh2dt;dh3dt;dh4dt]  ;
    case 3
        sys=[x(1);x(2); x(3);x(4)]  ;
    case {2,4,9}
        sys=[]   ;
    otherwise
        errror(['unhandled flag=',num2str(flag)])
end