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
xo=[14;11.1;11.5;15]  ;
% xo=[0.1;0.1;0.1;0.1]*10  ;

str=[]  ;
ts=[0 0]  ;
    case 1
        h1=x(1) ;  h2=x(2);  h3=x(3);  h4=x(4)  ;
          v1=u(1) ;v2=u(2);  d=u(3)   ;

%values of parameters
%values of parameters
A1=35; A3=35; A2=39  ;A4=39  ;

a1 = 0.7620 ; a2 = 1.0795 ; a3 = 0.9525 ; a4 = 1.0795   ;g=981  ;

% alpha1=0.8035*1.05; alpha2=0.8987*0.85;  alpha3=0.5881*1.1;  alpha4=0.6443*0.91;
% alpha1 = 0.8035 ;  alpha2 = 0.8987 ;    alpha3 = 0.5881 ;    alpha4 = 0.6443 ;
alpha1 = 0.860520 ; alpha2 = 0.877710; alpha3 = 0.632711 ; alpha4 = 0.555375 ;

gamma1=0.15   ;
gamma2=0.29   ;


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