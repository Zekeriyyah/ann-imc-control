%% ---------- Initialize FIT Matrix ----------
FIT_matrix = zeros(3,3);  % Rows=Controllers, Columns=Tanks

%% ---------- Small epsilon to prevent divide-by-zero ----------
epsilon = 1e-6;

%% ---------- 1. Normal LSTM ----------
load('normalmodcont.mat');
timenorm=out.Normalall.time(:,1);
setpoint1norm = out.Normalall.signals(1).values(:,1);
process_variable1norm = out.Normalall.signals(1).values(:,2);

setpoint2norm = out.Normalall.signals(3).values(:,1);
process_variable2norm = out.Normalall.signals(3).values(:,2);

setpoint3norm = out.Normalall.signals(5).values(:,1);
process_variablenorm = out.Normalall.signals(5).values(:,2);

FIT_matrix(1,1) = (1 - norm(setpoint1norm - process_variable1norm)/(norm(setpoint1norm) + epsilon)) * 100;
FIT_matrix(1,2) = (1 - norm(setpoint2norm - process_variable2norm)/(norm(setpoint2norm) + epsilon)) * 100;
FIT_matrix(1,3) = (1 - norm(setpoint3norm - process_variablenorm)/(norm(setpoint3norm) + epsilon)) * 100;

%% ---------- 2. ISS LSTM ----------
load('iiss.mat');

timeiss=out.iisslstm.time(:,1);
setpoint1iss=out.iisslstm.signals(1).values(:,1);
process_variable1iss =out.iisslstm.signals(1).values(:,2);

setpoint2iss = out.iisslstm.signals(3).values(:,1);
process_variable2iss = out.iisslstm.signals(3).values(:,2);

setpoint3iss = out.iisslstm.signals(5).values(:,1);
process_variable3iss = out.iisslstm.signals(5).values(:,2);

FIT_matrix(2,1) = (1 - norm(setpoint1iss - process_variable1iss)/(norm(setpoint1iss) + epsilon)) * 100;
FIT_matrix(2,2) = (1 - norm(setpoint2iss - process_variable2iss)/(norm(setpoint2iss) + epsilon)) * 100;
FIT_matrix(2,3) = (1 - norm(setpoint3iss - process_variable3iss)/(norm(setpoint3iss) + epsilon)) * 100;

%% ---------- 3. Improved ISS LSTM ----------
load('improved.mat');

timeimp=out.impiisslstm.time(:,1);
setpoint1iiss = out.impiisslstm.signals(1).values(:,1);
process_variable1iiss = out.impiisslstm.signals(1).values(:,2);

setpoint2iiss = out.impiisslstm.signals(3).values(:,1);
process_variable2iiss = out.impiisslstm.signals(3).values(:,2);

setpoint3iiss = out.impiisslstm.signals(5).values(:,1);
process_variable3iiss = out.impiisslstm.signals(5).values(:,2);

FIT_matrix(3,1) = (1 - norm(setpoint1iiss - process_variable1iiss)/(norm(setpoint1iiss) + epsilon)) * 100;
FIT_matrix(3,2) = (1 - norm(setpoint2iiss - process_variable2iiss)/(norm(setpoint2iiss) + epsilon)) * 100;
FIT_matrix(3,3) = (1 - norm(setpoint3iiss - process_variable3iiss)/(norm(setpoint3iiss) + epsilon)) * 100;

%% ---------- Display FIT Table ----------
Controllers = {'Normal LSTM','ISS LSTM','Improved ISS LSTM'};
Tanks = {'Tank 1','Tank 2','Tank 3'};
FIT_table = array2table(FIT_matrix,'RowNames',Controllers,'VariableNames',Tanks);

disp('FIT (%) Comparison Across Controllers and Tanks:')
disp(FIT_table)

%% ---------- Optional: Bar Plot ----------
figure;
bar(FIT_matrix')
xlabel('Tanks')
ylabel('FIT (%)')
xticklabels(Tanks)
legend(Controllers,'Location','best')
title('FIT Comparison Across Controllers for All Tanks')
grid on;
