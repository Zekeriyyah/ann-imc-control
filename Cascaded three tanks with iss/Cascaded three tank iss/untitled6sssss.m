%% Mega Nobel-Worthy Process Control Analysis Script
% Author: [Your Name]
% Thesis: Postdoctoral Research in Process Systems Engineering
% Data: normalmodcont.mat

clear; close all; clc;

%% Load Data
load('normalmodcont.mat'); % Ensure file is in working directory

% Extract time and tank signals
time = out.Normalall.time(:, 1);

% Tank 1
sp1 = out.Normalall.signals(1).values(:, 1);
pv1 = out.Normalall.signals(1).values(:, 2);

% Tank 2
sp2 = out.Normalall.signals(3).values(:, 1);
pv2 = out.Normalall.signals(3).values(:, 2);

% Tank 3
sp3 = out.Normalall.signals(5).values(:, 1);
pv3 = out.Normalall.signals(5).values(:, 2);

tanks = {'Tank 1','Tank 2','Tank 3'};
setpoints = {sp1, sp2, sp3};
pvs = {pv1, pv2, pv3};

dt = mean(diff(time));

%% Initialize storage
Results = table('Size',[3 10], ...
    'VariableTypes',repmat("double",1,10), ...
    'VariableNames',{'IAE','ISE','ITAE','Overshoot_%','SettlingTime_s','Variance','Entropy','KLDiv','FractalDim','HinfNorm'}, ...
    'RowNames',tanks);

%% Compute Metrics per Tank
for k = 1:3
    sp = setpoints{k};
    pv = pvs{k};
    err = sp - pv;

    % Classical Integral Metrics
    IAE = trapz(time, abs(err));
    ISE = trapz(time, err.^2);
    ITAE = trapz(time, time .* abs(err));

    % Overshoot
    [peakVal, peakIdx] = max(pv);
    os = max(0, (peakVal - sp(peakIdx)) / max(sp) * 100);

    % Settling Time (2% band)
    band = 0.02*(max(sp)-min(sp));
    settleIdx = find(abs(err) < band, 1, 'first');
    if isempty(settleIdx), settleTime = time(end);
    else, settleTime = time(settleIdx); end

    % Variance of PV
    varPV = var(pv);

    % Shannon Entropy
    pHist = histcounts(pv, 50, 'Normalization','probability');
    pHist(pHist==0)=[]; % remove zeros
    entropyVal = -sum(pHist.*log2(pHist));

    % KL Divergence (PV vs SP distribution)
    qHist = histcounts(sp, 50, 'Normalization','probability');
    qHist(qHist==0)=eps;
    pHistFull = histcounts(pv, 50, 'Normalization','probability');
    pHistFull(pHistFull==0)=eps;
    KLdiv = sum(pHistFull .* log2(pHistFull ./ qHist));

    % Fractal Dimension (Higuchi's method approx)
    N = length(err);
    L = zeros(1,5);
    kmax = 5;
    for kk = 1:kmax
        Lk = 0;
        for m = 1:kk
            idx = m:kk:N;
            Lm = sum(abs(diff(err(idx))))*(N-1)/((floor((N-m)/kk)*kk));
            Lk = Lk + Lm;
        end
        L(kk) = Lk/kk;
    end
    FD = polyfit(log(1./(1:kmax)), log(L), 1);
    fractalDim = FD(1);

    % H∞ Norm (worst-case gain of error signal in frequency domain)
    E_fft = abs(fft(err));
    HinfNorm = max(E_fft);

    % Store results
    Results{k,:} = [IAE ISE ITAE os settleTime varPV entropyVal KLdiv fractalDim HinfNorm];
end

disp('==== Mega Analysis Results ====')
disp(Results)

%% Cross-Correlation Analysis Between Tanks
XcorrMat = zeros(3,3);
for i = 1:3
    for j = 1:3
        XcorrMat(i,j) = max(xcorr(pvs{i},pvs{j},'coeff'));
    end
end

%% Mega Figure with Nobel-Worthy Subplots
figure('Position',[100 100 1600 900]);
sgtitle('Nobel-Level Multi-Tank Control Performance Analysis','FontSize',16,'FontWeight','bold');

% Subplot 1: Closed-loop responses
subplot(2,3,1)
plot(time,sp1,'k--',time,pv1,'b',time,sp2,'k--',time,pv2,'r',time,sp3,'k--',time,pv3,'g','LineWidth',1.2)
title('Closed-Loop Tank Responses'); xlabel('Time'); ylabel('Height');
legend('SP1','PV1','SP2','PV2','SP3','PV3'); grid on;

% Subplot 2: Error Heatmap
subplot(2,3,2)
ErrMat = [setpoints{1}-pvs{1}, setpoints{2}-pvs{2}, setpoints{3}-pvs{3}];
imagesc(time,1:3,ErrMat'); colorbar; colormap jet;
yticks(1:3); yticklabels(tanks);
title('Error Heatmap'); xlabel('Time'); ylabel('Tank');

% Subplot 3: Error Distribution
subplot(2,3,3)
hold on;
for k=1:3
    histogram(setpoints{k}-pvs{k},50,'Normalization','pdf','DisplayName',tanks{k});
end
title('Error Distribution Histograms'); legend; grid on;

% Subplot 4: Phase Portrait (PV vs Error)
subplot(2,3,4)
hold on;
for k=1:3
    plot(pvs{k}, setpoints{k}-pvs{k}, 'DisplayName',tanks{k});
end
title('Phase-Space Portraits'); xlabel('PV'); ylabel('Error'); legend; grid on;

% Subplot 5: Cross-Correlation Heatmap
subplot(2,3,5)
imagesc(XcorrMat); colorbar; colormap hot;
xticks(1:3); yticks(1:3); xticklabels(tanks); yticklabels(tanks);
title('Tank Interaction (Cross-Correlation)');

% Subplot 6: Results Table Display
subplot(2,3,6)
axis off;
text(0,1,'Key Metrics (per Tank)','FontSize',12,'FontWeight','bold');
for k=1:3
    str = sprintf('%s | IAE=%.1f | ITAE=%.1e | OS=%.1f%% | Ent=%.2f | KL=%.2f | FD=%.2f',tanks{k}, Results.IAE(k), Results.ITAE(k), Results.Overshoot_text(0,1-k*0.2,str,'FontSize',10);
end
