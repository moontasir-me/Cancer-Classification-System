clc;
clear all;
close all;

%% Load ECG Data
% ECG_traces: 15 ECG signals
% ECG_labels: 'N' for normal, 'A' for abnormal

load('ECG_traces.mat');

% Separate the indices of normal and abnormal ECGs
normal_indices = [];
abnormal_indices = [];
for k = 1:length(ECG_labels)
    if strcmp(ECG_labels{k}, 'N')
        normal_indices = [normal_indices, k];
    else
        abnormal_indices = [abnormal_indices, k];
    end
end

%% Q1: Plot Raw ECG Traces

% Plot 9 normal ECG signals in blue
figure;
for i = 1:9
    subplot(3,3,i);
    plot(ECG_traces(normal_indices(i), :), 'b');
    title(['Normal Trace ', num2str(normal_indices(i))]);
    xlabel('Samples'); ylabel('Voltage');
    grid on;
    xlim([-100, 7600]);    % x-axis range for clarity
    ylim([-800, 1800]);    % y-axis range to include peaks
end
sgtitle('Normal ECG Traces');

% Plot 6 abnormal ECG signals in red
figure;
for j = 1:6
    subplot(3,2,j);
    plot(ECG_traces(abnormal_indices(j), :), 'r');
    title(['Abnormal Trace ', num2str(abnormal_indices(j))]);
    xlabel('Samples'); ylabel('Voltage');
    grid on;
    xlim([-100, 7600]);
    ylim([-800, 1800]);
end
sgtitle('Abnormal ECG Traces');

%% Q2: Fourier Transform to Frequency Domain

Fs = 300;                         % Sampling frequency in Hz
N = size(ECG_traces, 2);         % Number of time samples per trace
f = (0:N-1)*(Fs/N);              % Frequency axis

% Plot FFT for normal ECGs
figure;
for i = 1:9
    Y = fft(ECG_traces(normal_indices(i), :));  % Compute FFT
    subplot(3,3,i);
    plot(f(1:floor(N/2)), abs(Y(1:floor(N/2))), 'b');  % One-sided magnitude
    title(['FFT Normal Trace ', num2str(normal_indices(i))]);
    xlabel('Frequency (Hz)'); ylabel('|Amplitude|');
    xlim([0, 50]); grid on;
end
sgtitle('FFT of Normal ECG Traces');

% Plot FFT for abnormal ECGs
figure;
for j = 1:6
    Y = fft(ECG_traces(abnormal_indices(j), :));
    subplot(3,2,j);
    plot(f(1:floor(N/2)), abs(Y(1:floor(N/2))), 'r');
    title(['FFT Abnormal Trace ', num2str(abnormal_indices(j))]);
    xlabel('Frequency (Hz)'); ylabel('|Amplitude|');
    xlim([0, 50]); grid on;
end
sgtitle('FFT of Abnormal ECG Traces');

%% Q3: PCA on Full FFT Data

half_N = floor(N/2);            % Using only the positive frequencies
fft_data = zeros(15, half_N);   % Matrix to store FFT magnitudes

% Fill the matrix with FFT data from all 15 ECG traces
for k = 1:15
    Y = fft(ECG_traces(k, :));
    fft_data(k, :) = abs(Y(1:half_N));  % Store magnitude
end

% Apply PCA to the FFT data
[coeff, score, latent, ~, explained] = pca(fft_data);

% Logical masks for plotting
is_normal = strcmp(ECG_labels, 'N');
is_abnormal = strcmp(ECG_labels, 'A');

% Plot 2D PCA (PC1 vs PC2)
figure;
hold on;
scatter(score(is_normal,1), score(is_normal,2), 100, 'b', 'filled');
scatter(score(is_abnormal,1), score(is_abnormal,2), 100, 'r', 'filled');
xlabel('PC1'); ylabel('PC2');
title('2D PCA of Full FFT Features');
legend('Normal', 'Abnormal');
grid on;
hold off;


% 3D PCA 
figure;
hold on;
scatter3(score(is_normal,1), score(is_normal,2), score(is_normal,3), 100, 'b', 'filled', 'DisplayName', 'Normal');
scatter3(score(is_abnormal,1), score(is_abnormal,2), score(is_abnormal,3), 100, 'r', 'filled', 'DisplayName', 'Abnormal');
xlabel('PC1'); ylabel('PC2'); zlabel('PC3');
title('3D PCA of Full FFT Features (Standardized)');
legend('Location', 'best');
view(-30, 15);
grid on;
hold off;

%% Q4: PCA on Selected Frequency Range (Optimized for 0–20 Hz)

% Focus on lower frequencies that are more relevant to ECG
freq_limit = 20;
f_axis = f(1:half_N);                          % Positive frequencies
freq_indices = f_axis <= freq_limit;          % Index range for 0–20 Hz
fft_data_opt = fft_data(:, freq_indices);     % Filtered FFT data

% Apply PCA to reduced frequency range
[coeff_opt, score_opt, ~, ~, explained_opt] = pca(fft_data_opt);

% Plot 2D PCA on optimized frequency range
figure;
hold on;
scatter(score_opt(is_normal,1), score_opt(is_normal,2), 100, 'b', 'filled');
scatter(score_opt(is_abnormal,1), score_opt(is_abnormal,2), 100, 'r', 'filled');
xlabel('PC1'); ylabel('PC2');
title('2D PCA (Optimized Frequency Range 0–20 Hz)');
legend('Normal', 'Abnormal');
grid on;
hold off;

% 3D PCA 
figure;
hold on;
scatter3(score_opt(is_normal,1), score_opt(is_normal,2), score_opt(is_normal,3), 100, 'b', 'filled', 'DisplayName', 'Normal');
scatter3(score_opt(is_abnormal,1), score_opt(is_abnormal,2), score_opt(is_abnormal,3), 100, 'r', 'filled', 'DisplayName', 'Abnormal');
xlabel('PC1'); ylabel('PC2'); zlabel('PC3');
title('3D PCA (0–20 Hz, Standardized)');
legend('Location', 'best');
view(-30, 15);
grid on;
hold off;

% Plot explained variance for optimized PCA
figure;
bar(explained_opt);
xlabel('Principal Component');
ylabel('Explained Variance (%)');
title('Variance Explained (Optimized Frequency Range)');
grid on;

%% Q5: K-Means Clustering Based on PCA Output

% Using first 2 PCA features for clustering
data_kmeans = score_opt(:, 1:2);

% Apply K-means clustering to divide into 2 groups
[idx, C] = kmeans(data_kmeans, 2);

% Plot the clustering result
figure;
gscatter(data_kmeans(:,1), data_kmeans(:,2), idx, 'rb', 'ox', 8);
hold on;
plot(C(:,1), C(:,2), 'k*', 'MarkerSize', 10, 'LineWidth', 2);  % Cluster centers
title('K-Means Clustering on PCA-Reduced Data');
xlabel('PC1'); ylabel('PC2');
legend('Cluster 1', 'Cluster 2', 'Centroids');
grid on;
hold off;

% Compare clustering results with original labels
disp('Clustering Results vs Ground Truth:');
disp(table((1:15)', ECG_labels', idx, 'VariableNames', {'TraceIndex', 'Label', 'Cluster'}));