clc;
clear;

%% Load and Prepare the Dataset
data = readtable('BreastCancerFNA.csv');

% Remove the ID column (not useful for classification)
data.id = [];

% Convert 'diagnosis' column to binary: 'M' (malignant) = 1, 'B' (benign) = 0
data.diagnosis = strcmp(data.diagnosis, 'M');

% Extract features and labels
X = table2array(data(:, 2:end));   % All 30 numerical features
Y = data.diagnosis;                % Labels (0 or 1)

%% Feature Visualization (radius_mean vs texture_mean)
% These features will be used only for 2D plotting (not for full model training)
feature1 = find(strcmp(data.Properties.VariableNames, 'radius_mean'));
feature2 = find(strcmp(data.Properties.VariableNames, 'texture_mean'));

% Scatter plot of selected features
figure;
gscatter(X(:,feature1), X(:,feature2), Y, 'rb', 'ox');
xlabel('Radius Mean');
ylabel('Texture Mean');
title('Tumor Diagnosis: Radius vs Texture');
legend('Benign', 'Malignant');
grid on;

%% Split Data: 70% Training, 30% Testing
cv = cvpartition(Y, 'HoldOut', 0.3);
idxTrain = training(cv);
idxTest = test(cv);

% Prepare training and testing sets
XTrain = X(idxTrain, :);
YTrain = Y(idxTrain);
XTest = X(idxTest, :);
YTest = Y(idxTest);

%% Train SVM Classifier with RBF Kernel (All 30 Features)
SVMModel = fitcsvm(XTrain, YTrain, ...
    'KernelFunction', 'rbf', ...
    'Standardize', true, ...
    'ClassNames', [0 1]);

% Predict using the trained model
[YPred, scores] = predict(SVMModel, XTest);  % Get both predictions and decision scores

%% Evaluate Model Performance
% Confusion Matrix
confMat = confusionmat(double(YTest), double(YPred));

figure;
confusionchart(confMat, {'Benign', 'Malignant'});
title('Confusion Matrix (Test Set)');

% Accuracy Calculation
accuracy = sum(YPred == YTest) / length(YTest);
fprintf('Test Accuracy: %.2f%%\n', accuracy * 100);

%% ROC Curve
% The 'scores' variable contains decision values. We use scores(:,2) for the positive class
[Xroc, Yroc, ~, AUC] = perfcurve(YTest, scores(:,2), 1);


% Plot ROC curve
figure;
plot(Xroc, Yroc, '-b', 'LineWidth', 2);
xlabel('False Positive Rate');
ylabel('True Positive Rate');
title(sprintf('ROC Curve (AUC = %.2f)', AUC));
grid on;

%% Visualize the SVM Decision Boundary (Only 2 Features)
% This part trains a new model using only 2 features for plotting

SVMModel2D = fitcsvm(XTrain(:, [feature1, feature2]), YTrain, ...
    'KernelFunction', 'rbf', ...
    'Standardize', true);

% Create a mesh grid for plotting decision regions
x1range = linspace(min(X(:,feature1)), max(X(:,feature1)), 100);
x2range = linspace(min(X(:,feature2)), max(X(:,feature2)), 100);
[x1Grid, x2Grid] = meshgrid(x1range, x2range);
xGrid = [x1Grid(:), x2Grid(:)];

% Predict decision values for grid
[~, scores] = predict(SVMModel2D, xGrid);

% Plot training data and decision boundary
figure;
gscatter(XTrain(:,feature1), XTrain(:,feature2), YTrain, 'rb', 'ox');
hold on;
contour(x1Grid, x2Grid, reshape(scores(:,2), size(x1Grid)), [0 0], 'k', 'LineWidth', 1.5);
xlabel('Radius Mean');
ylabel('Texture Mean');
title('SVM Decision Boundary (Using radius\_mean & texture\_mean)');
legend('Benign', 'Malignant', 'Decision Boundary');
grid on;

%% Bar Chart for Classification Metrics (Precision, Recall, F1-Score)
% Calculate precision, recall, and F1-score for each class (Benign, Malignant)
TP = confMat(2, 2); % True positives
TN = confMat(1, 1); % True negatives
FP = confMat(1, 2); % False positives
FN = confMat(2, 1); % False negatives

% Precision, Recall, and F1-Score for Malignant (1) and Benign (0)
precision_malignant = TP / (TP + FP);
recall_malignant = TP / (TP + FN);
f1_malignant = 2 * (precision_malignant * recall_malignant) / (precision_malignant + recall_malignant);

precision_benign = TN / (TN + FN);
recall_benign = TN / (TN + FP);
f1_benign = 2 * (precision_benign * recall_benign) / (precision_benign + recall_benign);

% Create bar chart for classification metrics
metrics = [precision_benign, recall_benign, f1_benign; precision_malignant, recall_malignant, f1_malignant];
figure;
bar(metrics);
set(gca, 'XTickLabel', {'Benign', 'Malignant'});
legend({'Precision', 'Recall', 'F1-Score'}, 'Location', 'Best');
xlabel('Class');
ylabel('Score');
title('Classification Metrics for Benign and Malignant');
grid on;