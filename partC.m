clc;
clear;

%% Loading the Dataset
data = readtable('BreastCancerFNA.csv');

% Removing the ID column as it is not useful for prediction
data.id = [];

% Convert the diagnosis column to binary values where 'M' (malignant) becomes 1, and 'B' (benign) becomes 0
data.diagnosis = strcmp(data.diagnosis, 'M');

% Separate the feature matrix (X) and labels (Y)
X = table2array(data(:, 2:end));   
Y = data.diagnosis;               

%% Visualize Selected Features (radius_mean, texture_mean)

% Finding the feature column indices by name
feature1 = find(strcmp(data.Properties.VariableNames, 'radius_mean'));
feature2 = find(strcmp(data.Properties.VariableNames, 'texture_mean'));

% Plot using gscatter for class distinction
figure;
gscatter(X(:,feature1), X(:,feature2), Y, 'rb', 'ox');
xlabel('Radius Mean');
ylabel('Texture Mean');
title('Tumor Diagnosis: Radius vs Texture');
legend('Benign', 'Malignant');
grid on;

%% Spliting Data into Training and Testing Sets
% Keeping 70% of the data for training, and 30% for testing
cv = cvpartition(Y, 'HoldOut', 0.3);
idxTrain = training(cv);   
idxTest = test(cv);       

% Separate training and test data
XTrain = X(idxTrain, :);
YTrain = Y(idxTrain);
XTest = X(idxTest, :);
YTest = Y(idxTest);

%% Train the SVM Classifier
% Using a radial basis function (RBF) kernel, which handles non-linear separation
SVMModel = fitcsvm(XTrain, YTrain, 'KernelFunction', 'rbf', 'Standardize', true,'ClassNames', [0 1]);

% Predict test labels using the trained model
YPred = predict(SVMModel, XTest);

%% Evaluate the Classifier Performance

% Creating a confusion matrix to visualize prediction performance
confMat = confusionmat(double(YTest), double(YPred)); % Ensure data types match

figure;
confusionchart(confMat, {'Benign', 'Malignant'});
title('Confusion Matrix (Test Set)');

% Calculate and print test accuracy
accuracy = sum(YPred == YTest) / length(YTest);
fprintf('Test Accuracy: %.2f%%\n', accuracy * 100);

%% Visualize the SVM Decision Boundary

% Training a new SVM model using the two selected features
SVMModel2 = fitcsvm(XTrain(:, [feature1, feature2]), YTrain, 'KernelFunction', 'rbf','Standardize', true);

% Creating a grid of points spanning the feature space
x1range = linspace(min(X(:,feature1)), max(X(:,feature1)), 100);
x2range = linspace(min(X(:,feature2)), max(X(:,feature2)), 100);
[x1Grid, x2Grid] = meshgrid(x1range, x2range);
xGrid = [x1Grid(:), x2Grid(:)];

% Predicting the score (distance from decision boundary) for the grid
[~, scores] = predict(SVMModel2, xGrid);

% Plotting training data and overlay the decision boundary
figure;
gscatter(XTrain(:,feature1), XTrain(:,feature2), YTrain, 'rb', 'ox');
hold on;
contour(x1Grid, x2Grid, reshape(scores(:,2), size(x1Grid)), [0 0], 'k', 'LineWidth', 1.5);
xlabel('Radius Mean');
ylabel('Texture Mean');
title('SVM Decision Boundary (Using features: Radius Mean, Texture Mean)');
legend('Benign', 'Malignant', 'Decision Boundary');
grid on;

%% ROC
% Getting decision scores from the original model on the test set
[~, scoresTest] = predict(SVMModel, XTest);
[Xroc, Yroc, ~, AUC] = perfcurve(YTest, scoresTest(:,2), 1);

% Plotting ROC curve
figure;
plot(Xroc, Yroc, '-b', 'LineWidth', 2);
xlabel('False Positive Rate');
ylabel('True Positive Rate');
title(sprintf('ROC Curve (AUC = %.2f)', AUC));
grid on;