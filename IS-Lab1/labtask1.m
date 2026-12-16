
% Classification using perceptron

%% Reading apple images

A1 = imread('apple_04.jpg');
A2 = imread('apple_05.jpg');
A3 = imread('apple_06.jpg');
A4 = imread('apple_07.jpg');
A5 = imread('apple_11.jpg');
A6 = imread('apple_12.jpg');
A7 = imread('apple_13.jpg');
A8 = imread('apple_17.jpg');
A9 = imread('apple_19.jpg');

%% Reading pear images

P1 = imread('pear_01.jpg');
P2 = imread('pear_02.jpg');
P3 = imread('pear_03.jpg');
P4 = imread('pear_09.jpg');

%% Calculate colour and roundness for each image

% For Apples

hsv_value_A1 = spalva_color(A1);
metric_A1 = apvalumas_roundness(A1);

hsv_value_A2 = spalva_color(A2);
metric_A2 = apvalumas_roundness(A2);

hsv_value_A3 = spalva_color(A3);
metric_A3 = apvalumas_roundness(A3);

hsv_value_A4 = spalva_color(A4);
metric_A4 = apvalumas_roundness(A4);

hsv_value_A5 = spalva_color(A5);
metric_A5 = apvalumas_roundness(A5);

hsv_value_A6 = spalva_color(A6);
metric_A6 = apvalumas_roundness(A6);

hsv_value_A7 = spalva_color(A7);
metric_A7 = apvalumas_roundness(A7);

hsv_value_A8 = spalva_color(A8);
metric_A8 = apvalumas_roundness(A8);

hsv_value_A9 = spalva_color(A9);
metric_A9 = apvalumas_roundness(A9);

% For Pears

hsv_value_P1 = spalva_color(P1);
metric_P1 = apvalumas_roundness(P1);

hsv_value_P2 = spalva_color(P2);
metric_P2 = apvalumas_roundness(P2);

hsv_value_P3 = spalva_color(P3);
metric_P3 = apvalumas_roundness(P3);

hsv_value_P4 = spalva_color(P4);
metric_P4 = apvalumas_roundness(P4);

%% Selecting training features
% Training examples: A1, A2, A3, P1, P2

x1 = [hsv_value_A1 hsv_value_A2 hsv_value_A3 ...
      hsv_value_P1 hsv_value_P2];

x2 = [metric_A1 metric_A2 metric_A3 ...
      metric_P1 metric_P2];

% Feature matrix (2 features x 5 examples)
P = [x1; x2];

%% Desired output vector

% Apple = 1, Pear = -1
T = [1; 1; 1; -1; -1];

%% Train single perceptron with two inputs and one output

% Learning rate
eta = 0.1;

% Maximum number of training iterations
max_epochs = 1000;

% Generate random initial values of w1, w2 and b
w1 = randn(1);
w2 = randn(1);
b = randn(1);

% Initial errors
e = ones(5,1);

% Training iteration counter
epoch = 0;

%% Perceptron training algorithm

while any(e ~= 0) && epoch < max_epochs

    epoch = epoch + 1;

    % Process each of the five training examples
    for i = 1:5

        % Calculate weighted sum
        v = w1 * P(1,i) + w2 * P(2,i) + b;

        % Calculate current perceptron output
        if v > 0
            y = 1;
        else
            y = -1;
        end

        % Calculate error
        e_current = T(i) - y;

        % Update weights and bias
        w1 = w1 + eta * e_current * P(1,i);
        w2 = w2 + eta * e_current * P(2,i);
        b = b + eta * e_current;

    end

    %% Test updated parameters on all five examples

    for i = 1:5

        % Calculate weighted sum
        v = w1 * P(1,i) + w2 * P(2,i) + b;

        % Calculate output
        if v > 0
            y = 1;
        else
            y = -1;
        end

        % Calculate error
        e(i) = T(i) - y;

    end

    % Calculate total error
    total_error = sum(abs(e));

end

%% Display training results

fprintf('\nPerceptron training results\n');
fprintf('Number of epochs: %d\n', epoch);
fprintf('Weight w1: %.6f\n', w1);
fprintf('Weight w2: %.6f\n', w2);
fprintf('Bias b: %.6f\n', b);
fprintf('Total error: %.6f\n', sum(abs(e)));

if all(e == 0)
    fprintf('All training examples classified correctly.\n');
else
    fprintf('Maximum epochs reached. Some examples are misclassified.\n');
end

%% Display training classification results

fprintf('\nTraining classification results:\n');

for i = 1:5

    v = w1 * P(1,i) + w2 * P(2,i) + b;

    if v > 0
        y = 1;
        class_name = 'Apple';
    else
        y = -1;
        class_name = 'Pear';
    end

    fprintf('Example %d: Expected = %d, Predicted = %s\n', ...
        i, T(i), class_name);

end

%% Test trained perceptron on remaining eight images

% Select features of images not used during training
P_test = [hsv_value_A4 hsv_value_A5 hsv_value_A6 ...
          hsv_value_A7 hsv_value_A8 hsv_value_A9 ...
          hsv_value_P3 hsv_value_P4;

          metric_A4 metric_A5 metric_A6 ...
          metric_A7 metric_A8 metric_A9 ...
          metric_P3 metric_P4];

% Expected outputs
T_test = [1; 1; 1; 1; 1; 1; -1; -1];

% Names of test images
test_names = {'apple_07.jpg', 'apple_11.jpg', ...
              'apple_12.jpg', 'apple_13.jpg', ...
              'apple_17.jpg', 'apple_19.jpg', ...
              'pear_03.jpg', 'pear_09.jpg'};

% Classify the test images
fprintf('\nTesting results for remaining images:\n');

correct_predictions = 0;

for i = 1:8

    % Calculate weighted sum using trained weights
    v = w1 * P_test(1,i) + w2 * P_test(2,i) + b;

    % Predict class
    if v > 0
        y = 1;
        class_name = 'Apple';
    else
        y = -1;
        class_name = 'Pear';
    end

    % Check whether prediction is correct
    if y == T_test(i)
        correct_predictions = correct_predictions + 1;
        result = 'Correct';
    else
        result = 'Incorrect';
    end

    % Display classification result
    fprintf('%s: Expected = %d, Predicted = %s (%s)\n', ...
        test_names{i}, T_test(i), class_name, result);

end

% Calculate testing accuracy
testing_accuracy = (correct_predictions / 8) * 100;

fprintf('\nCorrect predictions: %d out of 8\n', correct_predictions);
fprintf('Testing accuracy: %.2f%%\n', testing_accuracy);
