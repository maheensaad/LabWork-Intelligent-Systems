clc
clear all
close all

x= 0.1: 1/22: 1;

d = ((1+0.6*sin(2*pi*x/0.7)) + (0.3*sin(2*pi*x)))/2;
plot(x, d, 'm-x')
hold on

%hidden layer
w11_1 = rand(1);
w21_1 = rand(1);
w31_1 = rand(1);
w41_1 = rand(1);
w51_1 = rand(1);

b1_1 = rand(1);
b2_1 = rand(1);
b3_1 = rand(1);
b4_1 = rand(1);
b5_1 = rand(1);

%output layer
w11_2 = rand(1);
w12_2 = rand(1);
w13_2 = rand(1);
w14_2 = rand(1);
w15_2 = rand(1);

b1_2 = rand(1);

eta = 0.1;
epochs = 10000;

% training loop

for j = 1:epochs

    for i = 1:length(x)

        % forward propagation

        % weighted sum

        v1_1 = w11_1*x(i) + b1_1;
        v2_1 = w21_1*x(i) + b2_1;
        v3_1 = w31_1*x(i) + b3_1;
        v4_1 = w41_1*x(i) + b4_1;
        v5_1 = w51_1*x(i) + b5_1;

        % activation function of hidden layer

        y1_1 = tanh(v1_1);
        y2_1 = tanh(v2_1);
        y3_1 = tanh(v3_1);
        y4_1 = tanh(v4_1);
        y5_1 = tanh(v5_1);

        % output layer

        v1_2 = w11_2*y1_1 + w12_2*y2_1 + w13_2*y3_1 ...
            + w14_2*y4_1 + w15_2*y5_1 + b1_2;

        y1_2 = v1_2;

        % output

        y = y1_2;

        % error

        e = d(i) - y;

        %% Backpropagation

        %Error signal from the output neuron

        delta1_2 = e;

        delta1_1 = (1-y1_1^2)*delta1_2*w11_2;
        delta2_1 = (1-y2_1^2)*delta1_2*w12_2;
        delta3_1 = (1-y3_1^2)*delta1_2*w13_2;
        delta4_1 = (1-y4_1^2)*delta1_2*w14_2;
        delta5_1 = (1-y5_1^2)*delta1_2*w15_2;

        % update output layer weights

        w11_2 = w11_2 + eta*delta1_2*y1_1;
        w12_2 = w12_2 + eta*delta1_2*y2_1;
        w13_2 = w13_2 + eta*delta1_2*y3_1;
        w14_2 = w14_2 + eta*delta1_2*y4_1;
        w15_2 = w15_2 + eta*delta1_2*y5_1;

        b1_2 = b1_2 + eta*delta1_2;

        % update hidden layer weights

        w11_1 = w11_1 + eta*delta1_1*x(i);
        w21_1 = w21_1 + eta*delta2_1*x(i);
        w31_1 = w31_1 + eta*delta3_1*x(i);
        w41_1 = w41_1 + eta*delta4_1*x(i);
        w51_1 = w51_1 + eta*delta5_1*x(i);

        % update hidden layer biases

        b1_1 = b1_1 + eta*delta1_1;
        b2_1 = b2_1 + eta*delta2_1;
        b3_1 = b3_1 + eta*delta3_1;
        b4_1 = b4_1 + eta*delta4_1;
        b5_1 = b5_1 + eta*delta5_1;

    end
end


% testing

x_new = 0.1:1/50:1;
y_new = zeros(1,length(x_new));

for i = 1:length(x_new)

    % weighted sum
    v1_1 = w11_1*x_new(i) + b1_1;
    v2_1 = w21_1*x_new(i) + b2_1;
    v3_1 = w31_1*x_new(i) + b3_1;
    v4_1 = w41_1*x_new(i) + b4_1;
    v5_1 = w51_1*x_new(i) + b5_1;

    % activation function of hidden layer
    y1_1 = tanh(v1_1);
    y2_1 = tanh(v2_1);
    y3_1 = tanh(v3_1);
    y4_1 = tanh(v4_1);
    y5_1 = tanh(v5_1);

    % output layer
    v1_2 = w11_2*y1_1 + w12_2*y2_1 + w13_2*y3_1 ...
        + w14_2*y4_1 + w15_2*y5_1 + b1_2;

    y1_2 = v1_2;

    % output
    y_new(i) = y1_2;

end

plot(x_new,y_new,'r')
hold off