
clc
clear all
close all

% Training data
x = 0.1:1/22:1;

d = ((1 + 0.6*sin(2*pi*x/0.7)) ...
    + 0.3*sin(2*pi*x))/2;

plot(x,d,'m-x')
hold on

% Manually selected RBF parameters
c1 = 0.2;
r1 = 0.2;

c2 = 0.9;
r2 = 0.2;

% Output layer parameters
w1 = rand(1);
w2 = rand(1);
w0 = rand(1);

eta = 0.1;
epochs = 500;

% Training
for j = 1:epochs
    for i = 1:length(x)

        % Gaussian radial basis functions(activations of the two RBF
        % neurons)
        F1 = exp(-(x(i)-c1)^2/(2*r1^2));
        F2 = exp(-(x(i)-c2)^2/(2*r2^2));

        % Output layer
        y = w1*F1 + w2*F2 + w0;

        % Error
        e = d(i) - y;

        % Update the weights
        w1 = w1 + eta*e*F1;
        w2 = w2 + eta*e*F2;
        w0 = w0 + eta*e;

    end
end

% Testing
x_new = 0.1:1/50:1;
y_new = zeros(1,length(x_new));

for i = 1:length(x_new)

    F1 = exp(-(x_new(i)-c1)^2/(2*r1^2));
    F2 = exp(-(x_new(i)-c2)^2/(2*r2^2));

    y = w1*F1 + w2*F2 + w0;

    y_new(i) = y;
end

plot(x_new,y_new,'r')
legend('Desired function','RBF approximation')
hold off
