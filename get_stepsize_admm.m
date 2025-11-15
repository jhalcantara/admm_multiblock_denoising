function [ gamma, delta, tau] = get_stepsize_admm(D_blocks,alpha,omega,lambda)
%Using theta = m-1; lambda is not the Lagrange multiplier

N = length(alpha);

%convexity parameters
sigma = zeros(N,1);
for i = 1:N
    Di = D_blocks{i};
    sigma(i) = alpha(i)/norm(Di)^2; 
end

alpha = min(sigma);
tau = 1.01*N*omega/alpha;
beta = -N*omega/tau;
total = alpha + beta;

if abs(lambda - 2) < 1e-8 
    gamma = -1.01*2*alpha*beta/total; 
    delta = gamma;
else
    d = 1.01; 
    gamma =(alpha-beta)/(d-1);
    delta = d*gamma;
end
end
