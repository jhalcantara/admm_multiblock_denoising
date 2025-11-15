n = 300;
sigma = 0.5;
rng(0);
phi = generate_block_signal(n);
y = phi + sigma * randn(size(phi));


%Multiblock decomposition
N = 2; 
block_size = n / N;
Ind = cell(1, N);  

for i = 1:N
    start_idx = (i - 1) * block_size + 1;
    end_idx = i * block_size;
    Ind{i} = start_idx:end_idx;
end

D = diff_operator(n);
D_blocks = cell(N,1);
    for i = 1:N
        D_blocks{i} = D(:, Ind{i});
    end

%Problem parameters and algorithm stepsize
x0 = [];
signal = y; 
alpha = ones(N,1);
omega = 4*N; %regularization parameter
lambda = 0
[ gamma, delta, tau] = get_stepsize_admm(D_blocks,alpha,omega,lambda)
% tau
max_iter = 2500;
tol = 1e-4; 
[x, ~, history_x] = new_admm(Ind, D, D_blocks, x0, signal, alpha, omega, tau, gamma, delta, max_iter, tol,phi);
MSE_new_admm = history_x.mae(end);
history_x.r_norm(end)


%Gauss seidel admm
[z,~,history_z] = gauss_seidel_admm(Ind, D, D_blocks, x0, signal, alpha, omega, tau, gamma, max_iter, tol,phi);
history_z.r_norm(end)
MSE = sum(abs(z-phi))/n
MSE_gs_admm = history_z.mae(end);

history_x.objval(end)
history_z.objval(end)
true_optimal =   0.5 * norm(y - phi)^2/N  + omega * sum(mcp_penalty(D*phi, tau))

n = length(phi);            % assume phi, x, z are all length n
t = 1:n;                    % x-axis from 1 to n

figure;
hold on;


% True signal
plot(t, phi, 'k-', 'LineWidth', 3);                          % black line


% Noisy signal in light gray (background)
plot(t, y, '.-', 'Color', [0.7 0.7 0.7], 'LineWidth', 0.5);   % light gray



% Estimate x
plot(t, x, 'b-*', 'LineWidth', 1.8, 'MarkerSize', 7, 'MarkerIndices', 1:round(n/20):n);


% Estimate z
plot(t, z, 'r',  'LineWidth', 1.5);
legend('True signal \(\phi\)', 'Noisy signal \(\hat{\phi}\)', sprintf('Algorithm 3 (MAE = %.4f)', MSE_new_admm), sprintf('GS-ADMM (MAE = %.4f)', MSE_gs_admm),'Interpreter', 'latex', 'Location', 'SouthEast');

xlim([1, n]);
grid on;
print(gcf, 'plot_denoised.png', '-dpng', '-r600');

