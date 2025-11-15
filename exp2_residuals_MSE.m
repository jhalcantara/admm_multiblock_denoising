num_runs = 10;
max_iter = 2000;

res_x_all = nan(num_runs, max_iter);
res_z_all = nan(num_runs, max_iter);
mse_x_all = nan(num_runs, max_iter);
mse_z_all = nan(num_runs, max_iter);

% Data parameters
n = 3000;
sigma = 0.5;

N = 2; 
block_size = n / N;
Ind = cell(1, N);  
for i = 1:N
    start_idx = (i - 1) * block_size + 1;
    end_idx = i * block_size;
    Ind{i} = start_idx:end_idx;
end

x0 = [];
alpha = ones(N,1);
omega = 4* N; 
lambda = 0;
tol = -1e-4; %Run up to max_iter = 2000 iterations

D = diff_operator(n);
D_blocks = cell(N,1);
for i = 1:N
    D_blocks{i} = D(:, Ind{i});
end
rng(0);
for k = 1:num_runs

    phi = generate_block_signal(n);
    y = phi + sigma * randn(size(phi));
    signal = y;

    [gamma, delta, tau] = get_stepsize_admm(D_blocks, alpha, omega, lambda);

    % Run new_admm
    [x, ~, history_x] = new_admm(Ind, D, D_blocks, x0, signal, alpha, omega, tau, gamma, delta, max_iter, tol,phi);
    len_x = length(history_x.r_norm);
    res_x_all(k, 1:len_x) = history_x.r_norm;
    mse_x_all(k, 1:len_x) = history_x.mae;

    % Run gauss_seidel_admm
    [z, ~, history_z] = gauss_seidel_admm(Ind, D, D_blocks, x0, signal, alpha, omega, tau, gamma/N, max_iter, tol,phi);
    len_z = length(history_z.r_norm);
    res_z_all(k, 1:len_z) = history_z.r_norm;
    mse_z_all(k, 1:len_z) = history_z.mae;
end


% =======================
% Plot 1: Residual vs Iteration (log scale)
% =======================
iterations = 1:max_iter;

% Compute mean and std (across runs, per iteration)
mean_res_x = mean(res_x_all, 1, 'omitnan');
std_res_x  = std(res_x_all, 0, 1, 'omitnan');
std_res_x(isnan(std_res_x)) = 0;

mean_res_z = mean(res_z_all, 1, 'omitnan');
std_res_z  = std(res_z_all, 0, 1, 'omitnan');
std_res_z(isnan(std_res_z)) = 0;

% === Compute safe ±1 std fill regions with clipping ===
clip_ratio = 5;

lower_rx = max(max(mean_res_x - std_res_x, mean_res_x / clip_ratio), 1e-12);
upper_rx = max(min(mean_res_x + std_res_x, mean_res_x * clip_ratio), 1e-12);

lower_rz = max(max(mean_res_z - std_res_z, mean_res_z / clip_ratio), 1e-12);
upper_rz = max(min(mean_res_z + std_res_z, mean_res_z * clip_ratio), 1e-12);

% === Plot ===
figure; hold on;

% GS-ADMM shaded region (light red fill)
fill([iterations, fliplr(iterations)], ...
     [lower_rz, fliplr(upper_rz)], ...
     [1 0.6 0.6], 'EdgeColor', 'none', 'FaceAlpha', 0.4);  % light red
h1 = plot(iterations, mean_res_z, 'Color', [0.85 0 0], 'LineWidth', 1.5);  % rich red


% Proposed ADMM shaded region
fill([iterations, fliplr(iterations)], ...
     [lower_rx, fliplr(upper_rx)], ...
     [0.6 0.75 1], 'EdgeColor', 'none', 'FaceAlpha', 0.4);
h2 = plot(iterations, mean_res_x, 'b-', 'LineWidth', 1.5);

% === Axes & Labels ===
set(gca, 'YScale', 'log');
% set(gca, 'Color', 'w');         % White axes background
% set(gcf, 'Color', 'w');         % White figure window background

ylim([1e-4, 10]);

% Get final (last non-NaN) MSE value from each run
final_mse_x = arrayfun(@(k) mse_x_all(k, find(~isnan(mse_x_all(k,:)), 1, 'last')), 1:num_runs);
final_mse_z = arrayfun(@(k) mse_z_all(k, find(~isnan(mse_z_all(k,:)), 1, 'last')), 1:num_runs);

% Then compute statistics
final_mse_x_mean = mean(final_mse_x);
final_mse_x_std  = std(final_mse_x);

final_mse_z_mean = mean(final_mse_z);
final_mse_z_std  = std(final_mse_z);

legend([h2 h1], ...
    sprintf('Algorithm 3'), ...
    sprintf('GS-ADMM'), ...
    'Interpreter', 'latex', ...
    'Location', 'northeast', ...
    'FontSize', 14);  

xlabel('Iteration', 'FontSize', 16, 'FontWeight', 'bold');
ylabel('Residual norm', 'FontSize', 16, 'FontWeight', 'bold');
title('Residual vs Iterations over 10 runs', 'FontSize', 18, 'FontWeight', 'bold');

% Adjust tick labels
set(gca, 'FontSize', 14);  



print(gcf, 'plot_residual_new.png', '-dpng', '-r600');



% =======================
% Plot 2: MAE vs Iteration (log scale)
% =======================

iterations = 1:max_iter;

% Compute mean and std (across runs, per iteration)
mean_mse_x = mean(mse_x_all, 1, 'omitnan');
std_mse_x  = std(mse_x_all, 0, 1, 'omitnan');
std_mse_x(isnan(std_mse_x)) = 0;

mean_mse_z = mean(mse_z_all, 1, 'omitnan');
std_mse_z  = std(mse_z_all, 0, 1, 'omitnan');
std_mse_z(isnan(std_mse_z)) = 0;

% === Compute safe ±1 std fill regions with clipping ===
clip_ratio = 5;

lower_rx = max(max(mean_mse_x - std_mse_x, mean_mse_x / clip_ratio), 1e-12);
upper_rx = max(min(mean_mse_x + std_mse_x, mean_mse_x * clip_ratio), 1e-12);

lower_rz = max(max(mean_mse_z - std_mse_z, mean_mse_z / clip_ratio), 1e-12);
upper_rz = max(min(mean_mse_z + std_mse_z, mean_mse_z * clip_ratio), 1e-12);

% === Plot ===
figure; hold on;

% GS-ADMM shaded region (light red fill)
fill([iterations, fliplr(iterations)], ...
     [lower_rz, fliplr(upper_rz)], ...
     [1 0.6 0.6], 'EdgeColor', 'none', 'FaceAlpha', 0.4);  % light red
h1 = plot(iterations, mean_mse_z, 'Color', [0.85 0 0], 'LineWidth', 1.5);  % rich red


% Proposed ADMM shaded region
fill([iterations, fliplr(iterations)], ...
     [lower_rx, fliplr(upper_rx)], ...
     [0.6 0.75 1], 'EdgeColor', 'none', 'FaceAlpha', 0.4);
h2 = plot(iterations, mean_mse_x, 'b-', 'LineWidth', 1.5);

% === Axes & Labels ===
set(gca, 'YScale', 'log');
% set(gca, 'Color', 'w');         % White axes background
% set(gcf, 'Color', 'w');         % White figure window background

y_upper = max(max(mean_mse_z,mean_mse_x));
y_lower = min(min(mean_mse_z,mean_mse_x)); 
% % ylim([10^y_lower, 1]);
ylim([y_lower, y_upper])

% Get final (last non-NaN) MSE value from each run
final_mse_x = arrayfun(@(k) mse_x_all(k, find(~isnan(mse_x_all(k,:)), 1, 'last')), 1:num_runs);
final_mse_z = arrayfun(@(k) mse_z_all(k, find(~isnan(mse_z_all(k,:)), 1, 'last')), 1:num_runs);

% Then compute statistics
final_mse_x_mean = mean(final_mse_x);
final_mse_x_std  = std(final_mse_x);

final_mse_z_mean = mean(final_mse_z);
final_mse_z_std  = std(final_mse_z);


legend([h2 h1], ...
    sprintf('Algorithm 3'), ...
    sprintf('GS-ADMM'), ...
    'Interpreter', 'latex', ...
    'Location', 'northeast', ...
    'FontSize', 14);  

xlabel('Iteration', 'FontSize', 16, 'FontWeight', 'bold');
ylabel('Mean Absolute Error', 'FontSize', 16, 'FontWeight', 'bold');
title('Mean Absolute Error vs Iterations over 10 runs', 'FontSize', 18, 'FontWeight', 'bold');

% Adjust tick labels
set(gca, 'FontSize', 14); 
box on;

print(gcf, 'plot_mae_new.png', '-dpng', '-r600');

