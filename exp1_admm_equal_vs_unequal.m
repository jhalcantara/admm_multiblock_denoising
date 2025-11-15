num_runs = 10;
max_iter = 2000;

res_x_all = nan(num_runs, max_iter);
res_z_all = nan(num_runs, max_iter);
mse_x_all = nan(num_runs, max_iter);
mse_z_all = nan(num_runs, max_iter);

% Data parameters
n = 3000;
sigma = 0.5;

N = 2; %N+1 blocks
block_size = n / N;
Ind = cell(1, N);  
for i = 1:N
    start_idx = (i - 1) * block_size + 1;
    end_idx = i * block_size;
    Ind{i} = start_idx:end_idx;
end

x0 = [];
alpha = ones(N,1);
omega = 4 * N; %scaled the problem by N
lambda = 0;
tol = 1e-4;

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

    % Run new_admm
    [gamma, delta, tau] = get_stepsize_admm(D_blocks, alpha, omega, lambda);
    [x, ~, history_x] = new_admm(Ind, D, D_blocks, x0, signal, alpha, omega, tau, gamma, delta, max_iter, tol,phi);
    len_x = length(history_x.r_norm);
    res_x_all(k, 1:len_x) = history_x.r_norm;
    mse_x_all(k, 1:len_x) = history_x.mae;

    % Run new_admm with equal stepsizes
    [gamma, delta, tau] = get_stepsize_admm(D_blocks, alpha, omega, 2);
    [z, ~, history_z] = new_admm(Ind, D, D_blocks, x0, signal, alpha, omega, tau, gamma, delta, max_iter, tol,phi);
    len_z = length(history_z.r_norm);
    res_z_all(k, 1:len_z) = history_z.r_norm;
    mse_z_all(k, 1:len_z) = history_z.mae;
end


% ==== Postprocessing ====
final_iter_x = mean(sum(~isnan(res_x_all), 2));  % average number of iterations
final_iter_z = mean(sum(~isnan(res_z_all), 2));

% Get last non-NaN value from each row
final_res_x = mean(arrayfun(@(k) res_x_all(k, find(~isnan(res_x_all(k,:)), 1, 'last')), 1:num_runs));
final_res_z = mean(arrayfun(@(k) res_z_all(k, find(~isnan(res_z_all(k,:)), 1, 'last')), 1:num_runs));


% For Proposed ADMM
final_mse_x = arrayfun(@(k) mse_x_all(k, find(~isnan(mse_x_all(k, :)), 1, 'last')), 1:num_runs);
mean_mse_x = mean(final_mse_x);
std_mse_x  = std(final_mse_x);

% For GS-ADMM
final_mse_z = arrayfun(@(k) mse_z_all(k, find(~isnan(mse_z_all(k, :)), 1, 'last')), 1:num_runs);
mean_mse_z = mean(final_mse_z);
std_mse_z  = std(final_mse_z);


% ==== Format strings for LaTeX table ====
header = 'ADMM & Iter & Residual & MSE $\\pm$ std \\\\ \\hline\n';
row1 = sprintf('Unequal stepsize & %d & %.2e & %.4f $\\\\pm$ %.6f \\\\\\\\ \n', ...
                round(final_iter_x), final_res_x, mean_mse_x, std_mse_x);
row2 = sprintf('Equal stepsize & %d & %.2e & %.4f $\\\\pm$ %.6f \\\\\\\\ \n', ...
                round(final_iter_z), final_res_z, mean_mse_z, std_mse_z);

% ==== Save to .txt ====
fid = fopen('admm_summary_table.txt', 'w');
fprintf(fid, header);
fprintf(fid, row1);
fprintf(fid, row2);
fclose(fid);


% ==== Save to .txt ====
fid = fopen('admm_summary_table.txt', 'w');
fprintf(fid, header);
fprintf(fid, row1);
fprintf(fid, row2);
fclose(fid);

