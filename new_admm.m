function [x, y, history] = new_admm(Ind, D, D_blocks, x0, phi, alpha, omega, tau, gamma, delta, max_iter, tol,true_signal)
    % Default to 2 blocks if Ind not specified
    n = length(phi);
    N = length(Ind);

    if isempty(x0); x0 = zeros(n,1); end
    if isempty(alpha), alpha = ones(N,1); end
    if isempty(max_iter), max_iter = 500; end
    if isempty(tol), tol = 1e-4; end

    % Dimensions
    x = x0;
    y = zeros(n-1,1);
    lambda = zeros(n-1,1);
    
    % Precompute Cholesky decomp of blocks
    L_factors = cell(N,1);
    for i = 1:N
        Di = D_blocks{i};
        H = alpha(i)*eye(length(Ind{i})) + gamma * (Di' * Di);
        L_factors{i} = chol(H, 'lower');
    end
    
    if nargin < 13
        true_signal = [];
    end
    % History
    history = struct('objval', [], 'r_norm', [],'mae', []);
    
    for k = 1:max_iter
        % 1. Update x blocks
        res = D*x - y;
        res_old = res; 
        diff_iter = zeros(n,1);

        Dx = zeros(n-1,1);
        for i = 1:N
            Di = D_blocks{i};
            inds = Ind{i};
            ai = phi(inds);
            alpha_i = alpha(i);
            xi = x(inds);

            % Solve: min 0.5*alpha_i||X_i - a_i||^2 + (gamma/2)||Di * X_i + res/N - Di* x_i + lambda/gamma||^2

            Di_xi = Di*xi;
            b = res/N - Di_xi + lambda/gamma;
            rhs = alpha_i*ai - gamma * Di' * b;

            L = L_factors{i};
            xi_new = L' \ (L \ rhs);
            x(inds) = xi_new;

            %For residual calculation
            Di_xi_new = Di*xi_new;
            Dx = Dx + Di_xi_new;
            diff_iter(inds) = Di'*(Di_xi_new-Di_xi); 
        end

        % 2. Update y (prox of MCP)
        % Dx = D * x;
        v = Dx + N*lambda/delta;
        y = prox_mcp(v, omega/delta, tau);

        % 3. Update dual variable
        res = Dx - y;
        lambda = lambda + delta* res/N;

        % Bookkeeping
        primal_res = norm(res);
        
        diff_res = D'*(-delta*res + gamma*res_old)/N;  
        dual_res = zeros(N,1);
        for i = 1:N
            dual_res(i) = norm(diff_res(Ind{i}) + gamma*diff_iter(Ind{i}));
        end
        dual_res = max(dual_res);

        obj = 0.5 * norm(x - phi)^2/N + omega * sum(mcp_penalty(Dx, tau));
        history.objval(end+1) = obj;
        history.r_norm(end+1) = max(primal_res,dual_res);
    
        if ~isempty(true_signal)
            history.mae(end+1) = sum(abs(x - true_signal))/n;
        end
        % Check convergence
        if max(primal_res,dual_res) < tol 
            break;
        end
    end
end
