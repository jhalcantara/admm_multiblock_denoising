function [x, y, history] = gauss_seidel_admm(Ind, D, D_blocks, x0, phi, alpha, omega, tau, gamma, max_iter, tol, true_signal)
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
    
    % Precompute Cholesky factors
    L_factors = cell(N,1);
    for i = 1:N
        Di = D_blocks{i};
        H = alpha(i)*eye(length(Ind{i})) + gamma * (Di' * Di);
        L_factors{i} = chol(H, 'lower');
    end

    Dx = D * x;
    res = Dx - y;
    % History 
    if nargin < 12
        true_signal = [];
    end

    history = struct('objval', [], 'r_norm', [],'mae', []);
    
    for k = 1:max_iter
        % 1. Update x blocks (Gauss-Seidel: update residual after each x_i)
        res_in_between = res; 
        Dit_res_between = zeros(n,1);
        for i = 1:N
            Di = D_blocks{i};
            inds = Ind{i};
            xi_old = x(inds);
            ai = phi(inds);
            alpha_i = alpha(i);
        
            % Compute local residual b_i using current res
            b = res_in_between - Di * xi_old + lambda / gamma;
            rhs = alpha_i * ai - gamma * Di' * b;
        
            L = L_factors{i};
            xi_new = L' \ (L \ rhs);
        
            % Update x and Dx incrementally
            x(inds) = xi_new;
        
            dx = xi_new - xi_old;
            Dx = Dx + Di * dx;
            res_in_between = Dx - y;
            Dit_res_between(inds) =  Di'*res_in_between;  
        end


        % 2. Update y (prox of MCP)
        v = Dx +  lambda / gamma;
        y = prox_mcp(v, omega / gamma, tau);

        % 3. Update dual variable
        res = Dx - y;
        lambda = lambda + gamma * res;

        % Bookkeeping
        primal_res = norm(res);
        Dt_new_res = D'*res; 
        dual_res = zeros(N,1);
        for i = 1:N
            dual_res(i) = norm(gamma*(Dit_res_between(Ind{i})-Dt_new_res(Ind{i})));
        end
        dual_res = max(dual_res);

        obj = 0.5 * norm(x - phi)^2/N + omega * sum(mcp_penalty(Dx, tau));

        history.objval(end+1) = obj;
        history.r_norm(end+1) = max(primal_res,dual_res);
        
        if ~isempty(true_signal)
            history.mae(end+1) = sum(abs(x- true_signal))/n;
        end

        if max(primal_res,dual_res) < tol
            break;
        end
    end
end
