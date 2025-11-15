% Difference operator D
function D = diff_operator(n)
    D = diag(ones(n,1)) - diag(ones(n-1,1),1);
    D(end,:) = []; % D is (n-1) x n
end
