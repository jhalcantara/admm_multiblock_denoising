% MCP penalty
function p = mcp_penalty(w, tau)
    p = zeros(size(w));
    idx = abs(w) <= tau;
    p(idx) = abs(w(idx)) - (w(idx).^2) / (2 * tau);
    p(~idx) = tau / 2;
end
