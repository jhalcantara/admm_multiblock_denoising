% Proximal operator of MCP: coeff*P_{tau}
function y = prox_mcp(w, coeff, tau)
    y = zeros(size(w));
    abs_v = abs(w);
    
    idx2 = abs_v > coeff & abs_v <= tau;
    factor = tau / (tau - coeff);
    sgn = sign(w(idx2));
    y(idx2) = factor * (w(idx2) - coeff * sgn);

    idx3 = abs_v > tau;
    y(idx3) = w(idx3);
end

