function phi = generate_block_signal(n)
%GENERATE_BLOCK_SIGNAL Generate a piecewise constant block signal of length n
    base_positions = [0.1 0.13 0.15 0.23 0.25 0.4 0.44 0.65 0.76 0.78];
    heights =        [4   -5   3   -4    5   -4   4    -2   4    -5];

    % Convert base_positions (in [0,1]) to indices in 1:n
    x = linspace(0, 1, n);
    phi = zeros(1, n);

    % Accumulate step changes to generate block signal
    for i = 1:length(base_positions)
        phi = phi + (x >= base_positions(i)) * heights(i);
    end
end
