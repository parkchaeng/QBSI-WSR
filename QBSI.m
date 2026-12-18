function [population, info] = QBSI(N, lower, upper, evaluate, projection)
%QBSI  Improved qubit Bloch sphere initialization for real-valued decisions.
%   [pop, info] = QBSI(N, lower, upper, evaluate)
%   [pop, info] = QBSI(N, lower, upper, evaluate, projection)
%
%   Call once at the start of a run, in place of the host's initializer.
%   QBSI generates 3*N candidates, projects them into the feasible region
%   and evaluates them in one batch. It assigns one candidate per objective
%   direction by minimizing the total weighted Tchebycheff cost. Pass the N
%   selected rows and their stored evaluations directly to the host.
%
%   Interface
%   Use finite double arrays with one solution per row. The D entries of
%   lower and upper bound the D decision variables. Equal bounds fix a
%   variable. The callback [F, C] = evaluate(X) receives a 3*N-by-D matrix.
%   Return the following arrays in the same row order.
%     F   3*N-by-M scaled objectives to minimize. Negate maximized
%         objectives and use consistent scales throughout the search.
%     C   3*N-by-K constraint residuals. Feasibility requires every
%         residual <= 0. For bounds alone return [] or zeros(3*N, 0).
%   pop is a scalar struct with matrices dec (N-by-D), obj (N-by-M) and
%   con (N-by-K). Row i corresponds to info.directions(i,:) and candidate
%   info.selectedIndices(i) in the original pool. These indices are unique.
%   Choose N >= M to include all objective axes. If N < M the directions
%   cover only the first N axes.
%
%   Evaluation budget
%   Reserve 3*N function evaluations (FE) plus any FE used by a custom
%   projection. info.evaluations = info.candidateEvaluations +
%   info.projectionEvaluations. Count each FE once. If the evaluator already
%   updates a counter, reconcile it with this total. Seed the random stream
%   once per run in the caller and use deterministic coordinate maps.
%
%   Example 1. Box bounds, two objectives, base MATLAB
%     rng(7, 'twister')
%     N = 6;
%     lower = [0 0];
%     upper = [1 1];
%     evaluate = @(X) deal([sum(X.^2,2), sum((1-X).^2,2)], []);
%     [pop, info] = QBSI(N, lower, upper, evaluate);
%     evaluatedFE = info.evaluations;
%     assert(evaluatedFE == 18 && isequal(size(pop.dec), [6 2]))
%
%   Example 2. Affine constraint, Optimization Toolbox
%   Maximize both variables subject to x1 + x2 <= 6. In normalized
%   coordinates z, x = lower + z.*span, so the inequality is 2*z1+4*z2 <= 3.
%     rng(7, 'twister')
%     lower = [1 2];
%     upper = [3 6];
%     span = upper - lower;
%     P.encode = @(X) (X-lower)./span;
%     P.decode = @(Z) lower + Z.*span;
%     P.A = [2 4];
%     P.b = 3;
%     evaluate = @(X) deal(-(X-lower)./span, sum(X,2)-6);
%     [pop, info] = QBSI(6, lower, upper, evaluate, P);
%     assert(all(pop.con <= 0, 'all') && info.evaluations == 18)
%
%   Adapting the projection to another problem
%   Omit projection for bounds alone. For a polytope, supply a scalar
%   struct as in Example 2. encode maps each row to normalized free
%   coordinates and decode restores the original variables, including any
%   fixed variables. For each row z impose A*z.' <= b and 0 <= z <= 1.
%   Use nonzero rows of A and a region with a strict interior. LINPROG
%   finds an interior point and QUADPROG minimizes squared displacement.
%   The scheduling study used problem-specific coordinate maps and
%   inequalities with N = 100 and M = 3.
%
%   For other geometries pass a function handle in the fifth argument.
%   [X, extraFE] = projection(raw) must return a feasible 3*N-by-D matrix
%   in the original row order after minimum-displacement projection, plus
%   the number of model evaluations it used (zero for an explicit map).
%   Return residuals for the original constraints from evaluate. QBSI
%   stops if any projected row violates a bound or has a positive residual.
%
%   See also WSR, matchpairs, linprog, quadprog.

    narginchk(4, 5);
    if nargin < 5
        projection = [];
    end
    validateattributes(N, {'double'}, {'scalar', 'integer', 'positive', 'finite'});
    validateattributes(lower, {'double'}, {'vector', 'real', 'finite', 'nonempty'});
    validateattributes(upper, {'double'}, {'vector', 'real', 'finite', 'numel', numel(lower)});
    lower = reshape(lower, 1, []);
    upper = reshape(upper, 1, []);
    assert(all(lower <= upper), 'QBSI:Bounds', 'Each lower bound must be at most its upper bound.');
    assert(isa(evaluate, 'function_handle'), 'QBSI:Evaluator', 'Supply an evaluation function handle.');

    % Eq. (1). Each angle pair gives three candidate values for variable j.
    D = numel(lower);
    S = zeros(3*N, D);
    for i = 1:N
        for j = 1:D
            phi = 2*pi*rand;
            theta = 2*pi*rand;
            S(i, j) = cos(phi)*sin(theta);
            S(i+N, j) = sin(phi)*sin(theta);
            S(i+2*N, j) = cos(theta);
        end
    end
    % The study also drew a box sample. Keep the subsequent RNG position
    % reproducible. These discarded draws incur zero model evaluations.
    rand(3*N, D);
    raw = .5*((1+S).*upper + (1-S).*lower);

    % Eq. (2). Only the projected decisions enter the evaluation batch.
    projectionFE = 0;
    if isempty(projection)
        X = min(max(raw, lower), upper);
    elseif isa(projection, 'function_handle')
        [X, projectionFE] = projection(raw);
        validateattributes(projectionFE, {'numeric'}, {'scalar', 'real', 'integer', 'nonnegative', 'finite'});
        projectionFE = double(projectionFE);
    else
        X = projectAffine(raw, projection);
    end
    validateattributes(X, {'double'}, {'size', [3*N, D], 'real', 'finite'});
    assert(all(X >= lower & X <= upper, 'all'), ...
        'QBSI:ProjectionBounds', 'Projected decisions must satisfy the original variable bounds.');

    [F, C] = evaluate(X);
    validateattributes(F, {'double'}, {'2d', 'nrows', 3*N, 'nonempty', 'real', 'finite'});
    if isequal(C, [])
        C = zeros(3*N, 0);
    end
    validateattributes(C, {'double'}, {'2d', 'nrows', 3*N, 'real', 'finite'});
    assert(all(C <= 0, 'all'), 'QBSI:ProjectionFeasibility', ...
        'All evaluated candidates must satisfy the original constraints. Check the projection.');

    % Eq. (3). Match directions (rows) to distinct pool indices (columns).
    directions = objectiveDirections(N, size(F, 2));
    deviation = F - min(F, [], 1);
    cost = zeros(N, 3*N);
    for i = 1:N
        cost(i, :) = max(deviation.*directions(i, :), [], 2).';
    end
    % One common scale preserves the assignment and bounds each cost by 1.
    scale = max(cost, [], 'all');
    if scale > 0
        cost = cost/scale;
    end
    [pairs, unmatched] = matchpairs(cost, (N+1)*(N+2), 'min');
    assert(isempty(unmatched) && size(pairs, 1) == N, 'QBSI:Assignment', ...
        'Every objective direction must be assigned to a distinct candidate.');
    [~, order] = sort(pairs(:, 1));
    selected = reshape(pairs(order, 2), 1, []);
    population = struct('dec', X(selected, :), 'obj', F(selected, :), 'con', C(selected, :));
    info = struct('selectedIndices', selected, 'directions', directions, ...
        'candidateEvaluations', 3*N, 'projectionEvaluations', projectionFE, ...
        'evaluations', 3*N + projectionFE);
end

function X = projectAffine(raw, projection)
    assert(isstruct(projection) && isscalar(projection) && ...
        all(isfield(projection, {'encode', 'decode', 'A', 'b'})) && ...
        isa(projection.encode, 'function_handle') && isa(projection.decode, 'function_handle'), ...
        'QBSI:Projection', 'Supply an affine projection specification or a projection callback.');
    target = projection.encode(raw);
    validateattributes(target, {'double'}, {'2d', 'nrows', size(raw, 1), 'nonempty', 'real', 'finite'});
    d = size(target, 2);
    A = projection.A;
    b = projection.b(:);
    validateattributes(A, {'double'}, {'2d', 'nonempty', 'ncols', d, 'real', 'finite'});
    validateattributes(b, {'double'}, {'numel', size(A, 1), 'real', 'finite'});
    rowScale = sqrt(sum(A.^2, 2));
    assert(all(isfinite(rowScale) & rowScale > 0), 'QBSI:ConstraintRows', ...
        'Projection inequalities must have finite, positive row norms.');
    A = A./rowScale;
    b = b./rowScale;
    I = eye(d);
    lo = zeros(d, 1);
    hi = ones(d, 1);
    G = [A; I; -I];
    h = [b; hi; lo];

    % Maximize the minimum slack in normalized coordinates.
    lpOptions = optimoptions('linprog', 'Display', 'none');
    [interior, ~, flag] = linprog([lo; -1], [G, ones(size(G, 1), 1)], h, ...
        [], [], [lo; 0], [hi; inf], lpOptions);
    assert(flag > 0 && interior(end) > 0 && all(G*interior(1:d) < h), ...
        'QBSI:Interior', 'The affine projection requires a strict feasible interior.');
    centre = interior(1:d);

    qpOptions = optimoptions('quadprog', 'Algorithm', 'interior-point-convex', 'Display', 'none');
    Z = zeros(size(target));
    interiorFraction = 64*sqrt(eps);
    for i = 1:size(target, 1)
        [v, ~, flag] = quadprog(I, -target(i, :).', A, b, [], [], lo, hi, [], qpOptions);
        assert(flag > 0, 'QBSI:ProjectionSolve', 'The quadratic projection did not converge.');
        % The small interior step protects feasibility after decoding.
        Z(i, :) = (1-interiorFraction)*v.' + interiorFraction*centre.';
    end
    assert(all(G*Z.' <= h, 'all'), 'QBSI:AffineFeasibility', ...
        'The projected candidates must satisfy the normalized affine constraints.');
    X = projection.decode(Z);
end

function W = objectiveDirections(N, M)
    if M == 1
        W = ones(N, 1);
        return;
    end
    if N <= M
        W = eye(N, M);
        return;
    end
    % Lexicographic simplex grid, then axes followed by farthest points.
    h = 1;
    while nchoosek(h+M-1, M-1) < N
        h = h+1;
    end
    grid = simplexLattice(h, M)/h;
    axes = eye(M);
    chosen = zeros(N, 1);
    distance = inf(size(grid, 1), 1);
    for i = 1:N
        if i <= M
            chosen(i) = find(all(grid == axes(i, :), 2), 1);
        else
            [~, chosen(i)] = max(distance);
        end
        distance = min(distance, sum((grid-grid(chosen(i), :)).^2, 2));
        distance(chosen(1:i)) = -inf;
    end
    W = grid(chosen, :);
end

function rows = simplexLattice(total, dimensions)
    if dimensions == 1
        rows = total;
        return;
    end
    rows = zeros(nchoosek(total+dimensions-1, dimensions-1), dimensions);
    used = 0;
    for coordinate = 0:total
        suffix = simplexLattice(total-coordinate, dimensions-1);
        count = size(suffix, 1);
        rows(used+(1:count), :) = [repmat(coordinate, count, 1), suffix];
        used = used+count;
    end
end
