function [trials, targetIndices] = WSR(retained, native, lower, upper, evaluatedFE, maxFE)
%WSR  Weak solution reshaping for real-valued decisions.
%   [trials, targetIndices] = WSR(retained, native, lower, upper, ...
%                                evaluatedFE, maxFE)
%
%   Call after evaluating each batch of host-generated offspring and before
%   survivor selection or archive update. Supply the previous population or
%   archive as retained and just the new evaluated offspring as native.
%   WSR generates extra trial decisions. The host evaluates these decisions
%   and selects survivors from the combined pool.
%
%   Interface
%   retained and native are scalar structs. For a set of n solutions use
%   finite double matrices with one row per solution in the same order.
%     dec   n-by-D decision vectors within the D lower and upper bounds.
%     obj   n-by-M minimization objectives. Negate maximized objectives
%           and use the same scaling for all batches and retained rows.
%     con   n-by-K residuals. All entries in a feasible row are <= 0.
%           For bounds alone use [] or zeros(n, 0).
%
%   evaluatedFE counts all function evaluations so far, including
%   initialization, earlier trials and this native batch. Set maxFE to
%   the total run budget. Keep one random stream throughout the run.
%   WSR activates when evaluatedFE >= 0.5*maxFE and budget remains.
%   Weak offspring are native rows outside the first constraint-ranked
%   front of the combined retained and native sets. WSR considers those
%   rows in order, up to the remaining budget.
%
%   trials is a T-by-D matrix of unevaluated, bound-clipped decisions.
%   targetIndices(j) identifies the 1-based row in native that generated
%   trials(j,:). It is a source index. The host decides which rows survive.
%   Evaluate all objectives and constraints for each trial once and count
%   T additional FE. When T is zero, proceed with retained and native.
%   Use zeros(n,0) for empty constraint matrices when stacking the sets.
%
%   Example 1. A complete call with two retained rows and two offspring
%   This example uses base MATLAB. The first native row is dominated by
%   the second. The resulting pool is ready for host selection.
%     rng(7, 'twister')
%     lower = [0 0];
%     upper = [1 1];
%     evaluate = @(X) deal([sum(X.^2,2), sum((1-X).^2,2)], ...
%                           zeros(size(X,1),0));
%     retained.dec = [0.1 0.1; 0.9 0.9];
%     [retained.obj, retained.con] = evaluate(retained.dec);
%     native.dec = [0.2 0.8; 0.5 0.5];
%     [native.obj, native.con] = evaluate(native.dec);
%     evaluatedFE = 4;
%     maxFE = 6;
%     [trials, targetIndices] = WSR(retained, native, lower, upper, ...
%                                   evaluatedFE, maxFE);
%     pool.dec = [retained.dec; native.dec];
%     pool.obj = [retained.obj; native.obj];
%     pool.con = [retained.con; native.con];
%     if ~isempty(trials)
%         [trialObj, trialCon] = evaluate(trials);
%         evaluatedFE = evaluatedFE + size(trials,1);
%         pool.dec = [pool.dec; trials];
%         pool.obj = [pool.obj; trialObj];
%         pool.con = [pool.con; trialCon];
%     end
%     assert(isequal(targetIndices, 1) && evaluatedFE == 5)
%
%   Example 2. Using the evaluated population returned by QBSI
%   This example requires QBSI.m. The two sample offspring stand in for
%   a batch from the host. The evaluator here has no internal FE counter.
%     rng(7, 'twister')
%     lower = [0 0];
%     upper = [1 1];
%     evaluate = @(X) deal([sum(X.^2,2), sum((1-X).^2,2)], ...
%                           zeros(size(X,1),0));
%     [retained, info] = QBSI(6, lower, upper, evaluate);
%     native.dec = [0.2 0.8; 0.5 0.5];
%     [native.obj, native.con] = evaluate(native.dec);
%     evaluatedFE = info.evaluations + size(native.dec,1);
%     maxFE = 30;
%     [trials, targetIndices] = WSR(retained, native, lower, upper, ...
%                                   evaluatedFE, maxFE);
%     assert(evaluatedFE == 20 && size(trials,1) <= maxFE-evaluatedFE)
%     pool.dec = [retained.dec; native.dec];
%     pool.obj = [retained.obj; native.obj];
%     pool.con = [retained.con; native.con];
%     if ~isempty(trials)
%         [trialObj, trialCon] = evaluate(trials);
%         evaluatedFE = evaluatedFE + size(trials,1);
%         pool.dec = [pool.dec; trials];
%         pool.obj = [pool.obj; trialObj];
%         pool.con = [pool.con; trialCon];
%     end
%     assert(size(pool.dec,1) == 8 + size(trials,1) && evaluatedFE <= maxFE)
%
%   See also QBSI.

    validateattributes(evaluatedFE, {'double'}, {'real', 'scalar', 'integer', 'nonnegative'});
    validateattributes(maxFE, {'double'}, {'real', 'scalar', 'integer', 'positive'});
    validateattributes(lower, {'double'}, {'real', 'finite', 'vector', 'nonempty'});
    validateattributes(upper, {'double'}, {'real', 'finite', 'vector', 'numel', numel(lower)});
    lower = reshape(lower, 1, []);
    upper = reshape(upper, 1, []);
    if any(lower > upper)
        error('WSR:Bounds', 'Each lower bound must be at most its upper bound.');
    end

    retained = validateSet(retained, numel(lower));
    native = validateSet(native, numel(lower));
    if size(retained.obj, 2) ~= size(native.obj, 2) || size(retained.con, 2) ~= size(native.con, 2)
        error('WSR:PopulationColumns', 'RETAINED and NATIVE must use the same objective and constraint columns.');
    end

    % Eq. (4). Check the budget after the host has evaluated this batch.
    trials = zeros(0, numel(lower));
    targetIndices = [];
    if evaluatedFE < 0.5 * maxFE || evaluatedFE >= maxFE || isempty(native.dec)
        return
    end

    decisions = [retained.dec; native.dec];
    objectives = [retained.obj; native.obj];
    constraints = [retained.con; native.con];
    firstFront = constrainedFirstFront(objectives, constraints);
    retainedCount = size(retained.dec, 1);
    eligible = find(~firstFront(retainedCount + 1:end));
    eligible = eligible(1:min(numel(eligible), maxFE - evaluatedFE));
    if isempty(eligible)
        return
    end

    % The same reference front and progress fraction apply to the batch.
    references = find(firstFront);
    centre = mean(decisions(references, :), 1);
    progress = evaluatedFE / maxFE;
    proposals = zeros(numel(eligible), numel(lower));
    proposedTargets = zeros(1, numel(eligible));
    used = 0;
    for k = 1:numel(eligible)
        local = eligible(k);
        i = retainedCount + local;
        current = decisions(i, :);
        % Sample a base, then find the nearest guide in objective space.
        leader = decisions(references(randi(numel(references))), :);
        [~, near] = min(sum((objectives(references, :) - objectives(i, :)).^2, 2));
        guide = decisions(references(near), :);

        % Eq. (5). Draw the signs separately for the two perturbations.
        signs = 2 * (rand(1, 2) > .5) - 1;
        amplitude = abs(sin(pi * progress));
        ell = signs * (1 + .5 * amplitude);
        J1 = 4 * sin(2 * pi * ell(1)) * exp(.5 * cos(pi * ell(1)));
        J2 = 2 * sin(2 * pi * ell(2)) * exp(.5 * cos(pi * ell(2)));
        K1 = J1 / 3;
        K2 = J2 / 2;
        % A singleton front needs the full pool to supply distinct donors.
        if numel(references) >= 2
            donor = references(randperm(numel(references), 2));
        else
            donor = randperm(size(decisions, 1), 2);
        end
        r1 = decisions(donor(1), :);
        r2 = decisions(donor(2), :);

        % Consume both uniform draws even when the shared draw sets u1=u2=1.
        beta = rand < .5;
        u1 = beta * 3 * rand + (1 - beta);
        u2 = beta * rand + (1 - beta);
        % Eq. (6). Repair the bounds and skip trials identical to the target.
        candidate = leader + K1 * (u1 * guide - u2 * r1) ...
            - K2 * (u1 * centre - u2 * r2);
        candidate = min(max(candidate, lower), upper);
        invalid = ~isfinite(candidate);
        candidate(invalid) = current(invalid);
        if isequal(candidate, current)
            continue
        end

        used = used + 1;
        proposals(used, :) = candidate;
        proposedTargets(used) = local;
    end

    if used > 0
        trials = proposals(1:used, :);
        targetIndices = proposedTargets(1:used);
    end
end

function population = validateSet(population, decisionCount)
    if ~isstruct(population) || ~isscalar(population) || ~all(isfield(population, {'dec', 'obj', 'con'}))
        error('WSR:Population', 'Each input population must be a scalar struct with fields dec, obj, and con.');
    end
    validateattributes(population.dec, {'double'}, {'real', 'finite', '2d', 'ncols', decisionCount});
    count = size(population.dec, 1);
    validateattributes(population.obj, {'double'}, {'real', 'finite', '2d', 'nrows', count});
    if isequal(population.con, [])
        population.con = zeros(count, 0);
    end
    validateattributes(population.con, {'double'}, {'real', 'finite', '2d', 'nrows', count});
    if size(population.obj, 2) == 0
        error('WSR:Objectives', 'At least one objective column is required.');
    end
end

function firstFront = constrainedFirstFront(objectives, constraints)
    % Rank feasible rows by Pareto dominance and infeasible rows by total
    % positive violation. The original objectives still guide trial creation.
    infeasible = any(constraints > 0, 2);
    violation = sum(max(constraints(infeasible, :), 0), 2);
    objectives(infeasible, :) = max(objectives, [], 1) + violation;

    count = size(objectives, 1);
    firstFront = true(count, 1);
    for i = 1:count
        noWorse = all(objectives <= objectives(i, :), 2);
        strictlyBetter = any(objectives < objectives(i, :), 2);
        firstFront(i) = ~any(noWorse & strictlyBetter);
    end
end
