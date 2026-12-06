% =============================================================================
% Provenance
%   Source : D:\paper_data\FCHEV\Audit\Representative_Duty_20261201\
%            capacity_source\solve_mixed_miqp_gap_native.m
%   Copied : 2026-12-06 (github_release_20261206)
%   Changes: none to the solver logic.  Solver budget, thread count and MIP
%            gap are read from the model struct fields written by
%            build_full_trip_miqp.py, which obtains them from
%            config/params.yaml (solver.lower.time_limit_s / threads / mip_gap).
%            The defaults below are only fallbacks for hand-built model files.
% =============================================================================
function solve_mixed_miqp_gap_native(model_path, result_path, start_path)
%SOLVE_MIXED_MIQP_GAP_NATIVE Solve the frozen mixed-stack MIQP and save MIP evidence.
%
% The original project solver stores only the CPLEX status. This companion
% solver uses the object-oriented CPLEX MATLAB interface so that the incumbent,
% best objective bound and relative MIP gap are retained for every task.

if nargin < 3
    start_path = "";
end

loaded = load(model_path);
model = loaded;
H = sparse(model.H);
c = double(model.c(:));
Aeq = sparse(model.Aeq);
beq = double(model.beq(:));
Aineq = sparse(model.Aineq);
bineq = double(model.bineq(:));
lb = double(model.lb(:));
ub = double(model.ub(:));
ctype = char(string(model.ctype(:)'));

assert(numel(c) == size(H,1) && size(H,1) == size(H,2), ...
    'Objective/Hessian dimension mismatch.');
assert(numel(c) == size(Aeq,2) && size(Aeq,1) == numel(beq), ...
    'Equality dimension mismatch.');
assert(numel(c) == size(Aineq,2) && size(Aineq,1) == numel(bineq), ...
    'Inequality dimension mismatch.');

if isfield(model, 'solverTimeLimitSeconds')
    effectiveTimeLimit = double(model.solverTimeLimitSeconds);
else
    effectiveTimeLimit = 600;
end
if isfield(model, 'solverThreads')
    solverThreads = double(model.solverThreads);
else
    solverThreads = 4;
end
if isfield(model, 'solverMipGap')
    solverMipGap = double(model.solverMipGap);
else
    solverMipGap = 1e-4;
end

n = numel(c);
cpx = Cplex();
cpx.Model.obj = c;
cpx.Model.Q = H;
cpx.Model.lb = lb;
cpx.Model.ub = ub;
cpx.Model.A = [Aineq; Aeq];
cpx.Model.lhs = [-inf(size(Aineq,1),1); beq];
cpx.Model.rhs = [bineq; beq];
cpx.Model.sense = 'minimize';
cpx.Model.ctype = ctype;
cpx.Param.threads.Cur = solverThreads;
cpx.Param.timelimit.Cur = effectiveTimeLimit;
cpx.Param.mip.tolerances.mipgap.Cur = solverMipGap;
cpx.Param.emphasis.numerical.Cur = 1;
cpx.Param.randomseed.Cur = 0;
cpx.Param.mip.display.Cur = 2;

x0 = [];
startProvided = false;
if strlength(string(start_path)) > 0 && exist(start_path, 'file')
    startData = load(start_path, 'x0');
    x0 = double(startData.x0(:));
    assert(numel(x0) == n, 'MIP start dimension mismatch.');
    cpx.MipStart.x = x0;
    startProvided = true;
end

timer = tic;
cpx.solve();
wall = toc(timer);

x = zeros(n,1);
fval = NaN;
exitflag = 0;
cplexStatus = NaN;
cplexStatusString = "";
message = "";
bestObjVal = NaN;
mipRelativeGap = NaN;
nodeCount = NaN;
nodeLeftCount = NaN;
method = NaN;

if isprop(cpx, 'Solution')
    solution = cpx.Solution;
    cplexStatus = double(solution.status);
    cplexStatusString = string(solution.statusstring);
    if isfield(solution, 'x') && ~isempty(solution.x)
        x = double(solution.x(:));
    end
    if isfield(solution, 'objval')
        fval = double(solution.objval);
    end
    if isfield(solution, 'bestobjval')
        bestObjVal = double(solution.bestobjval);
    end
    if isfield(solution, 'miprelgap')
        mipRelativeGap = double(solution.miprelgap);
    end
    if isfield(solution, 'nodecnt')
        nodeCount = double(solution.nodecnt);
    end
    if isfield(solution, 'nodeleftcnt')
        nodeLeftCount = double(solution.nodeleftcnt);
    end
    if isfield(solution, 'method')
        method = double(solution.method);
    end
    if cplexStatus == 101
        exitflag = 1;
    elseif any(cplexStatus == [102, 107])
        exitflag = 5;
    elseif cplexStatus == 103
        exitflag = -2;
    else
        exitflag = 0;
    end
end

save(result_path, 'x', 'fval', 'exitflag', 'cplexStatus', ...
    'cplexStatusString', 'message', 'bestObjVal', 'mipRelativeGap', ...
    'nodeCount', 'nodeLeftCount', 'method', 'wall', 'startProvided', ...
    'start_path', 'effectiveTimeLimit', 'solverThreads', 'solverMipGap', ...
    '-v7');
fprintf(['R3_MIQP_GAP exitflag=%d cplex=%g wall=%.3f ', ...
    'obj=%.12g best=%.12g gap=%.6g\n'], exitflag, cplexStatus, wall, ...
    fval, bestObjVal, mipRelativeGap);
end
