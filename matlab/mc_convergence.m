
function results = mc_convergence(Y,sizes)

validateattributes(Y,{'numeric'}, ...
    {'2d','real','finite','nonempty'});

Y = double(Y);

N = size(Y,1);
nout = size(Y,2);

assert(N >= 2);

if nargin < 2

    sizes = [200 1000 1500 2000 ...
        5000 10000 50000 100000 ...
        500000 1000000 N];

end

sizes = unique(sizes);

sizes = sizes(sizes >= 2 & ...
    sizes <= N & sizes == floor(sizes));

assert(~isempty(sizes));

results = table();

previousMean = nan(1,nout);
previousStd = nan(1,nout);
previousLow = nan(1,nout);
previousHigh = nan(1,nout);

for n = sizes(:).'

    X = Y(1:n,:);

    mu = mean(X,1);
    sigma = std(X,0,1);

    sem = sigma/sqrt(n);

    S = sort(X,1);

    qidx = max(1,ceil([0.025 0.975]*n));

    low = S(qidx(1),:);
    high = S(qidx(2),:);

    ciLow = mu-1.96*sem;
    ciHigh = mu+1.96*sem;

    deltaMean = abs(mu-previousMean);
    deltaStd = abs(sigma-previousStd);

    deltaLow = abs(low-previousLow);
    deltaHigh = abs(high-previousHigh);

    T = table( ...
        repmat(n,nout,1), ...
        (1:nout).', ...
        mu.',sigma.',sem.', ...
        low.',high.', ...
        ciLow.',ciHigh.', ...
        deltaMean.',deltaStd.', ...
        deltaLow.',deltaHigh.', ...
        'VariableNames',{ ...
        'N','Output','Mean','STD','SEM', ...
        'P025','P975','Mean_CI95_Low', ...
        'Mean_CI95_High','Delta_Mean', ...
        'Delta_STD','Delta_P025','Delta_P975'});

    if isempty(results)
        results = T;
    else
        results = [results;T];
    end

    previousMean = mu;
    previousStd = sigma;
    previousLow = low;
    previousHigh = high;

end

end

