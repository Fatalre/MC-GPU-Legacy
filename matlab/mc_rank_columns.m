function [ranks,tieCounts] = mc_rank_columns(A)
%MC_RANK_COLUMNS Column-wise average ranks.
%
% Equal values receive the average of their
% corresponding ordinal ranks.
%
% tieCounts: N minus the number of unique
% observations in each column.

validateattributes(A,{'double','single'}, ...
    {'2d','real','finite','nonempty'});

A = double(A);

[N,D] = size(A);

ranks = zeros(N,D);

tieCounts = zeros(1,D);

for j = 1:D

    [values,order] = sort(A(:,j),'ascend');

    starts = [
        1
        find(values(2:end)~=values(1:end-1))+1
    ];

    ends = [
        starts(2:end)-1
        N
    ];

    counts = ends-starts+1;

    averageRanks = (starts+ends)/2;

    sortedRanks = repelem(averageRanks,counts);

    ranks(order,j) = sortedRanks;

    tieCounts(j) = N-numel(starts);

end

end
