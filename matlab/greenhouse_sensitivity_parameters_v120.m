function [P,X] = greenhouse_sensitivity_parameters_v120(W,C)
% Transform normalized independent UQ groups
% into the frozen 31-parameter greenhouse model.

validateattributes(W,{'double'}, ...
    {'2d','real','finite','nonempty','>=',0,'<=',1});

assert(size(W,2)==C.D);

S = C.spec;

N = size(W,1);

%% Original v1.0.0 transformations

X = S.lower(:).' + ...
    W.*(S.upper(:).'-S.lower(:).');

P = repmat(S.pNominal(:).',N,1);

for k = 1:C.D

    ids = S.groups{k};

    switch S.transforms{k}

        case 'multiply'

            P(:,ids) = P(:,ids).*X(:,k);

        case 'add'

            P(:,ids) = P(:,ids)+X(:,k);

        otherwise

            error('Unsupported UQ transformation.');

    end

end

%% Original physical envelope

assert(all(isfinite(P),'all'));

assert(all(P>=S.pLower(:).'-1e-10,'all'));

assert(all(P<=S.pUpper(:).'+1e-10,'all'));

end
