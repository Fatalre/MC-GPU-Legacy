function [X,Y] = greenhouse_rk4_cpu64(P,U,x0,Ts,h)

assert(isa(P,'double'));
assert(size(P,2)==31);
assert(size(U,2)==3);
assert(numel(x0)==9);

N = size(P,1);

nsub = round(Ts/h);

assert(nsub>=1 && abs(nsub*h-Ts)<1e-10);

X = repmat(x0(:).',N,1);

% Preserve original model safety limits

idx = [1 13:16 27];

P(:,idx) = max(P(:,idx),1e-6);

idx = [12 23 26];

P(:,idx) = max(P(:,idx),1e-3);

alpha = min(max(P(:,24),0),1);

latent = P(:,10)./(sqrt(pi).*P(:,12));

for k = 1:size(U,1)-1

    Tout = U(k,1);
    I = U(k,2);
    Tw = U(k,3);

    for j = 1:nsub

        k1 = rhs(X,P,latent,Tout,I,Tw);

        k2 = rhs(X+h*k1/2,P,latent,Tout,I,Tw);

        k3 = rhs(X+h*k2/2,P,latent,Tout,I,Tw);

        k4 = rhs(X+h*k3,P,latent,Tout,I,Tw);

        X = X+h/6*(k1+2*k2+2*k3+k4);

    end

end

Y = [
    X(:,1), ...
    alpha.*X(:,2)+(1-alpha).*X(:,7), ...
    X(:,3:6)];

assert(all(isfinite(X),'all'));
assert(all(isfinite(Y),'all'));

end


function D = rhs(X,P,latent,Tout,I,Tw)

x1 = X(:,1);
x2 = X(:,2);
x3 = X(:,3);
x4 = X(:,4);
x5 = X(:,5);
x6 = X(:,6);
x7 = X(:,7);
x8 = X(:,8);
x9 = X(:,9);

Cpcm = max(P(:,9)+latent.* ...
    exp(-((x7-P(:,11))./P(:,12)).^2),1e-6);

d1 = ( ...
    P(:,2).*(Tout-x1)+P(:,3).*I+ ...
    P(:,4).*(x2-x1)+ ...
    P(:,5).*(x3-x1)+P(:,6).*(x4-x1)+ ...
    P(:,7).*(x5-x1)+P(:,8).*(x6-x1)+ ...
    P(:,22).*(20-x1)+P(:,29).*(x9-x1)) ...
    ./P(:,1);

d2 = ( ...
    P(:,4).*(x1-x2)+P(:,25).*I+ ...
    P(:,30).*(x9-x2))./Cpcm;

d3 = ( ...
    P(:,17).*(x8-x3)+P(:,5).*(x1-x3)+ ...
    P(:,21).*(x4-x3))./P(:,13);

d4 = ( ...
    P(:,18).*(x8-x4)+P(:,6).*(x1-x4)+ ...
    P(:,21).*((x3-x4)+(x5-x4)))./P(:,14);

d5 = ( ...
    P(:,19).*(x8-x5)+P(:,7).*(x1-x5)+ ...
    P(:,21).*((x4-x5)+(x6-x5)))./P(:,15);

d6 = ( ...
    P(:,20).*(x8-x6)+P(:,8).*(x1-x6)+ ...
    P(:,21).*(x5-x6))./P(:,16);

d7 = (x2-x7)./P(:,23);

d8 = (Tw-x8)./P(:,26);

d9 = ( ...
    P(:,28).*(Tout-x9)+ ...
    P(:,29).*(x1-x9)+ ...
    P(:,30).*(x2-x9)+ ...
    P(:,31).*I)./P(:,27);

D = [d1,d2,d3,d4,d5,d6,d7,d8,d9];

end
