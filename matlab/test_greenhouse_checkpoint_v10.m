function test_greenhouse_checkpoint_v10(refRoot,phase,folder)

A = load(fullfile(refRoot, ...
    'mc_candidate17_v10','seed_31001','inputs.mat'));

R = load(fullfile(refRoot, ...
    'mc_candidate17_v10','seed_31001','mc_results.mat'));

N = 256;

P = A.P(1:N,:);

Qref = R.Q(1:N,:);

Eref = R.energyClosure(1:N);

opts.batchSize = 64;
opts.gpuIndex = 1;

opts.metadata = {'checkpoint-test',31001};

if ~isfolder(folder)
    mkdir(folder);
end

open = @(p,o) greenhouse_mc_checkpoint_v10( ...
    'open',folder,p,A.U,A.x0,A.Ts,A.h, ...
    A.startRow,A.variant,o);

switch phase

    case 'local'

        fprintf('\n========== LOCAL CHECKPOINT TESTS ==========\n');

        dependency = fullfile(folder,'dependency.txt');

        fid = fopen(dependency,'w');
        assert(fid>=0);
        fprintf(fid,'original-source');
        fclose(fid);

        opts.checkpointSources = {dependency};

        [state,guard] = open(P,opts);

        [Q,D,info] = greenhouse_mc_checkpoint_v10( ...
            'run',state);

        assert(info.newBlocks==4);
        assert(info.resumedBlocks==0);

        verify(Q,D,Qref,Eref);

        clear guard

        fprintf('Initial computation: PASS\n');

        %% Missing block

        block = fullfile(folder, ...
            'block_000000065_000000128.mat');

        assert(isfile(block));

        delete(block);

        [state,guard] = open(P,opts);

        [Q,D,info] = greenhouse_mc_checkpoint_v10( ...
            'run',state);

        assert(info.newBlocks==1);
        assert(info.resumedBlocks==3);

        verify(Q,D,Qref,Eref);

        clear guard

        fprintf('Missing block recovery: PASS\n');

        %% Valid MAT-file with corrupted numerical payload

        backup = [block '.backup'];

        copyfile(block,backup);

        B = load(block);

        B.result(1,1) = B.result(1,1)+0.1;

        save(block,'-struct','B','-v7.3');

        [state,guard] = open(P,opts);

        reject(@() mc_checkpoint( ...
            'read',state.cp,65,128), ...
            '', 'Checkpoint data checksum mismatch');

        clear guard

        copyfile(backup,block,'f');

        delete(backup);

        fprintf('Corrupted numerical block rejected: PASS\n');

        %% Modified parameters

        Pbad = P;

        Pbad(1,1) = Pbad(1,1)+1;

        reject(@() open(Pbad,opts), ...
            'MCGPU:CheckpointMismatch','');

        fprintf('Modified parameters rejected: PASS\n');

        %% Modified batch size

        changed = opts;

        changed.batchSize = 32;

        reject(@() open(P,changed), ...
            'MCGPU:CheckpointMismatch','');

        fprintf('Modified batch size rejected: PASS\n');

        %% Modified study configuration

        changed = opts;

        changed.metadata = {'changed-test',31001};

        reject(@() open(P,changed), ...
            'MCGPU:CheckpointMismatch','');

        fprintf('Modified metadata rejected: PASS\n');

        %% Modified historical forcing

        Ubad = A.U;

        Ubad(1,1) = Ubad(1,1)+0.01;

        reject(@() greenhouse_mc_checkpoint_v10( ...
            'open',folder,P,Ubad,A.x0,A.Ts,A.h, ...
            A.startRow,A.variant,opts), ...
            'MCGPU:CheckpointMismatch','');

        fprintf('Modified forcing rejected: PASS\n');

        %% Modified source dependency

        fid = fopen(dependency,'a');
        assert(fid>=0);

        fprintf(fid,'modified');

        fclose(fid);

        reject(@() open(P,opts), ...
            'MCGPU:CheckpointMismatch','');

        fprintf('Modified source dependency rejected: PASS\n');

        fid = fopen(dependency,'w');

        fprintf(fid,'original-source');

        fclose(fid);

        %% Final complete recovery

        [state,guard] = open(P,opts);

        [Q,D,info] = greenhouse_mc_checkpoint_v10( ...
            'run',state);

        assert(info.newBlocks==0);
        assert(info.resumedBlocks==4);

        verify(Q,D,Qref,Eref);

        clear guard

        fprintf('Final complete recovery: PASS\n');

        fprintf('\nALL LOCAL CHECKPOINT TESTS PASSED\n');

    case 'start'

        [state,guard] = open(P,opts);

        greenhouse_mc_checkpoint_v10('run',state);

    case 'resume'

        [state,guard] = open(P,opts);

        [Q,D,info] = greenhouse_mc_checkpoint_v10( ...
            'run',state);

        assert(info.resumedBlocks>=1);
        assert(info.newBlocks>=1);

        assert(info.resumedBlocks+info.newBlocks==4);

        verify(Q,D,Qref,Eref);

        fprintf('EXTERNAL SIGKILL RECOVERY PASSED\n');

    case 'hold'

        [state,guard] = open(P,opts);

        fid = fopen(fullfile(folder,'ready'),'w');

        assert(fid>=0);

        fprintf(fid,'locked');

        fclose(fid);

        fprintf('Checkpoint lock acquired.\n');

        pause(120);

        clear guard

    case 'probe'

        reject(@() open(P,opts), ...
            'MCGPU:JobLocked','');

        fprintf('COMPETING PROCESS LOCK TEST PASSED\n');

    case 'unlocked'

        [state,guard] = open(P,opts);

        clear guard

        fprintf('LOCK RELEASE AFTER PROCESS DEATH PASSED\n');

    otherwise

        error('Unknown test phase.');

end

end


function verify(Q,D,Qref,Eref)

assert(isequal(Q,Qref));

assert(isequal(D.EnergyClosure,Eref));

assert(all(D.Finite));

fprintf('Reference QoI difference: %.12e\n', ...
    max(abs(Q-Qref),[],'all'));

end


function reject(fun,identifier,message)

caught = false;

try

    fun();

catch ME

    if ~isempty(identifier)
        assert(strcmp(ME.identifier,identifier), ...
            'Unexpected error: %s',ME.message);
    end

    if ~isempty(message)
        assert(contains(ME.message,message), ...
            'Unexpected error: %s',ME.message);
    end

    caught = true;

    fprintf('Expected rejection: %s\n',ME.message);

end

assert(caught,'Invalid checkpoint was accepted.');

end
