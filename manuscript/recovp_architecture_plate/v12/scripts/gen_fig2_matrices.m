function gen_fig2_matrices()
% Reconstruct the two matrices for the same received pulse as gen_fig2_waveforms.
% All learned quantities come from the frozen checkpoint's Stage-1 readout.
root = fileparts(fileparts(mfilename('fullpath')));
out = fullfile(root,'assets');
data = fullfile(root,'data');
d = load(fullfile(data,'case20_pulse2.mat'));
a = d.stage1;
run = jsondecode(fileread(fullfile(out,'verification.json')));
assert(run.replayed_input_exact && run.case_id==20 && run.pulse_one_based==2);
assert(strcmp(run.case_sha256,d.provenance.case_sha256));
assert(strcmp(run.checkpoint_sha256,d.provenance.checkpoint_sha256));
assert(run.seed==97 && run.epoch==512 && strcmp(run.solver,'B0'));
N = run.N;
K = 16;
L = 4096;
assert(isequal(size(a.mask),[N K]) && all(a.mask(:)>=0 & a.mask(:)<=1));
assert(isequal(size(a.delay),[K 1]) && all(abs(a.delay-a.anchors)<=2));
x = double(a.normalized_input);
r = double(a.scale);
assert(norm(x-double(d.y)/r)<1e-4 && abs(r-sqrt(mean(abs(double(d.y)).^2)))<2e-6);

% Recheck candidate order on the matched-filter amplitude, before refinement.
t = (0:run.Np-1)'/run.fs_hz - run.pulse_width_s/2;
p = exp(1i*pi*(run.bandwidth_hz/run.pulse_width_s)*t.^2);
spectrum = fft(p,L);
matched = abs(ifft(fft(x,L).*conj(spectrum)));
matched = matched(1:N);
local = matched==movmax(matched,13);
n = (0:N-1)';
allowed = n>=2 & n<=N-3;
anchors = zeros(K,1);
for k = 1:K
    selected = allowed & local;
    if ~any(selected), selected = allowed; end
    scores = matched;
    scores(~selected) = -Inf;
    [~,pos] = max(scores);
    anchors(k) = pos-1;
    allowed = allowed & abs(n-anchors(k))>=6;
end
assert(isequal(anchors,double(a.anchors)),'Anchor order differs from the archived run.');

% The fractional delay uses the signed frequencies in torch.fft.fftfreq order.
frequencies = [0:L/2-1,-L/2:-1]'/L;
delays = double(a.delay);
phase = exp(-2i*pi*frequencies*delays.');
templates = ifft((spectrum/sqrt(run.Np)).*phase,[],1);
atoms = double(a.mask).*templates(1:N,:);
B = atoms./(vecnorm(atoms)+1e-12);
assert(isequal(size(B),[N K]) && max(abs(vecnorm(B)-1))<1e-8);

% Three inverse-distance updates and the lower median for even N.
center = mean(x);
for iter = 1:3
    weight = 1./max(abs(x-center),1e-12);
    center = sum(weight.*x)/sum(weight);
end
distances = sort(abs(x-center));
sigma2 = max(distances(N/2)^2/log(2),1e-12);
rho = abs(B'*x).^2/sigma2;
z = double(a.v)+2*(log(9)-log1p(rho));
lambda = 1e-4+exp(30*tanh(z/30));
Lambda = diag(lambda);
assert(all(isfinite(lambda) & lambda>0) && nnz(Lambda)==K);
rhoErr = max(abs(rho-a.rho)./max(a.rho,1e-12));
lambdaErr = max(abs(lambda-a.precision)./a.precision);
assert(rhoErr<1e-6 && lambdaErr<1e-6);

% B0 solves all right-hand sides, then applies the result to the normalized IQ.
gram = B'*B;
normal = (gram+gram')/2 + Lambda;
right = normal\B';
coefficients = right*x;
solveErr = norm(normal*coefficients-B'*x)/norm(B'*x);
stage1 = double(d.y)-r*(B*coefficients);
stage1Err = norm(stage1-double(d.first))/norm(double(d.first));
assert(stage1Err<1e-6 && solveErr<1e-9);

% Only the display is binned. Every complex value participates in the solve.
% Rows increase in receive time, columns retain the matched-peak selection order.
binLength = 15;
energy = reshape(sum(reshape(abs(B).^2,binLength,[],K),1),[],K);
energyErr = max(abs(sum(energy,1)-sum(abs(B).^2,1)));
assert(energyErr<1e-12 && isequal(size(energy),[120 K]));
limitsB = [-40 0];
limitsL = [-4 8];
peak = max(energy(:));
energyDb = 10*log10(max(energy/peak,10^(limitsB(1)/10)));
logs = log10(lambda);
assert(all(logs>=limitsL(1) & logs<=limitsL(2)));
blues = palette([255 255 255; 202 227 245; 129 188 226; 45 126 187; 10 54 108]);
oranges = palette([255 194 122; 249 158 69; 230 105 30; 196 65 16; 133 37 9]);
blueCells = colors(energyDb,limitsB,blues);
orangeCells = uint8(255*ones(K,K,3));
diagonal = colors(logs,limitsL,oranges);
for k = 1:K
    orangeCells(k,k,:) = diagonal(k,1,:);
end
matrixSvg(out,'B',blueCells,32,10,'#B0C9DC','#567F9F');
matrixSvg(out,'Lambda',orangeCells,28,1,'#D9BFA8','#AA724A');
matrixKey(out,blueCells,orangeCells,blues,oranges,limitsB,limitsL,binLength/run.fs_hz);

% Save full precision locally for reproduction, independently of the SVG colors.
save(fullfile(data,'matrices.mat'),'B','Lambda','anchors','delays','rho','sigma2', ...
    'coefficients','stage1','energy','energyDb','binLength','blueCells','orangeCells', ...
    'blues','oranges','limitsB','limitsL','-v7');
atomsTable = table((1:K)',anchors,delays,double(a.v),rho,a.rho,lambda,a.precision, ...
    abs(coefficients),'VariableNames',{'atom_1based','anchor_0based','delay_samples', ...
    'head_v','rho_matlab','rho_archive','lambda_matlab','lambda_archive','abs_c_normalized'});
writetable(atomsTable,fullfile(data,'atoms.csv'));
% Inspect the known components only after solving. They never select the atoms.
signals = [double(d.s),double(d.j),double(d.y),stage1,double(d.final)];
responses = abs(ifft(fft(signals,L,1).*conj(spectrum),[],1));
[~,peakIndices] = max(responses(1:N-run.Np+1,:),[],1);
peaks = struct('target',peakIndices(1)-1,'jammer',peakIndices(2)-1, ...
    'received',peakIndices(3)-1,'stage1',peakIndices(4)-1,'final',peakIndices(5)-1);
targetAtom = find(anchors==peaks.target);
jammerAtom = find(anchors==peaks.jammer);
assert(isscalar(targetAtom) && isscalar(jammerAtom));
stats = struct('matlab',version('-release'),'case_id',run.case_id, ...
    'pulse_one_based',run.pulse_one_based,'K',K,'seed',run.seed,'epoch',run.epoch, ...
    'solver',run.solver,'provenance',d.provenance,'matched_anchors_verified',K, ...
    'dictionary_shape',size(B),'lambda_shape',size(Lambda),'order','as selected, no sorting', ...
    'max_unit_norm_error',max(abs(vecnorm(B)-1)),'max_relative_rho_error',rhoErr, ...
    'max_relative_lambda_error',lambdaErr,'normal_equation_residual',solveErr, ...
    'stage1_relative_l2_error',stage1Err,'lambda_min',min(lambda),'lambda_max',max(lambda), ...
    'off_diagonal_nonzeros',nnz(Lambda-diag(diag(Lambda))), ...
    'samples_per_display_row',binLength,'display_rows',size(energy,1), ...
    'peak_bin_energy',peak,'energy_conservation_error',energyErr, ...
    'dictionary_db_limits',limitsB,'lambda_log10_limits',limitsL, ...
    'matched_filter_peaks_zero_based',peaks,'target_peak_atom',targetAtom, ...
    'target_peak_lambda',lambda(targetAtom),'jammer_peak_atom',jammerAtom, ...
    'jammer_peak_lambda',lambda(jammerAtom), ...
    'dictionary_color','10 log10(sum of |B|^2 per bin / global maximum bin energy)', ...
    'regularizer_color','log10(diagonal value), off-diagonal zeros white');
for key = {'y','p','u','B','Lambda'}
    svg = fileread(fullfile(out,['asset_' key{1} '.svg']));
    digest = java.security.MessageDigest.getInstance('SHA-256');
    digest.update(uint8(strrep(svg,sprintf('\r\n'),sprintf('\n'))));
    stats.svg_sha256.(key{1}) = lower(reshape(dec2hex(typecast(digest.digest(),'uint8'),2).',1,[]));
end
fid = fopen(fullfile(out,'matrix_verification.json'),'w');
assert(fid>0);
guard = onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(stats));
disp(stats)
end

function lut = palette(stops)
lut = uint8(round(interp1(linspace(0,1,size(stops,1)),stops,linspace(0,1,256)')));
end

function rgb = colors(values,limits,lut)
levels = (values-limits(1))/diff(limits);
idx = 1+round(255*max(0,min(1,levels)));
rgb = reshape(lut(idx(:),:),[size(values) 3]);
end

function matrixSvg(out,name,cells,side,gridStep,gridColor,edgeColor)
% Combine only consecutive rows with identical quantized color. White cells
% remain on a white base. The IDs specify the exact column and row interval.
[rows,cols,~] = size(cells);
fid = fopen(fullfile(out,['asset_' name '.svg']),'w');
assert(fid>0);
guard = onCleanup(@() fclose(fid));
fprintf(fid,'<svg xmlns="http://www.w3.org/2000/svg" width="%dpt" height="%dpt" viewBox="0 0 %d %d">\n',side,side,side,side);
fprintf(fid,'<rect x="0" y="0" width="%d" height="%d" fill="#FFFFFF"/>\n',side,side);
for col = 1:cols
    rgb = reshape(cells(:,col,:),rows,3);
    starts = [1; find(any(rgb(2:end,:)~=rgb(1:end-1,:),2))+1; rows+1];
    for i = 1:numel(starts)-1
        first = starts(i);
        last = starts(i+1)-1;
        if all(rgb(first,:)==255), continue; end
        fprintf(fid,['<rect id="%s-c%02d-r%03d-%03d" x="%.8f" y="%.8f" ' ...
            'width="%.8f" height="%.8f" fill="#%02X%02X%02X"/>\n'],name,col,first,last, ...
            (col-1)*side/cols,(first-1)*side/rows,side/cols,(last-first+1)*side/rows,rgb(first,:));
    end
end
for k = 1:cols-1
    pos = k*side/cols;
    fprintf(fid,'<line x1="%.6f" y1="0" x2="%.6f" y2="%d" stroke="%s" stroke-width="0.14"/>\n',pos,pos,side,gridColor);
end
for k = gridStep:gridStep:rows-1
    pos = k*side/rows;
    fprintf(fid,'<line x1="0" y1="%.6f" x2="%d" y2="%.6f" stroke="%s" stroke-width="0.14"/>\n',pos,side,pos,gridColor);
end
fprintf(fid,'<rect x="0" y="0" width="%d" height="%d" fill="none" stroke="%s" stroke-width="0.4"/>\n</svg>\n',side,side,edgeColor);
end

function matrixKey(out,blueCells,orangeCells,blues,oranges,limitsB,limitsL,binSeconds)
% A separate, labelled enlargement of the exact same cells for visual review.
fig = figure('Visible','off','Color','w','Units','centimeters','Position',[1 1 20 9.7], ...
    'PaperPositionMode','auto','Renderer','painters','DefaultAxesFontName','Times New Roman', ...
    'DefaultAxesFontSize',10,'DefaultAxesTickDir','in','DefaultAxesBox','on');
guard = onCleanup(@() close(fig));
ax = axes(fig,'Position',[.078 .164 .317 .675]);
dt = binSeconds*1e6;
image(ax,[1 16],dt*[.5 size(blueCells,1)-.5],blueCells);
set(ax,'YDir','reverse','XTick',[1 4 8 12 16],'YTick',0:5:30);
ylabel(ax,'Receive time (\mus)');
xlabel(ax,'Atom index, k');
title(ax,'Dictionary energy (dB)','FontWeight','normal');
colormap(ax,double(blues)/255);
caxis(ax,limitsB);
cb = colorbar(ax,'Position',[.408 .164 .014 .675],'Ticks',-40:10:0);
cb.TickLabels = {'\leq-40','-30','-20','-10','0'};
cb.TickLabelInterpreter = 'tex';
ax = axes(fig,'Position',[.568 .164 .317 .675]);
image(ax,orangeCells);
set(ax,'YDir','reverse','XTick',[1 4 8 12 16],'YTick',[1 4 8 12 16]);
hold(ax,'on');
for k = 1.5:15.5
    line(ax,[k k],[.5 16.5],'Color',[.87 .80 .73],'LineWidth',.3);
    line(ax,[.5 16.5],[k k],'Color',[.87 .80 .73],'LineWidth',.3);
end
xlabel(ax,'Atom index, k');
ylabel(ax,'Row index');
title(ax,'Diagonal regularization, \Lambda','FontWeight','normal');
colormap(ax,double(oranges)/255);
caxis(ax,limitsL);
cb = colorbar(ax,'Position',[.898 .164 .014 .675],'Ticks',-4:3:8);
cb.TickLabels = {'10^{-4}','10^{-1}','10^{2}','10^{5}','10^{8}'};
cb.TickLabelInterpreter = 'tex';
print(fig,fullfile(out,'matrix_key.png'),'-dpng','-r300','-painters');
end
