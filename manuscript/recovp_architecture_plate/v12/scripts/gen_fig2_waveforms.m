function gen_fig2_waveforms()
% Reproduce the Chapter 4 ISRRJ pulse in MATLAB R2021a.
% The noise realization and the learned output are tied to the archived run.
% Run extract_case.py once if data/case20_pulse2.mat is not present.
root = fileparts(fileparts(mfilename('fullpath')));
out = fullfile(root,'assets');
if ~isfolder(out), mkdir(out); end
d = load(fullfile(root,'data','case20_pulse2.mat'));

fs = 60e6;
Tp = 10e-6;
bw = 30e6;
N = 1800;
Np = round(fs*Tp);
n = (0:N-1)';
M = 4;
W = round(0.90e-6*fs);
period = (M+1)*W + 1;
snrDb = -2;
jsrDb = 15;
pulse = 2;
assert(Np==600 && W==54 && period==271);
assert(isequal(size(d.final),[N 1]) && all(isfinite(d.final)));

% Complex, centered baseband chirp and the delayed echo including slow time.
t = (0:Np-1)'/fs - Tp/2;
p = exp(1i*pi*(bw/Tp)*t.^2);
localTime = (n-d.delay)/fs;
active = localTime>=0 & localTime<Tp;
tc = localTime(active)-Tp/2;
phase = d.phi0 + pi*(bw/Tp)*tc.^2 + 2*pi*d.doppler*tc;
echo = d.amplitude*exp(1i*phase)*exp(2i*pi*d.doppler*(N/fs)*(pulse-1));
s = complex(zeros(N,1,'single'));
s(active) = single(echo);
assert(isequal(find(active)-1,(777:1376)') && isequal(s,d.s));

% Each captured slice is played back four times after a one-sample delay.
% Keep the channel phase continuous in absolute receive time.
starts = find(active,1):period:find(active,1,'last')-W+1;
raw = complex(zeros(N,1));
for first = starts
    src = first + (0:W-1);
    dst = first + W + 1 + (0:M*W-1);
    raw(dst) = repmat(double(s(src)),M,1);
end
raw = raw.*exp(1i*(d.channel_phase + 2*pi*d.offset*(n/fs)));
on = raw~=0;
assert(numel(starts)==3 && nnz(on)==3*M*W);
assert(abs(double(d.active_power)-mean(abs(double(s(active))).^2))<1e-6);
% The frozen study archived the width sweep at 20 dB in complex single.
% Reproduce both roundings to get the exact input seen in inference.
basePower = double(d.active_power*single(10^(20/10)));
j20 = single(raw*sqrt(basePower/mean(abs(raw(on)).^2)));
j = j20*single(10^((jsrDb-20)/20));
epsilon = d.noise_0db*single(10^(-snrDb/20));
u = s + epsilon;
y = u + j;
assert(isequal(j,d.j) && isequal(u,d.u) && isequal(y,d.y), ...
       'The simulated IQ pulse differs from the archived model input.');

% d.u is the noisy reference. Only d.final is the trained model output.
uHat = d.final;
relativeEnergy = @(a) norm(double(a)-double(u))^2/norm(double(u))^2;
errors = [relativeEnergy(y),relativeEnergy(d.first),relativeEnergy(uHat)];
assert(max(abs(errors-[5.8548313012 0.6449655240 0.2523170109]))<1e-6);
limit = max(abs(real(double([y;uHat]))))*1.04;
waveform(out,'asset_y',real(double(y)),limit);
waveform(out,'asset_p',real(p),1.04);
waveform(out,'asset_u',real(double(uHat)),limit);

record = struct('matlab',version('-release'),'case_id',20,'pulse_one_based',pulse, ...
    'model','ReCoVP-Hybrid','seed',97,'epoch',512,'solver','B0', ...
    'case_sha256','896c4983644440c9c7fdcbc485f3250487318ca41c18d637374b4d8284610bc7', ...
    'checkpoint_sha256','432bef570d09f9fd87668b504d312d6840319d1afbc6020e73301141c7ac48ed', ...
    'fs_hz',fs,'bandwidth_hz',bw,'pulse_width_s',Tp,'N',N,'Np',Np, ...
    'target_start_zero_based',find(active,1)-1,'snr_db',snrDb,'support_jsr_db',jsrDb, ...
    'slice_samples',W,'copies_per_slice',M,'period_samples',period, ...
    'burst_starts_zero_based',starts+W,'replayed_input_exact',isequal(y,d.y), ...
    'asset_y','MATLAB replay of s + epsilon + j, real part', ...
    'asset_p','MATLAB centered baseband LFM, real part', ...
    'asset_u','Archived ReCoVP-Hybrid final output, real part', ...
    'receive_and_restore_I_limits',[-limit limit], ...
    'pulse_EU_input_stage1_output',errors);
fid = fopen(fullfile(out,'verification.json'),'w');
assert(fid>0);
cleanup = onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(record));
disp(record);
end

function waveform(out,name,I,limit)
% Use every I sample, left to right, with a common linear calibration.
width = 440;
height = 220;
lineWidth = 1.10;
x = linspace(lineWidth/2,width-lineWidth/2,numel(I))';
y = height/2 - (height-lineWidth)/2*I/limit;
assert(all(y>0 & y<height));
fid = fopen(fullfile(out,[name '.svg']),'w');
assert(fid>0);
guard = onCleanup(@() fclose(fid));
fprintf(fid,'<svg xmlns="http://www.w3.org/2000/svg" width="%dpt" height="%dpt" viewBox="0 0 %d %d">\n', ...
        width,height,width,height);
fprintf(fid,'<polyline fill="none" stroke="#1F5B99" stroke-width="%.2f" stroke-linejoin="round" stroke-linecap="round" points="',lineWidth);
fprintf(fid,'%.6f,%.6f ',[x,y].');
fprintf(fid,'"/>\n</svg>\n');

% Print a black coverage mask so edge pixels remain translucent on any ground.
fig = figure('Visible','off','Color','w','Units','points','Position',[0 0 width height], ...
             'PaperUnits','points','PaperSize',[width height], ...
             'PaperPosition',[0 0 width height],'InvertHardcopy','off','Renderer','painters');
cleanup = onCleanup(@() close(fig));
ax = axes(fig,'Position',[0 0 1 1],'Visible','off','XLim',[0 width], ...
          'YLim',[0 height],'YDir','reverse');
line(ax,x,y,'Color','k','LineWidth',lineWidth,'Clipping','off');
mask = print(fig,'-RGBImage','-painters','-r600');
alpha = uint8(255)-mask(:,:,1);
rgb = repmat(reshape(uint8([31 91 153]),1,1,3),size(alpha,1),size(alpha,2));
imwrite(rgb,fullfile(out,[name '.png']),'Alpha',alpha, ...
        'ResolutionUnit','meter','XResolution',round(600/0.0254),'YResolution',round(600/0.0254));
end
