function render_chapter4_revision(detectionOnly)
% MATLAB R2021a. All plots use registered measured values and share their scales.
arguments
    detectionOnly (1,1) logical = false
end
root = fileparts(fileparts(mfilename('fullpath')));
data = fullfile(root,'supplement','data');
figures = fullfile(root,'figures');
names = {'ReCoVP-Hybrid','MREDNet','CVED-Net','GMM-OMP','Max-TF'};
color = [0.01 0.33 0.57; 0.80 0.32 0.08; 0.46 0.24 0.63; 0.11 0.49 0.38; 0.37 0.38 0.40];
marks = {'o','s','^','d','v'};
if detectionOnly
    plotDetection(data,figures,names,color,marks);
    fprintf('MATLAB %s rendered Figure 7.\n',version('-release'));
    return
end
S = load(fullfile(data,'figure3_4_plot_values.mat'));
plotSpectrograms(S,figures);
plotProcess(S,figures);
plotRangeDoppler(S,figures);
plotError(data,figures,names,color,marks);
plotDetection(data,figures,names,color,marks);
plotWidths(fullfile(data,'width_J20_M2_M4_selected66.csv'),figures);
plotFidelity(data,figures,names,color,marks);
fprintf('MATLAB %s wrote seven figure pairs.\n',version('-release'));
end

function f = newFigure(height)
f=figure('Visible','off','Units','inches','Position',[1 1 7.12 height], ...
    'Color','w','Renderer','painters','DefaultAxesFontName','Times New Roman', ...
    'DefaultTextFontName','Times New Roman','DefaultAxesFontSize',8.3, ...
    'DefaultAxesFontUnits','points','DefaultAxesLineWidth',0.65, ...
    'DefaultAxesBox','on','DefaultAxesTickDir','in','DefaultLineLineWidth',1.1);
end

function output(f,folder,name)
drawnow;
exportgraphics(f,fullfile(folder,[name '.png']),'Resolution',600,'BackgroundColor','white');
if strcmp(name,'Fig5_range_and_Doppler')
    sheet=f.Position(3:4);
    set(f,'PaperUnits','inches','PaperSize',sheet,'PaperPosition',[0 0 sheet], ...
        'PaperPositionMode','manual','InvertHardcopy','off');
    print(f,fullfile(folder,[name '.pdf']),'-dpdf','-painters');
else
    exportgraphics(f,fullfile(folder,[name '.pdf']),'ContentType','vector','BackgroundColor','white');
end
close(f);
end

function lab(ax,x,y)
xlabel(ax,x,'FontSize',8.5);
if strlength(string(y))>0, ylabel(ax,y,'FontSize',8.5); end
end

function L=key(ax,h,names,where)
L=legend(ax,h,names,'Location',where,'Box','on','EdgeColor',[.12 .12 .12], ...
    'FontName','Times New Roman','FontSize',7.3,'Interpreter','none');
L.ItemTokenSize=[13 8];
end

function plotSpectrograms(S,folder)
f=newFigure(4.25);
tiledlayout(f,2,2,'TileSpacing','compact','Padding','compact');
label={'(a)  S + E','(b)  S + J + E','(c)  Stage 1','(d)  ReCoVP-Hybrid'};
assert(size(S.copies_us,1)==4);
for k=1:4
    ax=nexttile(k);
    imagesc(ax,S.t_stft,S.frequency,squeeze(S.stft(k,:,:)),S.stft_limits);
    set(ax,'YDir','normal','Layer','top','XTick',12:2:24,'YTick',[-15 0 15]);
    xlim(ax,S.process_xlim_us); ylim(ax,[-21 21]); colormap(ax,parula(256));
    lab(ax,{'Time (\mus)',label{k}},'Frequency (MHz)');
    if k==2
        hold(ax,'on');
        for copy=1:4
            text(ax,mean(S.copies_us(copy,:)),18.2,num2str(copy), ...
                'Color','w','HorizontalAlignment','center','FontSize',7.5);
        end
    end
    if k==4
        c=colorbar(ax); c.Layout.Tile='east'; c.Label.String='Power (dB)';
        c.Ticks=-15:5:15; c.FontName='Times New Roman'; c.FontSize=8.0;
    end
end
output(f,folder,'Fig3_four_stage_STFT');
end

function plotProcess(S,folder)
f=newFigure(5.1);
tiledlayout(f,3,1,'TileSpacing','compact','Padding','compact');
stageColor=[.10 .49 .38]; finalColor=[.01 .33 .57];
region=S.t>=S.process_xlim_us(1) & S.t<=S.process_xlim_us(2);
edges=unique(S.copies_us(:));
for panel=1:3
    ax=nexttile(panel); hold(ax,'on');
    xlim(ax,S.process_xlim_us); xticks(ax,12:2:24); ax.Layer='top';
    for edge=edges.'
        xline(ax,edge,':','Color',[.73 .74 .76],'LineWidth',.6,'HandleVisibility','off');
    end
    if panel==1
        h(1)=plot(ax,S.t,S.simulated_j_amp,'--','Color',[.24 .25 .27],'LineWidth',.95);
        h(2)=plot(ax,S.t,S.first_remove_amp,'-','Color',stageColor,'LineWidth',.8);
        h(3)=plot(ax,S.t,S.remove_amp,'-','Color',finalColor,'LineWidth',.8);
        high=max([S.simulated_j_amp(region),S.first_remove_amp(region),S.remove_amp(region)]);
        ylim(ax,[0 1.35*high]);
        key(ax,h,{'Simulated interference','Stage 1 subtraction','Total subtraction'},'northwest');
        lab(ax,{'Time (\mus)','(a)'},'Subtracted magnitude');
    elseif panel==2
        plot(ax,S.t,S.window_score,'-','Color',stageColor,'LineWidth',1.0);
        ylim(ax,[0 1.08]); yticks(ax,[0 .5 1]);
        lab(ax,{'Time (\mus)','(b)'},'Window coverage w(n)');
    else
        h(1)=plot(ax,S.t,S.recovery_residual_amp(1,:),'-','Color',stageColor,'LineWidth',.75);
        h(2)=plot(ax,S.t,S.recovery_residual_amp(2,:),'-','Color',finalColor,'LineWidth',.75);
        ylim(ax,[0 1.10*max(S.recovery_residual_amp(:,region),[],'all')]);
        key(ax,h(1:2),{'Stage 1 residual','Final residual'},'northwest');
        lab(ax,{'Time (\mus)','(c)'},'Residual magnitude');
    end
end
output(f,folder,'Fig4_time_domain_process');
end

function plotRangeDoppler(S,folder)
f=newFigure(5.2);
tiledlayout(f,2,4,'TileSpacing','compact','Padding','compact');
ax=nexttile(1,[1 4]); hold(ax,'on');
h(1)=plot(ax,S.range_bins,S.pc_db(2,:),'-','Color',[.77 .32 .12]);
h(2)=plot(ax,S.range_bins,S.pc_db(1,:),'--','Color',[.24 .24 .25]);
h(3)=plot(ax,S.range_bins,S.pc_db(4,:),'-','Color',[.01 .33 .57]);
xlim(ax,[0 1200]); ylim(ax,[-48 8]); yline(ax,0,':','Color',[.6 .6 .6],'HandleVisibility','off');
xline(ax,S.target_bin,':','Color',[.22 .22 .22],'HandleVisibility','off');
text(ax,S.target_bin+15,3,sprintf('%d',S.target_bin),'FontSize',7.8);
lab(ax,{'Delay bin','(a)'},'Pulse compression (dB)');
key(ax,h,{'ISRRJ input','Same-noise reference','ReCoVP-Hybrid'},'northwest');
for k=1:2
    ax=nexttile(5+(k-1)*2,[1 2]);
    if k==1
        panel='(b)  ISRRJ input'; index=2;
    else
        panel='(c)  ReCoVP-Hybrid'; index=4;
    end
    vectorSurface(ax,S,index,panel,k==2);
end
output(f,folder,'Fig5_range_and_Doppler');
end

function vectorSurface(ax,S,index,panel,withColorbar)
% Orthographic projection of the measured 3-D surface to vector facets.
% Paint the far facets first to keep the plotted PDF in vector form.
r=find(S.range_bins>=S.target_bin-154 & S.range_bins<=S.target_bin+186);
r=r(1:2:end);
z=squeeze(S.rd_db(index,:,r));
[peak,k]=max(S.rd_db(index,:,S.target_bin+1),[],2);
q=unique([1:2:numel(S.fd_khz),numel(S.fd_khz),k]);
[delay,doppler]=meshgrid(double(S.range_bins(r)),double(S.fd_khz(q)));
z=z(q,:);
R=[min(delay,[],'all') max(delay,[],'all')];
D=[min(doppler,[],'all') max(doppler,[],'all')];
Z=[-42 2];
az=deg2rad(44); el=deg2rad(29);
camera=[sin(az) -cos(az) 0; cos(az)*sin(el) sin(az)*sin(el) cos(el); ...
        cos(az)*cos(el) sin(az)*cos(el) -sin(el)];
project=@(r,d,z) [(double(r(:))-R(1))/(R(2)-R(1))*1.42, ...
    (double(d(:))-D(1))/(D(2)-D(1)), (double(z(:))-Z(1))/(Z(2)-Z(1))*.75]*camera.';
vertex=project(delay,doppler,max(z,Z(1)));
gridIndex=reshape(1:numel(delay),size(delay));
aa=gridIndex(1:end-1,1:end-1); bb=gridIndex(2:end,1:end-1);
cc=gridIndex(2:end,2:end); dd=gridIndex(1:end-1,2:end);
faces=[aa(:) bb(:) cc(:) dd(:)];
[~,order]=sort(mean(reshape(vertex(faces,3),size(faces)),2),'descend');
faces=faces(order,:);
v=mean(reshape(z(faces),size(faces)),2);
cmap=parula(64);
colors=max(1,min(64,1+floor((v+42)/42*63)));
colormap(ax,cmap);

hold(ax,'on'); axis(ax,'equal'); axis(ax,'off');
xlim(ax,[-1.09 1.46]); ylim(ax,[-.31 1.57]);
set(ax,'SortMethod','childorder');
pale=[.82 .83 .85]; ink=[.19 .20 .22];
for power=[-40 -20 0]
    outline(ax,project([R(1) R(2) R(2)],[D(2) D(2) D(1)],[power power power]),pale,.55);
    point=project(R(1),D(2),power);
    text(ax,point(1)-.045,point(2),sprintf('%d',power), ...
        'HorizontalAlignment','right','FontSize',7.2);
end
for sample=ceil(R(1)/100)*100:100:floor(R(2)/100)*100
    outline(ax,project([sample sample sample],[D(1) D(2) D(2)],[Z(1) Z(1) Z(2)]),pale,.43);
    point=project(sample,D(1),Z(1));
    text(ax,point(1)+.005,point(2)-.065,sprintf('%d',sample), ...
        'HorizontalAlignment','center','FontSize',7.2);
end
for freq=[-10 0 10]
    outline(ax,project([R(1) R(2) R(2)],[freq freq freq],[Z(1) Z(1) Z(2)]),pale,.43);
    point=project(R(1),freq,Z(1));
    text(ax,point(1)-.036,point(2)-.035,sprintf('%d',freq), ...
        'HorizontalAlignment','right','FontSize',7.2);
end
depth=mean(reshape(vertex(faces,3),size(faces)),2);
layers=linspace(min(depth)-eps,max(depth)+eps,31);
for level=30:-1:1
    layer=depth>=layers(level) & depth<layers(level+1);
    for shade=unique(colors(layer)).'
        subset=faces(layer & colors==shade,:);
        patch(ax,'Faces',subset,'Vertices',vertex(:,1:2),'FaceColor',cmap(shade,:), ...
            'EdgeColor','none','FaceAlpha',1);
    end
end
outline(ax,project([R(1) R(1) R(2)],[D(2) D(1) D(1)],[Z(1) Z(1) Z(1)]),ink,.65);
outline(ax,project([R(1) R(1)],[D(2) D(2)],[Z(1) Z(2)]),ink,.65);
peakPoint=project(S.target_bin,S.fd_khz(k),peak);
plot(ax,peakPoint(1),peakPoint(2),'o','MarkerSize',3,'MarkerFaceColor','w', ...
    'MarkerEdgeColor',[.15 .15 .15],'LineWidth',.7);
text(ax,-1.01,.60,'Power (dB)','Rotation',90,'HorizontalAlignment','center','FontSize',8.15);
text(ax,-.55,-.12,'Doppler (kHz)','HorizontalAlignment','center','FontSize',8.15);
text(ax,.62,-.11,'Delay bin','HorizontalAlignment','center','FontSize',8.15);
text(ax,.15,-.255,panel,'HorizontalAlignment','center','FontSize',8.2);
if withColorbar
    cx=1.17; cy=.16; length=.95;
    for j=1:size(cmap,1)
        low=cy+(j-1)*length/64; high=cy+j*length/64;
        patch(ax,[cx cx+.067 cx+.067 cx],[low low high high],cmap(j,:), ...
            'EdgeColor','none');
    end
    rectangle(ax,'Position',[cx cy .067 length],'EdgeColor',ink,'LineWidth',.5);
    for v=[-40 -20 0]
        y=cy+(v+42)/42*length;
        text(ax,cx+.09,y,sprintf('%d',v),'FontSize',7.2);
    end
end
end

function outline(ax,vertices,color,width)
plot(ax,vertices(:,1),vertices(:,2),'-','Color',color,'LineWidth',width);
end

function P = loadTable(file)
P=readtable(file,'VariableNamingRule','preserve','TextType','string');
end

function h=curves(ax,table,names,color,marks,ycol,scale,logY)
hold(ax,'on');
h=gobjects(numel(names),1);
for k=1:numel(names)
    select=sortrows(table(table.method==string(names{k}),:),'x');
    assert(height(select)>0 && all(isfinite(select.(ycol))));
    if logY, op=@semilogy; else, op=@plot; end
    h(k)=op(ax,select.x,select.(ycol)*scale,'-','Color',color(k,:),'Marker',marks{k}, ...
        'LineWidth',1.0,'MarkerSize',2.5,'MarkerEdgeColor',color(k,:),'MarkerFaceColor',color(k,:));
    if height(select)>20, h(k).MarkerIndices=1:2:height(select); end
end
if logY, set(ax,'YScale','log'); end
end

function plotError(data,folder,names,color,marks)
f=newFigure(2.5); tiledlayout(f,1,2,'Padding','compact','TileSpacing','compact');
T=loadTable(fullfile(data,'figure5_EU.csv'));
sides=["SNR","JSR"];
for k=1:2
    ax=nexttile(k);
    h=curves(ax,T(T.panel==sides(k),:),names,color,marks,'E_U',1,true);
    set(ax,'YTick',10.^(-2:1)); ylim(ax,[.007 10]);
    if k==1
        lab(ax,{'SNR (dB)','(a)'},'E_U'); xlim(ax,[-31 21]); xticks(ax,-30:10:20);

    else
        lab(ax,{'JSR (dB)','(b)'},''); xlim(ax,[-1 36]); xticks(ax,0:5:35);
        l=key(ax,h,names,'northwest'); l.NumColumns=2;
    end
end
output(f,folder,'Fig6_waveform_error');
end

function plotDetection(data,folder,names,color,marks)
f=newFigure(2.15); tiledlayout(f,1,2,'Padding','compact','TileSpacing','compact');
T=loadTable(fullfile(data,'figure6_fixed_pd.csv'));
jsrTicks=0:5:35;
jsrRows=T(T.panel=="JSR",:);
for k=1:numel(names)
    assert(isequal(sort(jsrRows.x(jsrRows.method==string(names{k}))).',jsrTicks), ...
        'Each receiver must have one measured value at every 5 dB JSR point.');
end
for k=1:2
    ax=nexttile(k);
    if k==1
        h=curves(ax,T(T.panel=="SNR",:),names,color,marks,'pd',100,false);
        lab(ax,{'SNR (dB)','(a)'},'P_D (%)');
        xlim(ax,[-31 21]); xticks(ax,-30:10:20);
        key(ax,h,names,'southeast');
    else
        curves(ax,jsrRows,names,color,marks,'pd',100,false);
        lab(ax,{'JSR (dB)','(b)'},'P_D (%)');
        xlim(ax,[-1 36]); xticks(ax,jsrTicks);
    end
    ylim(ax,[0 104]); yticks(ax,0:20:100);
end
output(f,folder,'Fig7_fixed_threshold_detection');
end

function plotWidths(file,folder)
f=newFigure(2.9); tiledlayout(f,1,3,'Padding','compact','TileSpacing','compact');
T=loadTable(file);
colors=[.03 .40 .65; .80 .32 .08; .11 .49 .38];
marks={'o','s','^'}; widths=[18 36 72]; labels={'P_D (%)','E_U','SJRIF (dB)'};
assert(height(T)==66 && all(ismember(T.width_samples,widths)));
for col=1:3
    ax=nexttile(col); hold(ax,'on'); xlim(ax,[-20.5 .5]); xticks(ax,-20:4:0);
    h=gobjects(6,1); legendLabels=cell(6,1);
    for copies=1:2
        n=2*copies;
        if n==2, style='-'; else, style='--'; end
        for k=1:3
            s=sortrows(T(T.M==n & T.width_samples==widths(k),:),'snr_db');
            assert(height(s)==11 && all(diff(s.snr_db)==2));
            metric={'pd','E_U','sjrif_db'}; v=s.(metric{col});
            if col==1, v=v*100; end
            index=(copies-1)*3+k;
            h(index)=plot(ax,s.snr_db,v,style,'Color',colors(k,:),'Marker',marks{k}, ...
                'LineWidth',1.05,'MarkerSize',3.3,'MarkerEdgeColor',colors(k,:));
            if n==2, h(index).MarkerFaceColor=colors(k,:); else, h(index).MarkerFaceColor='w'; end
            legendLabels{index}=sprintf('M=%d, %.1f %cs',n,widths(k)/60,181);
        end
    end
    if col==1
        ylim(ax,[0 104]); yticks(ax,0:25:100);
        L=key(ax,h,legendLabels,'southeast'); L.FontSize=6.8; L.ItemTokenSize=[14 7];
    elseif col==2
        set(ax,'YScale','log'); ylim(ax,[.01 1]); yticks(ax,[.01 .1 1]);
    else
        ylim(ax,[0 8]); yticks(ax,0:2:8);
    end
    lab(ax,{'SNR (dB)',sprintf('(%c)',96+col)},labels{col});
end
output(f,folder,'Fig8_slice_width_joint');
end

function plotFidelity(data,folder,names,color,marks)
f=newFigure(2.85); tiledlayout(f,1,2,'Padding','compact','TileSpacing','compact');
T=loadTable(fullfile(data,'paired_damage_ECDF.csv'));
ax=nexttile(1); hold(ax,'on');
h=gobjects(numel(names),1);
for k=1:numel(names)
    t=T(T.method==string(names{k}),:);
    assert(height(t)==2048);
    h(k)=stairs(ax,t.D_S,100*t.empirical_probability,'-','Color',color(k,:),'LineWidth',1.05);
    ii=round([.1 .5 .9]*height(t));
    plot(ax,t.D_S(ii),100*t.empirical_probability(ii),marks{k}, ...
        'Color',color(k,:),'MarkerFaceColor',color(k,:),'MarkerSize',3.5);
end
set(ax,'XScale','log'); ylim(ax,[0 104]); yticks(ax,0:25:100);
xlim(ax,[10^floor(log10(min(T.D_S))) 10^ceil(log10(max(T.D_S)))]);
lab(ax,{'Target increment damage D_S','(a)'},'Empirical CDF (%)');
key(ax,h,names,'southeast');
T=loadTable(fullfile(data,'figure8_strong_target.csv'));
ax=nexttile(2); hold(ax,'on');
for k=1:3
    seed=[17 41 97]; P=sortrows(T(T.endpoint==seed(k),:),'snr_db');
    h(k)=plot(ax,P.snr_db,P.D_S,['-' marks{k}], ...
        'Color',color(k,:),'MarkerFaceColor',color(k,:),'MarkerSize',4);
end
ylim(ax,[0 .66]); xlim(ax,[15.55 20.45]); xticks(ax,[16 18 20]);
lab(ax,{'SNR (dB)','(b)'},'Target increment damage D_S');
key(ax,h(1:3),{'Seed 17','Seed 41','Seed 97'},'northwest');
output(f,folder,'Fig9_target_increment_fidelity');
end
