function render_chapter4_m4()
% MATLAB R2021a. All plots use registered measured values and share their scales.
root = fileparts(fileparts(mfilename('fullpath')));
data = fullfile(root,'supplement','data');
figures = fullfile(root,'figures');
names = {'ReCoVP-Hybrid','MREDNet','CVED-Net','GMM-OMP','Max-TF'};
color = [0.01 0.33 0.57; 0.80 0.32 0.08; 0.46 0.24 0.63; 0.11 0.49 0.38; 0.37 0.38 0.40];
marks = {'o','s','^','d','v'};
S = load(fullfile(data,'figure3_4_plot_values.mat'));
plotWaveforms(S,figures);
plotRangeDoppler(S,figures);
plotError(data,figures,names,color,marks);
plotDetection(data,figures,names,color,marks);
plotWidths(fullfile(data,'support_J20_figure7_110.csv'),figures);
plotFidelity(data,figures,names,color,marks);
plotCoherence(data,figures,names,color,marks);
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
if strcmp(name,'Fig4_range_and_Doppler')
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

function marksCopies(ax,S,low,high)
for k=1:size(S.copies_us,1)
    v=S.copies_us(k,:);
    shades = [.88 .91 .94; .95 .96 .97];
    patch(ax,[v(1) v(2) v(2) v(1)],[low low high high],shades(1+mod(k-1,2),:), ...
        'EdgeColor','none','HandleVisibility','off');
end
end

function plotWaveforms(S,folder)
f=newFigure(6.7);
tiledlayout(f,4,4,'TileSpacing','compact','Padding','compact');
label={'Same-noise reference','ISRRJ input (M = 4)','Stage 1','ReCoVP-Hybrid'};
color=[.30 .33 .36; .76 .32 .11; .10 .49 .38; .01 .33 .57];
assert(size(S.copies_us,1)==4);
win=[0 30];
yl=[0 ceil(1.06*max(S.amp(:)))];
for k=1:4
    ax=nexttile(k); hold(ax,'on');
    if k==2, marksCopies(ax,S,yl(1),yl(2)); end
    plot(ax,S.t,S.amp(k,:),'-','Color',color(k,:),'LineWidth',.75);
    title(ax,label{k},'FontWeight','normal','FontSize',8.6);
    xlim(ax,win); ylim(ax,yl); set(ax,'Layer','top','XTick',0:10:30);
    if k==1, ylabel(ax,'Amp. / ref. RMS'); else, ax.YTickLabel=[]; end
    if k==2, xlabel(ax,{'Time (\mus)','(a)'}); else, xlabel(ax,'Time (\mus)'); end
end
panels=[5 7 9 11];
for k=1:4
    ax=nexttile(panels(k),[1 2]);
    imagesc(ax,S.t_stft,S.frequency,squeeze(S.stft(k,:,:)),S.stft_limits);
    set(ax,'YDir','normal','Layer','top','XTick',0:5:30,'YTick',[-15 0 15]);
    xlim(ax,win); ylim(ax,[-21 21]); colormap(ax,parula(128));
    title(ax,label{k},'FontWeight','normal','FontSize',8.6);
    if mod(k,2)==1, ylabel(ax,'Frequency (MHz)'); end
    if k<=2
        ax.XTickLabel=[];
    elseif k==3
        xlabel(ax,{'Time (\mus)','(b)'});
    else
        xlabel(ax,'Time (\mus)');
    end
    if k==2
        hold(ax,'on');
        for copy=1:4
            text(ax,mean(S.copies_us(copy,:)),18.0,num2str(copy), ...
                'Color','w','FontWeight','bold','HorizontalAlignment','center', ...
                'FontSize',7.2);
        end
    end
    if k==4
        c=colorbar(ax,'eastoutside'); c.Label.String='Power (dB)';
        c.Ticks=-20:10:double(S.stft_limits(2));
        c.FontName='Times New Roman'; c.FontSize=7.6;
    end
end
for k=1:4
    ax=nexttile(12+k); hold(ax,'on');
    xlim(ax,S.zoom_us); set(ax,'Layer','top','XTick',ceil(S.zoom_us(1)):floor(S.zoom_us(2)));
    source = S.t>=S.zoom_us(1) & S.t<=S.zoom_us(2);
    switch k
        case 1
            high=ceil(max([S.simulated_j_amp(source),S.remove_amp(source)]))+3.0;
            marksCopies(ax,S,0,high); ylim(ax,[0 high]);
            h(2)=plot(ax,S.t,S.remove_amp,'-','Color',color(4,:));
            h(1)=plot(ax,S.t,S.simulated_j_amp,'--','Color',[.23 .23 .23],'LineWidth',.9);
            ylabel(ax,'Amp. / ref. RMS');
            key(ax,h,{'Simulated J','Subtraction'},'north');
        case 2
            marksCopies(ax,S,0,1.03); ylim(ax,[0 1.03]);
            plot(ax,S.t,S.window_score,'-','Color',color(3,:));
            ylabel(ax,'Window estimate');
        case 3
            lim=max(1.0,max(abs(S.amplitude_error(2:3,source)),[],'all'));
            marksCopies(ax,S,-lim,lim); ylim(ax,[-lim lim]);
            for k2=2:3
                plot(ax,S.t,S.amplitude_error(k2,:),'-','Color',color(k2+1,:));
            end
            ylabel(ax,'Amp. error / ref. RMS');
        case 4
            marksCopies(ax,S,-180,180); ylim(ax,[-180 180]);
            for k2=2:3
                plot(ax,S.t,S.phase_error(k2,:),'-','Color',color(k2+1,:));
            end
            yticks(ax,[-180 -90 0 90 180]); ylabel(ax,'Phase error (deg)');
    end
    if k==2, xlabel(ax,{'Time (\mus)','(c)'}); else, xlabel(ax,'Time (\mus)'); end
end
output(f,folder,'Fig3_ISRRJ_waveform_and_residual');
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
output(f,folder,'Fig4_range_and_Doppler');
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
f=newFigure(4.2); tiledlayout(f,2,2,'Padding','compact','TileSpacing','compact');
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
T=loadTable(fullfile(data,'minima_145.csv'));
ax=nexttile(3,[1 2]); hold(ax,'on');
levels=unique(T.snr_db); strengths=unique(T.jsr_db);
[~,x]=ismember(T.snr_db,levels); [~,y]=ismember(T.jsr_db,strengths);
drawn=gobjects(0); plotted={};
for k=1:numel(names)
    selected=T.min_D_S==string(names{k});
    if any(selected)
        drawn(end+1)=plot(ax,x(selected),y(selected),marks{k},'LineStyle','none', ...
            'Color',color(k,:),'MarkerSize',4.5,'MarkerFaceColor',color(k,:));
        plotted{end+1}=names{k};
    end
end
tickIndex=unique([1:3:numel(levels),numel(levels)]);
set(ax,'XTick',tickIndex,'XTickLabel',string(levels(tickIndex)), ...
    'YTick',1:numel(strengths),'YTickLabel',string(strengths));
xlim(ax,[.35 numel(levels)+.65]); ylim(ax,[.35 numel(strengths)+.65]);
lab(ax,{'SNR level (dB)','(c)'},'JSR (dB)');
legend(ax,drawn,plotted,'Location','northoutside','Orientation','horizontal', ...
    'FontName','Times New Roman','FontSize',7.3,'Box','off');
output(f,folder,'Fig5_waveform_error');
end

function plotDetection(data,folder,names,color,marks)
f=newFigure(2.15); tiledlayout(f,1,2,'Padding','compact','TileSpacing','compact');
T=loadTable(fullfile(data,'figure6_fixed_pd.csv'));
for k=1:2
    ax=nexttile(k);
    if k==1
        h=curves(ax,T(T.panel=="SNR",:),names,color,marks,'pd',100,false);
        lab(ax,{'SNR (dB)','(a)'},'P_D (%)');
        xlim(ax,[-31 21]); xticks(ax,-30:10:20);
        key(ax,h,names,'southeast');
    else
        curves(ax,T(T.panel=="JSR",:),names,color,marks,'pd',100,false);
        lab(ax,{'JSR (dB)','(b)'},'P_D (%)');
        xlim(ax,[-1 36]); xticks(ax,[0 10 20 30 35]);
    end
    ylim(ax,[0 104]); yticks(ax,0:20:100);
end
output(f,folder,'Fig6_fixed_threshold_detection');
end

function plotWidths(file,folder)
f=newFigure(4.08); tiledlayout(f,2,3,'Padding','compact','TileSpacing','compact');
T=loadTable(file);
colors=[.57 .45 .06; .03 .44 .67; .12 .55 .39; .79 .31 .08; .45 .29 .65];
marks={'o','s','^','d','v'}; widths=unique(T.width_samples); labels={'P_D (%)','E_U','SJRIF (dB)'};
assert(numel(widths)==5 && height(T)==110);
for row=1:2
    for col=1:3
        ax=nexttile((row-1)*3+col); hold(ax,'on'); xlim(ax,[-20.5 .5]); xticks(ax,-20:4:0);
        n=2*row; h=gobjects(5,1);
        for k=1:5
            s=sortrows(T(T.M==n & T.width_samples==widths(k),:),'snr_db');
            assert(height(s)==11);
            metric={'pd','E_U','sjrif_db'}; v=s.(metric{col});
            if col==1, v=v*100; end
            h(k)=plot(ax,s.snr_db,v,'-','Color',colors(k,:),'Marker',marks{k}, ...
                'LineWidth',1.0,'MarkerSize',2.4,'MarkerFaceColor',colors(k,:),'MarkerEdgeColor',colors(k,:));
        end
        if col==1
            ylim(ax,[0 104]); yticks(ax,0:25:100);
        elseif col==2
            set(ax,'YScale','log'); ylim(ax,[.01 1]); yticks(ax,[.01 .1 1]);
        else
            ylim(ax,[0 8]); yticks(ax,0:2:8);
        end
        if col==1, title(ax,sprintf('M = %d',n),'FontWeight','normal','FontSize',8.5); end
        lab(ax,{'SNR (dB)',sprintf('(%c)',96+(row-1)*3+col)},labels{col});
        if row==1 && col==1
            names=arrayfun(@(x)sprintf('%.2f %cs',x/60,181),widths,'UniformOutput',false); key(ax,h,names,'southeast');
        end
    end
end
output(f,folder,'Fig7_slice_width_J20');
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
output(f,folder,'Fig8_target_increment_fidelity');
end

function plotCoherence(data,folder,names,color,marks)
f=newFigure(2.95); tiledlayout(f,1,3,'Padding','compact','TileSpacing','compact');
T=loadTable(fullfile(data,'coherence_summary.csv'));
conditions=[0 20; 0 35; -20 20; -30 35];
fields={'target_amplitude_rel_MAE_median','phase_rmse_deg_median','coherent_power_db_median'};
axisLabels={'Amp. rel. MAE (%)','Phase RMSE (deg)','Coherent power (dB)'};
scales=[100 1 1];
for col=1:3
    ax=nexttile(col); hold(ax,'on'); h=gobjects(numel(names),1);
    for k=1:numel(names)
        v=zeros(1,4);
        for p=1:4
            q=T(T.method==string(names{k}) & T.snr_db==conditions(p,1) & ...
                T.jsr_db==conditions(p,2),:);
            assert(height(q)==1 && q.physical_parents==16);
            v(p)=q.(fields{col})*scales(col);
        end
        h(k)=plot(ax,(1:4)+(k-3)*.11,v,marks{k},'LineStyle','none', ...
            'MarkerSize',4.3,'Color',color(k,:),'MarkerFaceColor',color(k,:));
    end
    if col==3
        yline(ax,0,':','Color',[.40 .40 .40],'HandleVisibility','off');
    end
    set(ax,'XTick',1:4,'XTickLabel',{'0/20','0/35','-20/20','-30/35'});
    xlim(ax,[.57 4.43]);
    lab(ax,{'SNR / JSR (dB)',sprintf('(%c)',96+col)},axisLabels{col});
end
L=legend(ax,h,names,'Orientation','horizontal','Location','northoutside', ...
    'FontName','Times New Roman','FontSize',7.3,'Box','off');
L.Layout.Tile='north';
output(f,folder,'Fig9_slow_time_coherence');
end
